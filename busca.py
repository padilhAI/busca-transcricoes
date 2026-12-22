#!/usr/bin/env python3
"""Busca por significado nas transcrições já pagas (RAG local, sem custo).

Pega as transcrições do Deepgram (`transcricao-*.json`), corta em trechos de ~30–60 s com o tempo de cada um,
gera um vetor por trecho com um modelo que roda no Mac (fastembed/ONNX) e guarda tudo num SQLite.
A busca combina significado (vetor) e palavra exata (BM25) e devolve vídeo + minuto.

Uso:
  busca.py indexar PASTA [PASTA ...]          # acha as transcrições, ignora cópias e testes
  busca.py buscar "quando ele fala de preço" [-k 10] [--modo hibrido|vetor|palavra] [--filtro TEXTO] [--json]
  busca.py buscar "..." --arquivo transcricao.json   # só num arquivo, sem índice (o Editor Amarelo usa assim)
  busca.py avaliar perguntas.json|perguntas.txt      # acerto nos 5 primeiros e MRR, por modo
  busca.py videos                                    # o que está no índice (nomes para o perguntas.txt)
  busca.py info

Formatos lidos: Deepgram (Editor Amarelo), lista de palavras com tempo (Pad Cut AI, extensão do Premiere,
raw-transcript) e .srt. Nada sai do computador depois do download do modelo (uma vez, ~220 MB).
Os dados ficam em `dados/`, fora do git.
"""
import argparse, glob, hashlib, json, math, os, re, sqlite3, sys, unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
BANCO = AQUI / 'dados' / 'indice.db'
CACHE_MODELO = AQUI / 'dados' / 'modelo'   # na pasta temporária do sistema o macOS apaga e o modelo baixava de novo
MODELO = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
SEG_MIN, SEG_MAX, PAL_MAX = 30.0, 60.0, 160
COPIA_MIN = 0.5        # semelhança (0 a 1) a partir da qual duas transcrições são a mesma fala: vídeos diferentes dão até 0,03
DUR_MIN = 120          # transcrição com menos fala que isto (s) fica de fora: quase sempre é teste
PADROES = ('transcricao-*.json', 'transcricao.json', 'transcript-*.json', 'raw-transcript.json', '*.srt')
IGNORAR = re.compile(r'/edicoes-\d|/_teste|/\._|test-transcript|transcricao-antes-limpar|SRT_CORTES|'
                     r'^/Volumes/Macintosh HD/|/node_modules/|/\.venv/', re.I)
NOME_DE_TESTE = re.compile(r'teste|sint[eé]tic|valida[cç][aã]o', re.I)
GENERICAS = {'_trabalho', 'transcricao', 'transcricoes', 'data', 'v1', 'output'}
STOP = set('a o e de da do das dos que em no na nos nas um uma uns umas para pra por com sem se nao ja eu voce vc isso esse essa '
           'este esta ele ela foi era tem ta mais muito ai so tambem como quando me te lhe ou mas ne entao la aqui ali sao ser '
           'estar estou vai vou fazer faz tipo assim coisa gente'.split())


# ---------- texto ----------

def norm(s):
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'\s+', ' ', s).strip()


def termos(s):
    return [w for w in re.findall(r'[a-z0-9]+', norm(s)) if w not in STOP and len(w) > 2]


def mmss(t):
    t = int(t)
    return '%d:%02d:%02d' % (t // 3600, t % 3600 // 60, t % 60) if t >= 3600 else '%d:%02d' % (t // 60, t % 60)


# ---------- leitura e trechos ----------

def frases_palavras(ws):
    """Lista de palavras com tempo -> frases, pelo ponto final; pausa longa ou frase comprida também fecham."""
    frases, buf, ini, fim = [], [], None, None
    for w in ws:
        if buf and (w['start'] - fim > 1.5 or len(buf) >= 40):
            frases.append((ini, fim, ' '.join(buf)))
            buf, ini = [], None
        ini = w['start'] if ini is None else ini
        buf.append(w.get('punctuated_word') or w['word'])
        fim = w['end']
        if re.search(r'[.!?…]$', buf[-1]):
            frases.append((ini, fim, ' '.join(buf)))
            buf, ini = [], None
    if buf:
        frases.append((ini, fim, ' '.join(buf)))
    return frases


def frases_deepgram(d):
    alt = d['results']['channels'][0]['alternatives'][0]
    pars = (alt.get('paragraphs') or {}).get('paragraphs') or []
    frases = [(s['start'], s['end'], s['text']) for p in pars for s in p.get('sentences', [])]
    return frases or frases_palavras(alt.get('words', []))


def _seg(tc):
    h, m, s = tc.replace(',', '.').split(':')
    return round(int(h) * 3600 + int(m) * 60 + float(s), 3)


def frases_srt(texto):
    frases = []
    for bloco in re.split(r'\n\s*\n', texto.replace('\r', '')):
        m = re.search(r'(\d+:\d+:\d+[,.]\d+)\s*-->\s*(\d+:\d+:\d+[,.]\d+)', bloco)
        if m:
            fala = ' '.join(l.strip() for l in bloco[m.end():].split('\n') if l.strip())
            fala = re.sub(r'<[^>]+>', '', fala).strip()
            if fala:
                frases.append((_seg(m.group(1)), _seg(m.group(2)), fala))
    return frases


def ler(caminho):
    """Devolve (frases, nome da fonte ou None). Erro se o formato não for conhecido."""
    p = Path(caminho)
    if p.suffix.lower() == '.srt':
        return frases_srt(p.read_text(encoding='utf-8-sig', errors='replace')), None
    d = json.loads(p.read_text(encoding='utf-8-sig'))
    if isinstance(d, dict) and 'results' in d:
        return frases_deepgram(d), None
    ws = d.get('words') if isinstance(d, dict) else d
    if isinstance(ws, list) and ws and {'start', 'end', 'word'} <= set(ws[0]):
        info = d if isinstance(d, dict) else {}
        nome = info['source'].get('name') if isinstance(info.get('source'), dict) else None
        if not nome and info.get('source_media'):
            nome = re.split(r'[\\/]', info['source_media'])[-1].rsplit('.', 1)[0]
        return frases_palavras(ws), nome
    raise ValueError('formato desconhecido')


def trechos(frases):
    """Junta frases até ~30–60 s, com uma frase de sobreposição para não cortar a ideia no meio."""
    out, atual = [], []
    for f in frases:
        atual.append(f)
        dur = atual[-1][1] - atual[0][0]
        pal = sum(len(x[2].split()) for x in atual)
        if dur >= SEG_MAX or (dur >= SEG_MIN and re.search(r'[.!?…]$', f[2])) or pal >= PAL_MAX:
            out.append((atual[0][0], atual[-1][1], ' '.join(x[2] for x in atual)))
            atual = atual[-1:]
    if atual and (not out or atual[-1][1] > out[-1][1]):
        out.append((atual[0][0], atual[-1][1], ' '.join(x[2] for x in atual)))
    return out


def rotulo(caminho, nome=None):
    """'pasta / arquivo': a pasta é a primeira acima que não tem nome genérico (_trabalho, data, v1…)."""
    p = Path(caminho)
    pasta = next((q.name for q in p.parents if q.name.lower() not in GENERICAS), p.parent.name)
    arq = nome or p.stem.replace('transcricao-', '')
    return pasta if arq in ('transcricao', '') else '%s / %s' % (pasta, arq)


def achar(pastas):
    vistos = set()
    for pasta in pastas:
        for padrao in PADROES:
            for f in glob.glob(os.path.join(os.path.expanduser(pasta), '**', padrao), recursive=True):
                if not IGNORAR.search(f) and f not in vistos:
                    vistos.add(f)
    return sorted(vistos)


# ---------- banco ----------

def abrir():
    BANCO.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(BANCO)
    db.executescript('''
        create table if not exists fontes (sha text primary key, caminho text, rotulo text, duracao real);
        create table if not exists trechos (id integer primary key, sha text, inicio real, fim real, texto text, vetor blob);
    ''')
    return db


_modelo = None


def embutir(textos):
    global _modelo
    if _modelo is None:
        from fastembed import TextEmbedding
        _modelo = TextEmbedding(MODELO, cache_dir=str(CACHE_MODELO))
    v = np.array(list(_modelo.embed(list(textos))), dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def indexar(pastas):
    db = abrir()
    achados = achar(pastas)
    novos, pulados = 0, Counter()
    conhecidas = [(r, ternas(' '.join(t for t, in db.execute('select texto from trechos where sha=? order by inicio', (sha,)))))
                  for sha, r in db.execute('select sha, rotulo from fontes').fetchall()]
    for f in achados:
        try:
            fr, nome = ler(f)
        except Exception:
            pulados['formato desconhecido'] += 1
            continue
        if not fr or fr[-1][1] - fr[0][0] < DUR_MIN:
            pulados['menos de %d s de fala' % DUR_MIN] += 1
            continue
        if nome and NOME_DE_TESTE.search(nome):
            pulados['nome de teste'] += 1
            continue
        # a chave é o texto, não os bytes: a mesma fala transcrita de novo ou copiada para outro disco entra uma vez só
        texto = ' '.join(x[2] for x in fr)
        sha = hashlib.sha1(norm(texto).encode()).hexdigest()
        if db.execute('select 1 from fontes where sha=?', (sha,)).fetchone():
            pulados['cópia de outro já indexado'] += 1
            continue
        # a mesma fala transcrita de novo muda algumas palavras e passaria pela chave acima
        digital = ternas(texto)
        igual = next((r for r, t in conhecidas if semelhanca(digital, t) >= COPIA_MIN), None)
        if igual:
            pulados['quase igual a outro já indexado'] += 1
            print('pulado: %s é quase igual a %s' % (rotulo(f, nome), igual))
            continue
        tr = trechos(fr)
        vet = embutir(t[2] for t in tr)
        db.execute('insert into fontes values (?,?,?,?)', (sha, f, rotulo(f, nome), fr[-1][1]))
        db.executemany('insert into trechos (sha, inicio, fim, texto, vetor) values (?,?,?,?,?)',
                       [(sha, a, b, t, v.tobytes()) for (a, b, t), v in zip(tr, vet)])
        db.commit()
        conhecidas.append((rotulo(f, nome), digital))
        novos += 1
        print('indexado: %s — %d trechos, %s' % (rotulo(f, nome), len(tr), mmss(fr[-1][1])))
    print('%d arquivos achados, %d novos%s. Total: %s' % (
        len(achados), novos, ''.join('; %d %s' % (n, k) for k, n in pulados.items()), info_txt(db)))


def ternas(texto):
    """Conjunto de sequências de 3 palavras: a impressão digital de uma fala."""
    w = norm(texto).split()
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def semelhanca(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def info_txt(db):
    n_f, dur = db.execute('select count(*), coalesce(sum(duracao),0) from fontes').fetchone()
    n_t = db.execute('select count(*) from trechos').fetchone()[0]
    return '%d vídeos, %d trechos, %.1f h de fala' % (n_f, n_t, dur / 3600)


# ---------- busca ----------

def carregar(db):
    linhas = db.execute('select t.id, t.sha, t.inicio, t.fim, t.texto, t.vetor, f.rotulo from trechos t join fontes f using (sha)').fetchall()
    M = np.stack([np.frombuffer(r[5], dtype=np.float32) for r in linhas]) if linhas else np.zeros((0, 1))
    return linhas, M


def bm25(consulta, docs, k1=1.4, b=0.75):
    toks = [termos(d) for d in docs]
    N, med = len(toks), (sum(map(len, toks)) / max(len(toks), 1))
    df = Counter(w for t in toks for w in set(t))
    q = termos(consulta)
    notas = np.zeros(N, dtype=np.float32)
    for i, t in enumerate(toks):
        tf = Counter(t)
        for w in q:
            if w in tf:
                idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                notas[i] += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / med))
    return notas


def ranquear(consulta, linhas, M, modo):
    if modo in ('vetor', 'hibrido'):
        sv = M @ embutir([consulta])[0]
    if modo in ('palavra', 'hibrido'):
        sp = bm25(consulta, [r[4] for r in linhas])
    if modo == 'vetor':
        return list(np.argsort(-sv))
    if modo == 'palavra':
        return list(np.argsort(-sp))
    # fusão por posição (RRF): junta as duas listas sem precisar calibrar as notas
    rv, rp = np.argsort(-sv), np.argsort(-sp)
    nota = np.zeros(len(linhas))
    for pos, i in enumerate(rv):
        nota[i] += 1 / (60 + pos)
    for pos, i in enumerate(rp):
        if sp[i] > 0:
            nota[i] += 1 / (60 + pos)
    return list(np.argsort(-nota))


def linhas_do_arquivo(arquivo):
    """Linhas no formato do índice, feitas na hora a partir de um arquivo só (sem tocar no banco)."""
    fr, nome = ler(arquivo)
    tr = trechos(fr)
    if not tr:
        return [], np.zeros((0, 1))
    M = embutir(t[2] for t in tr)
    rot = rotulo(arquivo, nome)
    return [(i, '', a, b, t, None, rot) for i, (a, b, t) in enumerate(tr)], M


def buscar(consulta, k, modo, arquivo=None, filtro=None, como_json=False):
    if arquivo:
        linhas, M = linhas_do_arquivo(arquivo)
    else:
        linhas, M = carregar(abrir())
        if filtro:
            manter = [i for i, r in enumerate(linhas) if norm(filtro) in norm(r[6])]
            linhas, M = [linhas[i] for i in manter], M[manter]
    if not linhas:
        sys.exit('nada para buscar: índice vazio (rode "busca.py indexar PASTA") ou filtro sem vídeo')
    achados = [linhas[i] for i in ranquear(consulta, linhas, M, modo)[:k]]
    if como_json:
        print(json.dumps([{'video': r[6], 'inicio': round(r[2], 2), 'fim': round(r[3], 2), 'texto': r[4]}
                          for r in achados], ensure_ascii=False, indent=1))
        return
    for pos, (_, _, a, b, texto, _, rot) in enumerate(achados, 1):
        print('%2d. %s  %s–%s  (%.0f–%.0f s)\n    %s\n' % (pos, rot, mmss(a), mmss(b), a, b,
                                                       texto[:280] + ('…' if len(texto) > 280 else '')))


def ler_gabarito(arquivo, rotulos, folga=45):
    """perguntas.json: [{"pergunta", "rotulo", "inicio", "fim"}].
    perguntas.txt: uma por linha, "parte do nome do vídeo | mm:ss | pergunta" (o acerto vale até 45 s para cada lado)."""
    if not str(arquivo).endswith('.txt'):
        return json.load(open(arquivo, encoding='utf-8'))
    gab = []
    for n, linha in enumerate(Path(arquivo).read_text(encoding='utf-8').splitlines(), 1):
        if not linha.strip() or linha.lstrip().startswith('#'):
            continue
        partes = [x.strip() for x in linha.split('|')]
        if len(partes) != 3:
            sys.exit('linha %d: use "vídeo | mm:ss | pergunta"' % n)
        video, tempo, pergunta = partes
        candidatos = [r for r in rotulos if norm(video) in norm(r)]
        if len(candidatos) != 1:
            sys.exit('linha %d: "%s" bate com %d vídeos (%s). Rode "busca.py videos" e use um pedaço único do nome.'
                     % (n, video, len(candidatos), '; '.join(candidatos[:5]) or 'nenhum'))
        t = sum(float(x) * 60 ** i for i, x in enumerate(reversed(tempo.split(':'))))
        gab.append({'pergunta': pergunta, 'rotulo': candidatos[0], 'inicio': t - folga, 'fim': t + folga})
    return gab


def avaliar(arquivo, k=5):
    """Acerto = um dos k primeiros trechos é do mesmo vídeo e cruza o intervalo marcado."""
    db = abrir()
    linhas, M = carregar(db)
    gab = ler_gabarito(arquivo, sorted({r[6] for r in linhas}))
    print('%d perguntas, índice com %s\n' % (len(gab), info_txt(db)))
    print('%-8s  acerto@%d   MRR@10' % ('modo', k))
    resultado = {}
    for modo in ('palavra', 'vetor', 'hibrido'):
        hits, rr, erros = 0, 0.0, []
        for g in gab:
            ordem = ranquear(g['pergunta'], linhas, M, modo)[:10]
            pos = next((p for p, i in enumerate(ordem, 1) if linhas[i][6] == g['rotulo']
                        and linhas[i][2] < g['fim'] and linhas[i][3] > g['inicio']), None)
            hits += bool(pos and pos <= k)
            rr += 1 / pos if pos else 0
            if not (pos and pos <= k):
                erros.append(g['pergunta'])
        resultado[modo] = {'acerto': hits / len(gab), 'mrr': rr / len(gab), 'erros': erros}
        print('%-8s  %5.0f%%     %.2f' % (modo, 100 * hits / len(gab), rr / len(gab)))
    melhor = max(resultado, key=lambda m: (resultado[m]['acerto'], resultado[m]['mrr']))
    print('\nmelhor: %s. Perguntas que ele errou: %s' % (melhor, '; '.join(resultado[melhor]['erros']) or 'nenhuma'))
    return resultado


def videos():
    for rot, dur, n in abrir().execute('select f.rotulo, f.duracao, count(*) from fontes f join trechos t using (sha) '
                                       'group by f.sha order by f.rotulo'):
        print('%8s  %3d trechos  %s' % (mmss(dur), n, rot))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('indexar'); s.add_argument('pastas', nargs='+')
    s = sub.add_parser('buscar'); s.add_argument('consulta'); s.add_argument('-k', type=int, default=8)
    s.add_argument('--modo', default='hibrido', choices=['hibrido', 'vetor', 'palavra'])
    s.add_argument('--arquivo', help='busca só neste arquivo de transcrição, sem usar o índice')
    s.add_argument('--filtro', help='só vídeos cujo nome contém este texto')
    s.add_argument('--json', action='store_true')
    s = sub.add_parser('avaliar'); s.add_argument('arquivo')
    sub.add_parser('videos')
    sub.add_parser('info')
    a = ap.parse_args()
    if a.cmd == 'indexar':
        indexar(a.pastas)
    elif a.cmd == 'buscar':
        buscar(a.consulta, a.k, a.modo, a.arquivo, a.filtro, a.json)
    elif a.cmd == 'avaliar':
        avaliar(a.arquivo)
    elif a.cmd == 'videos':
        videos()
    else:
        print(info_txt(abrir()))


if __name__ == '__main__':
    main()
