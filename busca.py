#!/usr/bin/env python3
"""Busca por significado nas transcrições já pagas (RAG local, sem custo).

Pega as transcrições do Deepgram (`transcricao-*.json`), corta em trechos de ~30–60 s com o tempo de cada um,
gera um vetor por trecho com um modelo que roda no Mac (fastembed/ONNX) e guarda tudo num SQLite.
A busca combina significado (vetor) e palavra exata (BM25) e devolve vídeo + minuto.

Uso:
  busca.py indexar PASTA [PASTA ...]          # acha transcricao-*.json, ignora cópias idênticas
  busca.py buscar "quando ele fala de preço" [-k 10] [--modo hibrido|vetor|palavra]
  busca.py avaliar perguntas.json             # acerto nos 5 primeiros e MRR, por modo
  busca.py info

Nada sai do computador depois do download do modelo (uma vez, ~220 MB). Os dados ficam em `dados/`, fora do git.
"""
import argparse, glob, hashlib, json, math, os, re, sqlite3, sys, unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
BANCO = AQUI / 'dados' / 'indice.db'
MODELO = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
SEG_MIN, SEG_MAX, PAL_MAX = 30.0, 60.0, 160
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

def frases_deepgram(d):
    alt = d['results']['channels'][0]['alternatives'][0]
    pars = (alt.get('paragraphs') or {}).get('paragraphs') or []
    frases = [(s['start'], s['end'], s['text']) for p in pars for s in p.get('sentences', [])]
    if frases:
        return frases
    # sem parágrafos: frases pelo ponto final das palavras
    frases, buf, ini = [], [], None
    for w in alt.get('words', []):
        ini = w['start'] if ini is None else ini
        buf.append(w.get('punctuated_word') or w['word'])
        if re.search(r'[.!?…]$', buf[-1]):
            frases.append((ini, w['end'], ' '.join(buf)))
            buf, ini = [], None
    if buf:
        frases.append((ini, alt['words'][-1]['end'], ' '.join(buf)))
    return frases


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


def rotulo(caminho):
    p = Path(caminho)
    pasta = p.parent.parent.name if p.parent.name == '_trabalho' else p.parent.name
    return '%s / %s' % (pasta, p.stem.replace('transcricao-', ''))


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
        _modelo = TextEmbedding(MODELO)
    v = np.array(list(_modelo.embed(list(textos))), dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def indexar(pastas):
    db = abrir()
    achados = sorted({f for p in pastas for f in glob.glob(os.path.join(os.path.expanduser(p), '**', 'transcricao-*.json'), recursive=True)})
    novos = 0
    for f in achados:
        sha = hashlib.sha1(Path(f).read_bytes()).hexdigest()
        if db.execute('select 1 from fontes where sha=?', (sha,)).fetchone():
            continue
        try:
            d = json.load(open(f, encoding='utf-8'))
            fr = frases_deepgram(d)
        except Exception:
            print('ignorado (não é Deepgram): %s' % f)
            continue
        tr = trechos(fr)
        if not tr:
            continue
        vet = embutir(t[2] for t in tr)
        db.execute('insert into fontes values (?,?,?,?)', (sha, f, rotulo(f), fr[-1][1]))
        db.executemany('insert into trechos (sha, inicio, fim, texto, vetor) values (?,?,?,?,?)',
                       [(sha, a, b, t, v.tobytes()) for (a, b, t), v in zip(tr, vet)])
        db.commit()
        novos += 1
        print('indexado: %s — %d trechos, %s' % (rotulo(f), len(tr), mmss(fr[-1][1])))
    print('%d arquivos achados, %d novos. Total: %s' % (len(achados), novos, info_txt(db)))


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


def buscar(consulta, k, modo):
    db = abrir()
    linhas, M = carregar(db)
    if not linhas:
        sys.exit('índice vazio: rode "busca.py indexar PASTA" antes')
    for pos, i in enumerate(ranquear(consulta, linhas, M, modo)[:k], 1):
        _, _, a, b, texto, _, rot = linhas[i]
        print('%2d. %s  %s–%s\n    %s\n' % (pos, rot, mmss(a), mmss(b), texto[:280] + ('…' if len(texto) > 280 else '')))


def avaliar(arquivo, k=5):
    """perguntas.json: [{"pergunta": ..., "rotulo": "<pasta / arquivo>", "inicio": s, "fim": s}, ...].
    Acerto = um dos k primeiros trechos é do mesmo vídeo e cruza o intervalo marcado."""
    db = abrir()
    linhas, M = carregar(db)
    gab = json.load(open(arquivo, encoding='utf-8'))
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('indexar'); s.add_argument('pastas', nargs='+')
    s = sub.add_parser('buscar'); s.add_argument('consulta'); s.add_argument('-k', type=int, default=8)
    s.add_argument('--modo', default='hibrido', choices=['hibrido', 'vetor', 'palavra'])
    s = sub.add_parser('avaliar'); s.add_argument('arquivo')
    sub.add_parser('info')
    a = ap.parse_args()
    if a.cmd == 'indexar':
        indexar(a.pastas)
    elif a.cmd == 'buscar':
        buscar(a.consulta, a.k, a.modo)
    elif a.cmd == 'avaliar':
        avaliar(a.arquivo)
    else:
        print(info_txt(abrir()))


if __name__ == '__main__':
    main()
