"""Leitura dos formatos, trechos, nomes e gabarito. Não carrega o modelo: roda em menos de 1 s."""
import json
import tempfile
import unittest
from pathlib import Path

import busca


def palavras(texto, passo=0.5, pausa_em=None):
    ws, t = [], 0.0
    for i, w in enumerate(texto.split()):
        if pausa_em is not None and i == pausa_em:
            t += 3
        ws.append({'start': t, 'end': t + passo * 0.8, 'word': w})
        t += passo
    return ws


class Leitura(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def grava(self, nome, conteudo):
        p = self.dir / nome
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(conteudo if isinstance(conteudo, str) else json.dumps(conteudo), encoding='utf-8')
        return p

    def test_srt(self):
        p = self.grava('a.srt', '1\n00:02:00,000 --> 00:02:06,939\nOk? Vamos <i>lá</i>.\n\n2\n00:02:08,979 --> 00:02:09,460\nSegunda\nlinha.\n')
        fr, nome = busca.ler(p)
        self.assertEqual(fr, [(120.0, 126.939, 'Ok? Vamos lá.'), (128.979, 129.46, 'Segunda linha.')])
        self.assertIsNone(nome)

    def test_lista_de_palavras_com_nome_da_fonte(self):
        p = self.grava('transcript-1.json', {'source': {'name': 'Aula 3'}, 'words': palavras('Oi gente. Tudo bem?')})
        fr, nome = busca.ler(p)
        self.assertEqual([f[2] for f in fr], ['Oi gente.', 'Tudo bem?'])
        self.assertEqual(nome, 'Aula 3')

    def test_lista_de_palavras_solta_sem_objeto_em_volta(self):
        fr, nome = busca.ler(self.grava('transcricao-b.json', palavras('Oi gente. Tudo bem?')))
        self.assertEqual([f[2] for f in fr], ['Oi gente.', 'Tudo bem?'])
        self.assertIsNone(nome)

    def test_nome_vem_do_audio_de_origem(self):
        p = self.grava('v1/raw-transcript.json', {'source_media': 'C:\\Videos\\Como usar IA.mp3', 'words': palavras('Oi.')})
        self.assertEqual(busca.ler(p)[1], 'Como usar IA')

    def test_pausa_longa_fecha_a_frase_sem_ponto(self):
        fr = busca.frases_palavras(palavras('sem pontuacao nenhuma aqui depois da pausa', pausa_em=4))
        self.assertEqual([f[2] for f in fr], ['sem pontuacao nenhuma aqui', 'depois da pausa'])

    def test_deepgram_sem_paragrafos_usa_as_palavras(self):
        d = {'results': {'channels': [{'alternatives': [{'words': palavras('Um. Dois.')}]}]}}
        self.assertEqual([f[2] for f in busca.frases_deepgram(d)], ['Um.', 'Dois.'])

    def test_formato_desconhecido_da_erro(self):
        with self.assertRaises(ValueError):
            busca.ler(self.grava('x.json', {'outra': 'coisa'}))

    def test_achar_ignora_testes_copias_do_sistema_e_appledouble(self):
        for nome in ('proj/_trabalho/transcricao-a.json', 'edicoes-0512/a/_trabalho/transcricao-b.json',
                     'x/_teste-editor/transcricao-c.json', 'proj/_trabalho/._transcricao-d.json', 'cursos/aula.srt'):
            self.grava(nome, '{}')
        achados = sorted(Path(f).name for f in busca.achar([str(self.dir)]))
        self.assertEqual(achados, ['aula.srt', 'transcricao-a.json'])


class Trechos(unittest.TestCase):
    def test_respeita_duracao_e_sobrepoe_uma_frase(self):
        frases = [(i * 10.0, i * 10.0 + 9, 'frase %d.' % i) for i in range(12)]
        tr = busca.trechos(frases)
        self.assertTrue(all(b - a <= busca.SEG_MAX + 10 for a, b, _ in tr))
        self.assertTrue(tr[1][2].startswith(tr[0][2].split('. ')[-1].rstrip('.')))   # a última frase de um abre o próximo
        self.assertEqual(tr[-1][1], frases[-1][1])                                     # nada do fim se perde


class Rotulo(unittest.TestCase):
    def test_pula_pastas_genericas(self):
        self.assertEqual(busca.rotulo('/SSD/CENTRAL/2026-01-10-aula/_trabalho/transcricao-A001.json'),
                         '2026-01-10-aula / A001')
        self.assertEqual(busca.rotulo('/SSD/CURSO VENDAS/TRANSCRICAO/FILE0000.srt'), 'CURSO VENDAS / FILE0000')
        self.assertEqual(busca.rotulo('/SSD/Pad Cut AI - Canal - Episodio 1/transcricao.json'), 'Pad Cut AI - Canal - Episodio 1')
        self.assertEqual(busca.rotulo('/x/data/transcript-9.json', 'Aula 3'), 'x / Aula 3')


class Gabarito(unittest.TestCase):
    ROTULOS = ['2026-01-10-aula / A001', '2026-01-10-aula / A002', 'CURSO VENDAS / FILE0000']

    def gab(self, texto):
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8') as f:
            f.write(texto)
        try:
            return busca.ler_gabarito(f.name, self.ROTULOS)
        finally:
            Path(f.name).unlink()

    def test_linha_vira_intervalo_de_90_s(self):
        g = self.gab('# comentário\na001 | 25:40 | quanto custa o curso\nvendas | 1:02:00 | metas\n')
        self.assertEqual(g[0], {'pergunta': 'quanto custa o curso', 'rotulo': self.ROTULOS[0],
                                'inicio': 1540 - 45, 'fim': 1540 + 45})
        self.assertEqual(g[1]['inicio'], 3720 - 45)

    def test_nome_ambiguo_para_com_explicacao(self):
        with self.assertRaises(SystemExit) as e:
            self.gab('aula | 1:00 | x\n')
        self.assertIn('2 vídeos', str(e.exception.code))


class Modelo(unittest.TestCase):
    def test_modelo_guardado_em_dados_nao_no_temp(self):
        """O cache padrão do fastembed fica na pasta temporária, que o sistema limpa: o modelo baixava de novo."""
        import sys, types
        from unittest import mock
        chamadas = []

        class Falso:
            def __init__(self, nome, **k):
                chamadas.append(k)

            def embed(self, textos):
                return [[1.0, 0.0] for _ in textos]

        with mock.patch.dict(sys.modules, {'fastembed': types.SimpleNamespace(TextEmbedding=Falso)}), \
                mock.patch.object(busca, '_modelo', None):
            busca.embutir(['oi'])
        self.assertEqual(chamadas, [{'cache_dir': str(busca.AQUI / 'dados' / 'modelo')}])


class Copias(unittest.TestCase):
    FALA = ' '.join('palavra%d assunto%d fala%d.' % (i, i * 7 % 101, i * 3 % 89) for i in range(150))

    def indexa(self, *falas):
        """Indexa cada fala como um arquivo, sem o modelo, e devolve os rótulos que entraram."""
        import contextlib, io
        from unittest import mock
        import numpy as np
        with tempfile.TemporaryDirectory() as t:
            for i, fala in enumerate(falas):
                p = Path(t) / ('aula%d' % i) / 'transcricao-a.json'
                p.parent.mkdir()
                p.write_text(json.dumps(palavras(fala)), encoding='utf-8')
            with mock.patch.object(busca, 'BANCO', Path(t) / 'dados' / 'i.db'), \
                    mock.patch.object(busca, 'embutir', lambda ts: np.zeros((len(list(ts)), 2), dtype=np.float32)), \
                    contextlib.redirect_stdout(io.StringIO()):
                busca.indexar([t])
                busca.indexar([t])   # rodar de novo não pode mudar nada
                db = busca.abrir()
                try:
                    return [r for r, in db.execute('select rotulo from fontes order by rotulo')]
                finally:
                    db.close()

    def test_retranscricao_com_palavras_trocadas_entra_uma_vez(self):
        outra = ' '.join('trocada' if i % 20 == 0 else w for i, w in enumerate(self.FALA.split()))
        self.assertEqual(self.indexa(self.FALA, outra), ['aula0 / a'])

    def test_falas_diferentes_entram_as_duas(self):
        self.assertEqual(self.indexa(self.FALA, self.FALA.replace('palavra', 'termo').replace('fala', 'ideia')),
                         ['aula0 / a', 'aula1 / a'])


if __name__ == '__main__':
    unittest.main()
