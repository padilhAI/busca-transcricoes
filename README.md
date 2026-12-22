<h1><img src="docs/banner.png" alt="busca-transcricoes: ask in your own words and get the video and the minute. Search by meaning and by exact words, on your own machine."></h1>

Search video transcripts by meaning, on your own machine, at no cost. Ask "when does he talk about pricing" and get the video and the minute, even when the speaker never says "pricing".

Built to find clips in hours of recorded talks (courses, mentoring calls, podcasts) that were already transcribed for editing. Code and messages are in Portuguese; this page is the English summary.

## How it works

![Flow: transcripts are read, chunked and stored in a SQLite index; a question is searched by meaning and by exact words, the two rankings are merged, and the answer is a video and a minute.](docs/how-it-works.png)

1. **Read** every transcript it finds: Deepgram JSON, word lists with timestamps (Whisper/ElevenLabs style) and `.srt`. The same speech copied to another disk or transcribed twice is indexed once: the key is the normalized text, not the file bytes, and a re-transcription that shares half or more of its 3-word sequences with an indexed video is skipped; tests and clips under 2 minutes are skipped.
2. **Chunk** into 30–60 s passages that end on a full sentence, with one sentence of overlap so an idea is not cut in half.
3. **Embed** each passage with a multilingual sentence model that runs locally ([fastembed](https://github.com/qdrant/fastembed), ONNX, `paraphrase-multilingual-MiniLM-L12-v2`) and store the vectors in SQLite.
4. **Rank** by meaning (cosine similarity) and by exact words (BM25), merged with reciprocal rank fusion, so names and numbers still win when they matter.

No server, no API key, no data leaves the computer after the one-time model download.

## Results

Measured with `busca.py avaliar` on a set of 20 paraphrased questions, each pointing to one video and time range. A hit means the right passage is in the top 5.

| Index | Words only (BM25) | Meaning only | Hybrid |
|---|---|---|---|
| 4 videos, 2.5 h | 80% | 85% | **95%** (MRR 0.77) |
| 20 videos, 21.8 h | 75% | 75% | **90%** (MRR 0.73) |
| 37 videos, 29.2 h | 70% | 75% | **85%** (MRR 0.73) |

The questions were written from sampled passages, so real queries will likely score a little lower. A set of real questions is the next measurement.

## Usage

```bash
python3 -m venv .venv && .venv/bin/pip install fastembed numpy
.venv/bin/python busca.py indexar ~/Videos/projects            # finds and indexes every transcript
.venv/bin/python busca.py buscar "quanto custa o curso" -k 5    # top 5 passages with video and time
.venv/bin/python busca.py buscar "..." --arquivo transcricao.json --json   # one file, no index
.venv/bin/python busca.py avaliar perguntas.txt                # hit@5 and MRR per mode
.venv/bin/python -m unittest test_busca                        # 15 tests, no model needed
```

`perguntas.txt` takes one question per line: `part of the video name | mm:ss | question`.

The video editing agent in my workflow calls `buscar --arquivo` to jump to the passage a correction request talks about ("swap it for the part where he explains pricing").

## License

MIT
