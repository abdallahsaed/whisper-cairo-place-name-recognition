# Cairo place-name ASR: Whisper Small + phoneme retrieval biasing (17 Dec 2026)

Full write-up: Claude Doc "Cairo place-name ASR: system, data, results and code"
https://claude.ai/artifact/RrA5rTEyaXmxs9S9iX2gFd

## Use it
    pip install torch==2.15.0 transformers==5.27.0 jellyfish rapidfuzz wordfreq librosa soundfile pandas
    cd src && python cairo_asr.py ../cairo_gazetteer.csv question.wav

    from cairo_asr import CairoASR
    asr = CairoASR("../cairo_gazetteer.csv")   # v4 defaults: k=5, thr=0.65, conf=0.8, trie bonus 3.0
    asr.transcribe("question.wav")["text"]

## Headline results (strict name recall / WER)
| Set | Whisper Small | v4 (recommended) |
|---|---|---|
| Cairo test, synthetic, clean | 17.5% / 21.7% | 68.1% / 10.5% (81 fixed, 0 broken) |
| Cairo test, 5 dB street noise (v2) | 16.2% / 23.1% | 59.4% / 13.0% |
| 80 real benchmark clips, 32k world list | 89.6% / 10.8% | 90.9% / 10.7% (1 fixed, 0 broken; 4/24 no-place clips got a wrong world name) |

## Layout
- src/cairo_asr.py      production entry point (v4 pipeline)
- src/methods.py        retrieval v2/v3/v4, TrieBias logits processor, guard
- src/run.py, evaluate.py, queue*.sh   experiment runner and scorer (paths assume /home/user/cairo; edit ROOT)
- src/fetch_overture.py, build_gazetteer.py, *.parquet   Cairo gazetteer from Overture Maps 2026-12-16.0
- src/make_devset.py    synthetic Piper TTS set generator (dev seed 20261217, test seed 20261218)
- dev/, test/           150 wav clips each + devset.csv
- runs/<set>/*.jsonl    raw per-clip outputs; results_<set>_*.csv  scores
- data_survey.md        real-speech dataset survey with licenses

Notes: ORACLE runs use the true names (ceiling only). Synthetic TTS results are optimistic; real Egyptian recordings are the next step.
