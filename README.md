# Whisper Cairo Place-Name Recognition

Training-free biasing of **Whisper Small** so it gets **Cairo and Egyptian place names** right in English speech, including speech from Egyptian and other non-native speakers.



## 1. The problem

General ASR models handle common English well but fail on local names. Ask Whisper Small about *"how do I get to El Tayaran Street"* or *"is Khan el-Khalili open"* and it often writes a plausible English word instead of the place. On our synthetic Cairo test set, plain Whisper Small spells only **17.5%** of place names correctly.

Place names are exactly the words a navigation, tourism or booking app cannot afford to miss. The goal is to fix them **without retraining the model** (phase 1), on CPU, using only a list of known places (a gazetteer).

## 2. Pipeline

```
 audio ──► Pass 1: Whisper Small (greedy) + per-word confidence
              │
              ▼
          Retrieval: phonetic (Metaphone) matching of low-confidence word windows
                     against the gazetteer  →  up to 5 candidate names
                     (names already spelled exactly as in the gazetteer are protected;
                      confidence gate < 0.8, match threshold 0.65)
              │  no candidates → return pass 1
              ▼
          Pass 2: Whisper again with the candidates in the prompt (best match last)
                  + a trie logit bonus (+3.0) that only boosts those candidate names
              │
              ▼
          Guard: if pass 2 loops or loses more than half the words → fall back to pass 1
              │
              ▼
          final transcript (+ candidates, + confidence for "did you mean …?")
```

This is version **v4** of the method, the one we recommend. Earlier variants (plain prompt, full-gazetteer trie, IPA retrieval) are kept in `methods.py` for comparison. A full-gazetteer trie doubled WER, and IPA (espeak) retrieval was no better than Metaphone.

## 3. Repository layout

```
cairo_biasing/
  src/
    cairo_asr.py          ← entry point (v4 pipeline, CairoASR class + CLI)
    methods.py            retrieval v2/v3/v4, TrieBias logits processor, guard
    run.py, evaluate.py   experiment runner and scorer (paths assume /home/user/cairo; edit ROOT)
    queue*.sh             experiment queues
    fetch_overture.py, build_gazetteer.py, *.parquet   Cairo gazetteer from Overture Maps (release 2026-12-16.0)
    egypt_gazetteer.py    Egypt-wide gazetteer
    make_devset.py        synthetic Piper TTS set generator (dev seed 20261217, test seed 20261218)
    arzen_eval.py         ArzEn (real Egyptian speech) evaluation
    ipa.py                IPA retrieval experiment
  cairo_gazetteer.csv     2,241 Cairo names (streets, districts, landmarks)
  egypt_gazetteer.csv     2,474 Egypt names
  dev/, test/             150 synthetic clips each + devset.csv (no names shared between them)
  real_cv_test/           Common Voice real-speech test: selection, gazetteer (2,579 names), scripts, outputs
  runs/<set>/*.jsonl      raw per-clip outputs
  results_<set>_*.csv     scores (summary, per clip, per name, paired)
  arzen_v4.json           ArzEn per-clip results
  data_survey.md          first real-speech dataset survey
data_survey/
  REPORT.md               survey of ~40 public speech datasets for Egyptian / place-name speech
  ACQUISITION.md          paid / academic acquisition options and licences
  arzen_place_mentions.csv, scripts/, ...
```

## 4. How to run

Python 3.10+, CPU is enough (~2.5 s per clip on 4 cores).

```bash
pip install torch==2.15.0 transformers==5.27.0 jellyfish rapidfuzz wordfreq librosa soundfile pandas
cd cairo_biasing/src
python cairo_asr.py ../cairo_gazetteer.csv ../test/audio/cairo000.wav
```

Output per file: the pass-1 text, the final text, the retrieved names and the time taken.

From Python:

```python
from cairo_asr import CairoASR

asr = CairoASR("../cairo_gazetteer.csv")      # v4 defaults: k=5, thr=0.65, conf=0.8, trie_bonus=3.0
out = asr.transcribe("question.wav")
out["text"]          # final transcript
out["first_pass"]    # plain Whisper output
out["candidates"]    # retrieved gazetteer names
out["fallback"]      # True if the guard returned pass 1
```

For Egyptian Arabic or code-switched speech, translate to English text:
`CairoASR(gaz, task="translate", language="ar")`.

The model is pinned to `openai/whisper-small` revision `973afd2`. `cairo_asr.py` reproduces the experiment condition `RETTRIEv4` exactly (40/40 clips checked).

## 5. Results

Recall is **strict name recall**: the name must appear correctly spelled in the transcript. Each pair of numbers is plain Whisper Small → v4.

| Test set | Speech | Name recall | WER | Notes |
|---|---|---|---|---|
| Cairo test (150 clips, 160 names) | synthetic (Piper TTS, 9 voices incl. Arabic L2 speakers) | **17.5% → 68.1%** | 21.7% → 10.5% | 81 names fixed, 0 broken; 0/30 no-place clips got a false name |
| Cairo test, 5 dB street noise (v2) | synthetic + noise | 16.2% → 59.4% | 23.1% → 13.0% | |
| Common Voice 17 en (343 clips, 284 speakers) | **real**, mixed accents, Egyptian places | **72.2% → 84.5%** | 12.1% → 11.2% | 47 fixed, 2 broken; less-famous names 53.1% → 74.8% |
| ArzEn (65 dev+test clips, 84 place mentions) | **real Egyptian** Arabic/English, translate mode | 20.2% → 25.0% | – | 4 fixed, 0 broken; pass 1 is the bottleneck |
| 80 real benchmark clips, 32k world-city list | real | 89.6% → 90.9% | 10.8% → 10.7% | used to tune v4; 4/24 no-place clips got an obscure world name |

Notes:
- The Common Voice score matches each place with a list of accepted spellings (aliases). With exact spelling only, the same outputs give 60.2% → 76.0%.
- The 80-clip benchmark set was used to tune v4, so it is not an independent test.
- `ORACLE` rows in the results files feed the true names into the prompt. They are a ceiling (≈96% recall), not a result.

### Caveats

- **Wrong real place.** On the Cairo test, 8 of 120 place clips got a *different real Cairo place* (e.g. "Tahrir" instead of "Tayaran"), plus 8 spelling twins. Fuzzy recall is 33.8% → 73.8%.
- **Confidence for "did you mean".** A per-name confidence score (rank-0 match score plus its lead over the next candidate) is right **92%** of the time when high. Use it to decide when to ask the user to confirm instead of trusting the name silently.
- Synthetic TTS results are optimistic. Real Egyptian-accented English is the true target and is not yet measured at scale.

## 6. Data sources and licences

| Data | Use here | Licence / condition |
|---|---|---|
| [Overture Maps](https://overturemaps.org) places, divisions, roads (release 2026-12-16.0) | gazetteers | Roads include OpenStreetMap data: **© OpenStreetMap contributors, ODbL 1.0**, attribution required; other themes under CDLA-Permissive-2.0 / ODbL per Overture's per-theme terms |
| [Piper TTS](https://github.com/rhasspy/piper) voices | synthetic dev/test audio | The L2-ARCTIC-based voice (Arabic speakers ABA, SKA, YBAA, ZHAA) is **CC BY-NC**: evaluation only, not for production training |
| [Common Voice 17 English](https://commonvoice.mozilla.org) (via `fixie-ai` HF mirror) | real-speech test | **CC0** |
| [ArzEn](https://huggingface.co/datasets/marioraafat10/arzen-clean) Egyptian Arabic-English | real Egyptian dev | HF copy says CC BY-SA, but the official page states no licence. **Ask the authors before any production use.** |
| [OpenAI Whisper Small](https://huggingface.co/openai/whisper-small) | model | MIT |
| [modulate/entity-transcription-benchmark](https://huggingface.co/datasets/modulate/entity-transcription-benchmark) | 80-clip pilot set | CC BY-SA 4.0 |

Audio clips from third-party datasets keep their original licences. See `data_survey/REPORT.md` and `data_survey/ACQUISITION.md` for the full survey.

## 7. Limitations

- No public corpus of Egyptian-accented English with Cairo place names exists. The main test set is synthetic.
- Retrieval works on the pass-1 *text*. If Whisper writes something far from the name, retrieval cannot find it (this is the ArzEn bottleneck).
- Retrieval can pick a different real place that sounds similar (see caveats).
- In translate mode, pass 2 sometimes rewords the sentence. A span-level merge of pass 1 and pass 2 is needed.
- The gazetteer has no alias merging yet (e.g. "Midan Tahrir" / "Tahrir Square").
- Two Whisper passes cost about 2× the time of one pass on clips where a name is retrieved.

## 8. Next steps

1. **Own recordings.** Record 20–50 consented Egyptian speakers reading Cairo place-name queries. This becomes the final test set (plan in `data_survey/REPORT.md`).
2. **LoRA fine-tuning** of Whisper on place-name speech (in progress), compared against and combined with the training-free pipeline.
3. **Audio-level retrieval.** Match candidates on Whisper encoder features (DTW, CB-Whisper style) rather than on pass-1 text, so names Whisper misspells badly can still be found.
4. Gazetteer alias merging and TTS alias mining.
5. Comparators: Whisper large-v3-turbo, Parakeet TDT v3; Cairo KenLM shallow fusion.

## Attribution

Map data © OpenStreetMap contributors, available under the Open Database License (ODbL), via Overture Maps Foundation.

## Git LFS and Audio Files

This repository uses Git LFS to manage large audio files.

When cloning the repository, make sure Git LFS is installed and run:

```bash
git lfs install
git lfs pull
git lfs fsck
```

Downloading the repository as a ZIP file may result in receiving LFS pointer files instead of the original audio recordings.

Always verify that the audio files are readable before running the speech recognition pipeline.