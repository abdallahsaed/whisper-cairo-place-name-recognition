# Whisper Cairo Place-Name Recognition

Speech recognition models mishear Cairo and Egyptian place names. This project makes **Whisper Small** write them correctly in English speech, on an ordinary CPU, in two stages:

1. **Look up and hint (no training).** Words that sound like a known place are matched against a list of place names, and Whisper listens again with the best matches as a hint.
2. **Light fine-tuning (LoRA).** A small adapter teaches Whisper to handle short place-name queries better.

| What was said | Whisper Small | This system |
|---|---|---|
| Let's meet in front of **El Khawas** at six. | Let's meet in front of **El Kawaz** at 6. | Let's meet in front of **El Khawas** at 6. |
| How do I get to **Al Khalifa Al Qaher Street** from here? | How do I get to **alcohol for Alcahar Street** from here? | How do I get to **Al Khalifa Al Qaher Street** from here? |
| Is there a bus from **Al Wehda Square** to Al Cornish Street? | is there a bus from **Alweida Square** to Al Cornish Street. | Is there a bus from **Al Wehda Square** to Al Cornish Street? |

*(Clips `cairo000`, `cairo006` and `cairo007` of the synthetic test set.)*

## How it works

One real clip from the test set, step by step:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "rankSpacing": 30}}}%%
flowchart TD
    A["<b>Someone says</b><br/>Let's meet in front of El Khawas at six."]
    B["<b>1. Whisper listens</b><br/>Let's meet in front of <b>El Kawaz</b> at 6."]
    C["<b>2. Look up names that sound similar</b><br/>El Khawas, El Khasa, El Khazan, Al-Aguza"]
    D["<b>3. Whisper listens again, with these names as a hint</b>"]
    E["<b>4. Safety check</b><br/>Does the new text look right?"]
    F["<b>Final text</b><br/>Let's meet in front of <b>El Khawas</b> at 6."]
    G["Keep the first text"]
    A --> B
    B -->|"unsure about a word"| C
    C --> D
    D --> E
    E -->|"yes"| F
    E -->|"no"| G
    C -.->|"no similar name"| G
    class A,G plain
    class B bad
    class C,D,E step
    class F good
    classDef plain fill:#f3f4f6,stroke:#6b7280,color:#111827
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#111827
    classDef step fill:#dbeafe,stroke:#2563eb,color:#111827
    classDef good fill:#dcfce7,stroke:#16a34a,color:#111827
```

The LoRA adapter, when it is switched on, is used in both listening steps. Settings and training are in [Method details](#method-details).

## Run with Docker

```bash
docker pull ghcr.io/abdallahsaed/proj-g01:submission
docker run --rm ghcr.io/abdallahsaed/proj-g01:submission
```

Nothing else to install. After the download it runs offline on CPU. It evaluates the three systems on the first 20 test clips, then prints an error analysis, the LoRA training curve and the saved full results. It takes a few minutes.

| Goal | Command |
|---|---|
| Transcribe your own recordings | `docker run --rm -v "$PWD/my_audio:/in" ghcr.io/abdallahsaed/proj-g01:submission` |
| Save the results to a folder | `docker run --rm -v "$PWD/out:/out" ghcr.io/abdallahsaed/proj-g01:submission` |
| Run the full 150-clip test (about 15 minutes) | `docker run --rm -e N_CLIPS=150 ghcr.io/abdallahsaed/proj-g01:submission` |

On Windows Command Prompt, write `%cd%` instead of `$PWD`. More details are in [`docker/README.md`](docker/README.md).

## Results

| Test set | Metric | Whisper Small | + Hint (v4) | + Hint + LoRA |
|---|---|---|---|---|
| **Real speech**: Common Voice, 343 clips, 284 speakers, mixed accents | Place names correct | 72.2% | 84.5% | **86.9%** |
| | Word error rate (WER) | 12.1% | 11.2% | **10.0%** |
| **Synthetic speech**: Cairo test, 150 clips | Place names correct | 17.5% | 68.1% | **80.6%** |
| | Word error rate (WER) | 21.7% | 10.5% | **6.7%** |

How to read these numbers:

- **On real speech, most of the gain comes from the hint.** The extra gain from LoRA (84.5% to 86.9%) is not statistically significant: 17 names fixed, 8 broken, p = 0.11.
- **LoRA makes long, general speech worse.** On conversational People's Speech clips, WER rises from 11.0% (hint only) to 14.5%. Use the adapter for short place-name queries only.
- **The synthetic test is not the real target.** It uses text-to-speech voices. The real test uses real people, but with mixed accents and mostly well-known places. Egyptian speakers saying Cairo street and district names in English have not been measured at scale yet.

[Detailed results](#detailed-results) are below.

## Where the project stands

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300, "rankSpacing": 15}}}%%
flowchart LR
    subgraph S1["Done"]
        direction TB
        a1["Place lists<br/>for Cairo and Egypt"] ~~~ a2["Look-up and hint system"] ~~~ a3["LoRA fine-tuning"] ~~~ a4["Tests on real and<br/>synthetic speech"] ~~~ a5["Public Docker image"]
    end
    subgraph S2["In progress"]
        direction TB
        b1["Recording our own<br/>speakers (just started)"]
    end
    subgraph S3["Next"]
        direction TB
        c1["Record foreign speakers"] ~~~ c2["Test on real Cairo<br/>place-name speech"] ~~~ c3["Second LoRA with<br/>conversational speech"]
    end
    S1 --> S2 --> S3
    style S1 fill:none,stroke:#16a34a
    style S2 fill:none,stroke:#d97706
    style S3 fill:none,stroke:#6b7280
    class a1,a2,a3,a4,a5 good
    class b1 prog
    class c1,c2,c3 plain
    classDef good fill:#dcfce7,stroke:#16a34a,color:#111827
    classDef prog fill:#fef3c7,stroke:#d97706,color:#111827
    classDef plain fill:#f3f4f6,stroke:#6b7280,color:#111827
```

The full list is in [Next steps](#next-steps).

## Run with Python

The audio files are stored with **Git LFS**, so install it before cloning:

```bash
git lfs install
git clone https://github.com/abdallahsaed/whisper-cairo-place-name-recognition.git
cd whisper-cairo-place-name-recognition
git lfs pull
git lfs fsck
```

> Downloading the repository as a ZIP file may give you small LFS pointer files instead of the audio. If a `.wav` file will not open, run `git lfs pull` in a proper clone.

Install the packages (the same versions as the Docker image, which uses Python 3.13):

```bash
pip install torch==2.15.0 transformers==5.27.0 peft==0.22.0 accelerate==1.16.0 \
    librosa==1.1.0 soundfile==0.14.0 numpy==2.5.5 pandas==3.1.2 \
    jellyfish==1.3.0 rapidfuzz==4.0.0 wordfreq==3.1.1
```

A Windows setup is described in [`ENVIRONMENT.md`](ENVIRONMENT.md).

Transcribe a clip from the command line. This uses the hint only, without LoRA:

```bash
cd cairo_biasing/src
python cairo_asr.py ../cairo_gazetteer.csv ../test/audio/cairo000.wav
```

Use the full system, with LoRA, from Python (also inside `cairo_biasing/src`):

```python
from cairo_asr import CairoASR

asr = CairoASR("../cairo_gazetteer.csv", adapter="../lora/lora_adapter")  # leave out adapter= for hint only
out = asr.transcribe("../test/audio/cairo000.wav")

out["text"]          # final transcript
out["first_pass"]    # transcript before the hint
out["candidates"]    # place names that were looked up, with match scores
out["fallback"]      # True if the safety check kept the first transcript
```

Expect about 2 to 2.5 seconds per short clip on 4 CPU cores. The first run downloads Whisper Small from Hugging Face.

For Egyptian Arabic or mixed Arabic-English speech, `CairoASR(gazetteer, task="translate", language="ar")` writes English text. This mode is experimental (see the ArzEn row in the detailed results).

## Method details

This is version **v4** of the method. Words are compared by sound with Metaphone, and only words Whisper is unsure about are looked up. The second pass also gives a small score bonus for writing the hinted names. The safety check keeps the first text if the second one loops or loses more than half the words. Settings: 5 candidates, match threshold 0.65, confidence gate 0.8, score bonus 3.0. Names that pass 1 already spelled exactly as in the place list are protected.

Earlier variants are kept in `methods.py` and `ipa.py` for comparison. Boosting the full place list instead of a few candidates doubled WER in its strongest setting, and matching on IPA was no better than Metaphone.

### LoRA fine-tuning

| | |
|---|---|
| Base model | `openai/whisper-small`, revision `973afd2` |
| Adapter | rank 16 on the attention layers of encoder and decoder, 3.5 M trainable parameters (1.4%) |
| Synthetic training data | 2,000 Piper TTS clips, part of them with street noise added |
| Real training data | about 720 Common Voice clips with non-US accents |
| Training | 680 steps, batch size 4, about 2 hours on CPU |

- **Learning to use hints.** Many training examples include a prompt with the right name, similar-sounding wrong names, or only wrong names, so the model learns when to trust the hint.
- **Kept separate from the tests.** Synthetic training names exclude the names in the dev, Cairo and Common Voice tests. The voices, sentence templates and Common Voice speakers also differ. One test name (Hadaiq el Qubbah) appears in training under other spellings; the hint-only system already gets it right, so it does not affect the LoRA gain.
- **LoRA needs the hint.** The adapter without the look-up reaches only 25.0% on the synthetic test and 71.4% on real speech.

## Detailed results

A name counts as correct only if it is spelled correctly in the transcript.

| Test set | Speech | Whisper Small → system | WER | Notes |
|---|---|---|---|---|
| Cairo test, hint | synthetic, 9 voices | 17.5% → 68.1% | 21.7% → 10.5% | 160 names: 81 fixed, 0 broken |
| Cairo test, hint + LoRA | synthetic | 17.5% → 80.6% | 21.7% → 6.7% | 101 fixed, 0 broken; better than hint only (p = 0.003) |
| Cairo test, 5 dB street noise, hint (v2) | synthetic + noise | 16.2% → 59.4% | 23.1% → 13.0% | measured with an earlier version |
| Common Voice 17, hint | real, mixed accents | 72.2% → 84.5% | 12.1% → 11.2% | 367 names: 47 fixed, 2 broken |
| Common Voice 17, hint + LoRA | real, mixed accents | 72.2% → 86.9% | 12.1% → 10.0% | 62 fixed, 8 broken |
| Common Voice 17, less famous names only | real, mixed accents | 53.1% → 74.8% (hint) → 78.9% (+ LoRA) | – | 147 names |
| ArzEn, translate mode, hint | real Egyptian, Arabic-English | 20.2% → 25.0% | – | 84 names in 65 clips; the first pass is the bottleneck |
| General benchmark, hint | real, world place names | 89.6% → 90.9% | 10.8% → 10.7% | 80 clips, used to tune v4, so not an independent test |
| General benchmark, hint + LoRA | real, world place names | 89.6% → 88.3% | 10.8% → 12.8% | LoRA does not help here |

- The Common Voice score accepts several spellings of the same place. With one exact spelling only, the hint takes it from 60.2% to 76.0%.
- On the synthetic test, none of the 30 clips without a place had a false name added. On the general benchmark, 4 of 24 did, using a list of 32,000 world cities.
- `ORACLE` rows in the result files put the true names in the prompt. They show the ceiling (about 96%) and are not a result of the system.

To re-score the saved Common Voice outputs without running any model:

```bash
pip install jiwer pyahocorasick
cd cairo_biasing/real_cv_test
PYTHONPATH=../../data_survey/real_speech_scout/code python cv_score.py cv_k5.jsonl     # hint only
PYTHONPATH=../../data_survey/real_speech_scout/code python cv_score.py cv_LORA.jsonl   # hint + LoRA
```

In the output for `cv_LORA.jsonl`, the column `B0` is the LoRA model's own first pass, not plain Whisper.

## Limitations

- **30-second limit.** Longer audio is cut at 30 seconds without a warning. Split long recordings first.
- **It can pick the wrong real place.** On the synthetic test, the hint-only system wrote a different Cairo place in 8 of 120 clips, for example "Tahrir" instead of "Tayaran". When the written name was the top match with a lead over the next candidate, it was right 92% of the time (72 of 78). In other cases, an application should ask "did you mean …?".
- **Only listed names can be fixed.** Names missing from the place list get no hint.
- **The first pass matters.** If Whisper writes something that sounds nothing like the name, the look-up cannot find it.
- **Spelling variants are not merged.** "Midan Tahrir" and "Tahrir Square" are separate entries.
- **Two passes take longer.** Clips where a name is looked up need about twice the time.
- **Most experiment scripts need path edits.** Training, evaluation and data-building scripts contain paths from the original machine (`/home/user/...`). The general benchmark run also needs files that are not in this repository. `cairo_asr.py`, `methods.py`, the Docker image and `recording_kit/segment_and_eval.py` work without edits.

## Repository layout

```
cairo_biasing/
  src/
    cairo_asr.py            ← start here: the full pipeline (CairoASR class + command line)
    methods.py              look-up, score bonus and safety check
    run.py, evaluate.py     experiment runner and scorer
    make_devset.py          builds the synthetic dev and test sets
    fetch_overture.py, build_gazetteer.py, egypt_gazetteer.py   build the place lists
    arzen_eval.py, ipa.py, queue*.sh   ArzEn evaluation, IPA experiment, run scripts
  lora/                     fine-tuning: training data lists, training and evaluation code, logs
    lora_adapter/           the trained adapter
  cairo_gazetteer.csv       2,241 Cairo place names
  egypt_gazetteer.csv       2,474 names across Egypt
  dev/, test/               150 synthetic clips each, with no shared names
  real_cv_test/             real-speech test: 343 clips, 2,579-name list, scripts, outputs
  runs/, results_*.csv      raw outputs and scores
docker/, Dockerfile         the Docker image and its evaluation script
.github/workflows/          builds and publishes the image
recording_kit/              kit for recording real speakers: 10 reading sheets, consent form, scoring script
data_survey/                survey of about 40 speech datasets, licences and acquisition options
ENVIRONMENT.md              tested Windows setup
```

## Next steps

1. **Record real speakers, mainly foreigners.** Visitors and foreign residents saying Cairo place names in English are the main target, alongside Egyptian speakers. Speakers will be split between training and testing, and recordings are made with consent and kept out of this public repository.
2. **Test on those recordings** to get the first real measurement on Cairo streets and districts.
3. **Train a second LoRA** that includes conversational speech, so general transcription does not get worse.
4. **Merge spelling variants** in the place list.
5. **Search in the audio itself**, not only in the first transcript, to find names that Whisper misspells badly.
6. **Compare with other models**, such as Whisper large-v3-turbo and Parakeet TDT v3.

## Data sources and licences

| Data | Use here | Licence / condition |
|---|---|---|
| [Overture Maps](https://overturemaps.org) places, divisions, roads (release 2026-12-16.0) | place lists | Roads include OpenStreetMap data: **© OpenStreetMap contributors, ODbL 1.0**, attribution required; other themes under CDLA-Permissive-2.0 / ODbL per Overture's per-theme terms |
| [Piper TTS](https://github.com/rhasspy/piper) voices, dev and test | synthetic dev/test audio | The L2-ARCTIC-based voice (Arabic speakers ABA, SKA, YBAA, ZHAA) is **CC BY-NC**: evaluation only, not for production training |
| Piper TTS voices, LoRA training (LibriTTS-R, VCTK, joe) | synthetic training audio | Trained on CC BY 4.0 / CC0 data |
| [Common Voice 17 English](https://commonvoice.mozilla.org) (via `fixie-ai` HF mirror) | real-speech test and LoRA training, with different speakers | **CC0** |
| [DEMAND](https://zenodo.org/records/1227121) | street noise | CC BY 4.0 |
| [ArzEn](https://huggingface.co/datasets/marioraafat10/arzen-clean) Egyptian Arabic-English | real Egyptian dev | HF copy says CC BY-SA, but the official page states no licence. **Ask the authors before any production use.** |
| [OpenAI Whisper Small](https://huggingface.co/openai/whisper-small) | model | MIT |
| [modulate/entity-transcription-benchmark](https://huggingface.co/datasets/modulate/entity-transcription-benchmark) | general benchmark (80 clips) | CC BY-SA 4.0 |

Audio clips from third-party datasets keep their original licences. See [`data_survey/REPORT.md`](data_survey/REPORT.md) and [`data_survey/ACQUISITION.md`](data_survey/ACQUISITION.md) for the full survey.

**Attribution:** Map data © OpenStreetMap contributors, available under the Open Database License (ODbL), via Overture Maps Foundation.
