# Real speech data for Egyptian / Cairo place names: survey and recommendation

Date: 17 Dec 2026. Scope: English ASR of Cairo and Egyptian place names (Whisper Small + guarded prompting + trie).
Gap being filled: real human speech (not Piper TTS) saying Egyptian place names, ideally by Egyptian/Arab speakers.

## TL;DR
1. **No public corpus has Egyptian speakers saying Cairo place names in English at useful volume.** We checked about 40 datasets across 3 slices (accented English, Egyptian Arabic/code-switching, spoken-entity/travel/large English corpora).
2. **Best real-speech probe found: ArzEn** (Egyptian Arabic-English code-switching, 40 Egyptian speakers, studio interviews, CC BY-SA 4.0 per the HF copy, low Whisper leakage). It has **106 utterances (12.1 min) naming specific Egyptian places**, 65 of them in dev+test. Downloaded and verified (all 16 kHz, decode fine).
3. **First measurement on real Egyptian speech:** Whisper Small `task=translate` writes the correct English place name for only **43/137 mentions (31.4%)**. Cairo 25/42, Alexandria 10/23, but **Aswan 0/11, Ain Shams 0/7, Luxor 0/6, Hurghada 0/5, Sharm 0/4, Heliopolis 0/3**. Compare 94.8% on the English benchmark. With a simple place-name prompt it rises to **61.3% (84/137)**. This is the strongest evidence so far, on real Egyptian speech, that the project's contextual biasing matters.
4. **For the English production test set, we must record real speakers.** The plan is below (about 30 speakers x 15 min, about 2,000 to 3,000 place-name mentions, 1 to 2 weeks).
5. Public English sources with place names (LibriHeavy Egypt books, YODAS, TED by Egyptian speakers, Common Voice sentences) are useful for **LoRA/augmentation or extra dev**, not for the final test, because of leakage and non-Egyptian accents.

## Ranked recommendation

| Rank | Use | Data | Why | Caveats |
|---|---|---|---|---|
| 1 | **Final test (English)** | **Own recordings** (plan below) | Only way to get Egyptian-accented English + tourism names + zero leakage + clear license | Needs 1–2 weeks of collection |
| 2 | **Real-speech dev/test probe now** | **ArzEn place-name subset** (`arzen_place_mentions.csv`; 106 specific clips, train 41 / dev 30 / test 35) | Real Egyptian speakers, studio audio, speaker-disjoint splits, post-2020 release, low leakage | Speech is mostly Arabic; measures Arabic/code-switched → English name output (translate), not English read speech. Confirm license with ArzEn authors (CC BY-SA comes from the HF copy's LICENSE) |
| 3 | Accent-robustness dev (no place names) | **EdAcc C40** (2 Egyptian speakers, ~1 h conversation, CC BY-SA); **ArL2Eng** (396 Egyptian clips, CC-BY-4.0 per mirror, 2025, gated mirror / figshare) | Real Egyptian-accented English, post-Whisper release | 0 place names; ArL2Eng reads a fixed paragraph |
| 4 | Real-speech place-name test with **non-Arab** accents | **Common Voice EN** sentences that contain Egypt places (est. ~2.6k clips in CV17; CC0) | Free, many speakers, real speech | Mostly "Egypt/pyramids/Cairo/Alexandria", almost no neighbourhoods; Whisper may have seen CV; now distributed via Mozilla Data Collective (registration) |
| 5 | LoRA / augmentation (landmarks) | **LibriHeavy** Egypt-book cuts (~3,600 plausible lines, ~2,000 specific; timestamps given), **YODAS** manual-caption Egypt segments (CC-BY, audio on HF) | Large, segmented, license-OK | High Whisper leakage; native/old spellings (Assuan, Ghizeh) need normalization |
| 6 | Small accent dev probe (eval only) | **SLUE-TED** talks by Egyptian speakers (Bahia Shehab, Ghada Wali, eL-Seed on Manshiyat Naser) | Egyptian-accented English with Cairo names | CC-BY-NC-ND (no training), forced alignment needed, high leakage |
| 7 | Pronunciation variants (Egyptian way of saying local names) | **masri-podcast-300h** (478 specific mentions, word timestamps), **MGB-3** (~125 unique) | Shows how Egyptians actually say Tagamoa, Madinet Nasr, Sokhna | YouTube = high leakage; masri transcripts are ASR output; dev only after hand-checking |
| — | Do not use | GLOBE V3 (filtered by Whisper CER=0), Spoken-SQuAD (TTS), EGYSpeak (machine transcripts), AfriSpeech (no Egyptians, NC), FLEURS en_us test (already in our benchmark), Spoken Wikipedia (no Egypt articles read), SpokenWOZ/SLURP/Earnings (≤20 mentions) | | |

## Whisper Small on real Egyptian speech (ArzEn probe)
- Data: 106 ArzEn clips with specific Egyptian places, 137 place mentions after removing generic words (Egypt, Nile, Pyramids…). All splits are included; use only dev+test for reporting.
- Setup: faster-whisper `small`, int8, CPU, greedy, `task=translate` (source Arabic), no prompt. A hit means the English name (or a listed variant such as "Alex", "Sharm", "Nasr") appears in the output.
- Result: **31.4% (43/137)**. Typical failures: the place drops out ("I visited Egypt, Egypt, Egypt" for Luxor/Aswan), or Whisper hallucinates YouTube phrases ("you can find it in the description").
- Prompted run (`initial_prompt` = 21 common Egyptian place names, same decoding): **61.3% (84/137)**, almost double. Aswan 0→10/11, Ain Shams 0→6/7, Alexandria 10→18/23, Cairo 25→31/42, Maadi 1→4/5, Nasr City 1→4/4. Still missed: Hurghada 0/5, Luxor 2/6, Matrouh 0/3. About 1–2 of 106 outputs gained a prompt name that was not said; the other flagged cases were names really present but excluded as ambiguous (Dahab). Caveat: this 21-name list overlaps the names in the data, so it is an optimistic upper bound for a small fixed prompt. The project's retrieval pipeline over the 2,241-name Cairo gazetteer (`cairo_biasing/src/cairo_asr.py`) should be rerun on the dev+test part of this subset as the real-speech check.
- Caveat: exact-substring scoring is strict. Fuzzy/phonetic matching would raise the number a little, but the 0/11 for Aswan is not a spelling issue.

## Dataset facts (condensed)

| Dataset | License | Size | Egyptian/Arab speakers | Egypt place mentions | Access | Whisper leakage |
|---|---|---|---|---|---|---|
| ArzEn (`marioraafat10/arzen-clean`) | CC BY-SA 4.0 (HF copy; confirm) | 11.4 h, 6,208 utts | 40 Egyptian | 106 specific / 250 any | Open | Low |
| EdAcc | CC BY-SA | ~40 h | 2 Egyptian (C40) | 15 raw, 0 by Egyptians | Open | Low (2023) |
| ArL2Eng | CC-BY-4.0 (mirror) | 5.3 h | 396 Egyptian clips, all Arabic L1 | 0 (fixed paragraph) | Figshare / gated mirror | Low (2025) |
| L2-ARCTIC | CC BY-NC 4.0 | 27 h | 4 Arabic L1 | 0 | Open mirror | Low–mod |
| Speech Accent Archive | CC BY-NC-SA | ~2.1k speakers | 6 Egyptian, 102 Arabic | 0 | Open mirror | Mod–high |
| Common Voice EN | CC0 | 1.8M clips (CV17) | ~12 clips Arab-labelled | ~2.6k Egypt clips (est.), 0 by Arab-labelled speakers | Mozilla Data Collective | High |
| auros arabic-accented-english | Eval-only sample; paid full | 40 min sample | 6 Egyptian | unknown (talk about hometown) | Gated / paid | Low |
| MGB-3 | unclear | ~16 h | Egyptian YouTube | ~125 unique specific | Open mirrors | High |
| masri-podcast-300h | CC BY-NC (claimed) | 125 h | Egyptian | 478 specific | Open | High |
| MASC (Egy) | CC BY 4.0 | ~7.4 h subset | Egyptian | ~59 | Open | High |
| FLEURS ar_eg | CC BY 4.0 | 8 h read MSA | Egyptian | 6 sentences | Open | Low–mod |
| LibriHeavy small+medium | Apache-2.0 / PD audio | ~5.5k h | native | ~2,000 specific | Open | High |
| YODAS en (manual) | CC-BY | 2.5% scanned | mixed | ~100 in sample (~10k extrapolated incl. generic) | Open | High |
| SLUE-TED | CC-BY-NC-ND | 4.2k talks | some Egyptian speakers | ~230 specific | Open | High |
| VoxPopuli en | CC0 | 540 h | EU MEPs | ~68 specific | Open | Medium |

Full per-slice notes with sources live in this folder's history (agent reports summarized above). Hosts blocked from the container: youtube.com, archive.org, openslr.org, accent.gmu.edu, commons.wikimedia.org, lingualibre.org, dl.fbaipublicfiles.com.

## Recording plan (if nothing fits, and for the final test set)
**Goal:** a leak-free, license-clean, Egyptian-accented English test set of Cairo/Egypt place names, plus a disjoint train pool for a possible LoRA.

1. **Speakers:** 30–40 Egyptians (classmates, staff, family, and tour guides if possible), balanced by gender, with some older speakers. Collect only age band, gender, governorate and English level. No names in the metadata.
2. **Consent:** a short written form. Purpose: research + a production ASR model. License: CC BY 4.0, or internal use only if speakers prefer. Speakers may withdraw. Keep the forms offline.
3. **Prompts (3 types per speaker, ~15 min):**
   - **Read tourism sentences (60%).** Templates such as "How do I get from Zamalek to Khan el-Khalili?" and "Book a taxi to the Grand Egyptian Museum at 5 pm". Fill them from the project's Overture/OSM Cairo gazetteer, stratified by name frequency, with about 300 target names; each name is said by at least 5 speakers.
   - **Semi-spontaneous (30%).** Questions like "Describe how to get from your home to Tahrir", "Recommend 3 places to a tourist" (the same idea as the ArzEn travel questions that produced most of its place names). Transcribe by hand.
   - **Isolated names (10%).** Each name said once, for pronunciation lexicon / keyword spotting.
4. **Recording:** phone apps in realistic conditions (indoor, street, car), 16 kHz+ WAV. A simple tool is enough: a Gradio/Streamlit page on HF Spaces, or a shared-folder workflow with a prompt sheet. Record a second take in a noisy place for 20% of the prompts.
5. **Transcription:** prompts give the reference for the read part. Spontaneous parts: Whisper large-v3 draft, then a human fix, with place names tagged with gazetteer IDs (span + canonical name + accepted spellings).
6. **Splits:** split **by speaker and by name**. Test = 10–12 speakers and includes ~30% of names never seen in any prompt or train text (to measure open-vocabulary recall). Dev = 5 speakers. Train pool = the rest (for LoRA only).
7. **Expected size:** 35 speakers x 15 min ≈ 9 h; roughly 2,500 place-name tokens. Enough for recall confidence intervals of about ±2 points.
8. **Metrics:** entity recall (exact + phonetic match), entity CER, overall WER, and hallucination rate on negatives (no-place sentences, ~15% of prompts).

## Files in this folder
- `REPORT.md`: this report.
- `arzen_place_mentions.csv`: all ArzEn utterances with Egyptian place hits (split, file, speaker, places, transcript). `specific=True` are the 106 non-generic ones.
- `egypt_places.txt`: the 168-name English gazetteer used for counting (not the production gazetteer).
- `probe_results.json`: Whisper Small translate outputs per mention. `probe_prompt.json`: prompted run (when finished).
- `hits/`: LibriHeavy hits with timestamps, SLUE-TED Egypt talks, VoxPopuli hits, YODAS sample hits, YouTube-Commons Egypt tourism candidates.
- `arzen_places_audio/`: the 106 specific ArzEn place clips (FLAC, CC BY-SA 4.0, LICENSE inside), paths match the `file` column.
- `scripts/`: matcher (`places.py`, with Arabic forms), subset/download/probe scripts.
