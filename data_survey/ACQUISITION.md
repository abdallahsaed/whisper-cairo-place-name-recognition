# Acquiring real speech of Egyptian place names: paid, licensed, academic and DIY options

Date: 17 Dec 2026. Companion to `REPORT.md` (open data survey). [V] = read on the vendor/source page. [E] = estimate.
Nothing was bought, signed, submitted, or requested; every contact step below needs you.

## Bottom line
- **No catalog anywhere (paid or academic) sells English speech of Cairo tourism/navigation place names.** Paid sets fix the *accent* gap only.
- **LDC data is research-only** unless you hold a for-profit membership [V], so it can't go into the production model. CSLU corpora (Foreign Accented English) are non-commercial too [V].
- **The place-name gap can only be closed by a custom collection.** The cheapest strong route is DIY, at about **$350–500 (≈ EGP 19k–27k) for ~10 h / ~50 speakers**. Managed vendors cost roughly $600 to $20k+.

## Ranked options

| # | Option | What you get | License for commercial training | Cost | Time | Place-name fit | How |
|---|---|---|---|---|---|---|---|
| 1 | **DIY: Egyptian students + recording web app** | 40–50 Egyptian speakers × ~200 tourism prompts (~12 min speech each), 16 kHz | Yours, via a signed consent and rights form | EGP 200–300 per 40-min session; ≈ **EGP 13–16k ≈ $240–300** including re-records and QA [E] | 2–4 weeks | **Exact** | HF Space/Gradio recorder + Google Form consent |
| 2 | **Prolific** (foreign-tourist accents; Egypt is an eligible country [V]) | Self-recorded prompts via your app link | Your terms | Min reward $8/h; fee 33.3% academic / 42.9% corporate [V]. 10–15 speakers ≈ **$110–170** [E] | Days | **Exact** | Self-serve account (academic email gets the lower fee) |
| 3 | **Appen ENA_ASR001** "English (Arabic – Levant/Egypt)", en-EG | 28.5 h conversational + read + digits + names + commands, transcribed, lexicon; **8 kHz telephony**, 2014 [V] | Licensed for ASR training [V]; terms by quote | Quote only | Stock | Accent yes, place names few | appen.com/data-catalog/audio-catalogue/ena-asr001 |
| 4 | **auros.ai Arabic-accented English** (full set) | Spontaneous English, ≥20 min/speaker; sample is 6/20 Egyptian [V] | Full set: licence to train/fine-tune/test [V] (confirm commercial); sample: eval-only | Quote only | Days–weeks | Accent yes, places no | HF `auros-ai/arabic-accented-english-sample` → datasets@auros.ai |
| 5 | **OrienTel "English as spoken in Egypt"** | 500 Egyptians reading English over the phone; sister DBs include **place/business names, directory assistance** [V] | ELRA/Appen commercial licence [E] | Related OrienTel Egypt DBs €15–22.5k [V], too costly | Unknown | Best vendor fit, but 8 kHz and ~2003 | Not found in any catalog: ask ELDA/Appen if it is distributed |
| 6 | **Managed custom collection with a published rate**: SpeechData.ai / Spirelight | Your prompts, recruited speakers | Commercial [V] | **$60–95 per audio hour** [V]; 10 h ≈ $600–950 + minimum | Weeks, pilot first | Exact | Quote form |
| 7 | **Cairo / regional vendors**: DataSmart (Giza), Corpshore (Cairo), Bayanat Labs | Custom Egyptian collection | Negotiated | Quote; Corpshore claims 50–70% below US vendors; Bayanat 2-week pilot [V] | ~2+ weeks | Exact | Quote request with the same spec |
| 8 | Big vendors (Appen, Defined.ai, Shaip, LXT, DataForce) | Fully managed | Work-for-hire | Quote; Shaip budget bands start "<$20k" [V] | 3–8 weeks [E] | Exact | Sales |
| 9 | **Free CC-BY add-ons**: YODAS2.1 (`espnet/yodas2.1`, CC-BY, ungated [V]) and YouTube CC-BY tour-guide channels (`sushan98/youtube-creative-commons-1m-videos`, PleIAs YouTube-Commons) | Grep text JSONs, download only matching audio tars (~1.4 GB each), cut segments | CC-BY, attribution [V] | Free (compute/bandwidth) | Days | Landmarks, mixed accents; high Whisper leakage → LoRA only | We can do this here; HF is allowlisted |
| 10 | Speecon Egyptian Arabic (ELRA) | 550 Egyptians, includes elicited **city names** in Arabic [V] | ELRA licence | Quote | Stock | Partial (Arabic) | ELDA |
| 11 | Common Voice sentence submission / Lingua Libre | Your sentences recorded by the community | CC0 / CC-BY-SA | Free | Months; random accents | Weak | Not reliable for Egyptian speakers |
| — | Research-only (not for production) | LDC CSLU Foreign Accented English (Arabic L1 included), CALLHOME Egyptian, Speech Accent Archive (NC), QASR (NC), IDEA (7 Egypt samples, licence by request) | No | LDC Data Scholarship is free (proposal + advisor letter; ~Sep 15 / ~Jan 15 deadlines) | 1–3 months | Low | Only for a paper-side evaluation |

Other notes:
- SpeechData.ai sells Egyptian Arabic conversation at $65/h [V] (Arabic only).
- A sub-search reported that Amazon MTurk closed on 30 Sep 2026 (mturk.com/help). Not double-checked.
- The **ArzEn licence is not stated on the official page** [V]. Only the HF copy says CC BY-SA. Email the authors (Injy Hamed et al.) for written production permission before shipping anything trained on it.

## Recommended acquisition plan
1. **Now, at zero cost:** mine YODAS2.1 plus CC-BY YouTube Egyptian tour-guide videos for landmark segments, to use as LoRA training data only.
2. **Week 1–3: run the DIY collection** (prompt list from the Cairo gazetteer; 40 students + 10–15 Prolific foreigners; speaker- and name-disjoint test split). Budget **≈ $400**. This is the production test set and the core LoRA data.
3. **In parallel, ask for 3 quotes** with one identical spec: 300 place names in tourism sentences, ~50 speakers (35 Egyptian, 15 foreign), 10 h, 16 kHz WAV, verbatim transcripts with place spans, signed consent, perpetual commercial training licence, 1-hour pilot first. Send it to (a) SpeechData.ai, (b) DataSmart or Corpshore in Cairo, (c) Appen for ENA_ASR001 pricing and to ask whether OrienTel Egypt-English is still available. Buy only if the DIY collection falls short.
4. **Optional accent boost for the LoRA:** auros.ai full set, if the quote is reasonable and the licence covers commercial training.
5. **Licence hygiene:** get written permission for ArzEn, and keep every source's licence in a manifest next to the training data.
