# Recording kit: real Egyptian speakers saying Cairo / Egypt place names

Goal: 20–50 consented speakers × 1 sheet (30 sentences, about 3 minutes each). This becomes
(1) the first real test of the system on Egyptian voices and (2) training data for the next LoRA round.

## What is in this folder
| File | What it is |
|---|---|
| `sheets/sheet_01.txt` … `sheet_10.txt` | What the speaker reads: 30 short tourist sentences each |
| `sentences.csv` | The same sentences with the place names in each one and whether the name is held out for testing |
| `heldout_test_names.csv` | 70 place names that are never used for training (none of them were in the LoRA training data) |
| `consent_form_ar_en.md` | Consent and release form (Arabic + English). Print or send as a Google Form; keep the signed copies |
| `metadata_template.csv` | One row per speaker: fill it in as you record |
| `segment_and_eval.py` | Cuts each recording into its 30 sentences and scores the system on them |

## How to record (for each speaker)
1. Get the signed consent form first. No consent, no recording.
2. Give the speaker one sheet. Rotate sheets: speaker 1 → sheet 01, speaker 2 → sheet 02, … speaker 11 → sheet 01 again.
3. Record on the speaker's own phone with any voice-recorder app. One file for the whole sheet is fine.
4. The speaker reads each sentence once, naturally, **as they would say the place to a taxi driver or a tourist**
   (Egyptian pronunciation is what we want), then pauses about 2 seconds before the next one.
   If they stumble, they repeat the whole sentence after a pause; note the sentence number in metadata (`notes`).
5. Half of the speakers record indoors (quiet room), half outdoors (street, café, car). Write which in `place`.
6. Name the file `sheet_XX.<ext>` (XX = sheet number) and put it in a folder named after the speaker ID:
   `recordings/S001/sheet_01.m4a`. Any format the phone gives is fine (m4a, mp3, wav, ogg).
7. Fill one row in `metadata.csv`.

## Speaker mix (aim)
- At least 20 Egyptians, mixed gender, ages 18–60, different home cities if possible.
- Optional: 5–10 foreign residents or tourists (any nationality) for the tourist case.
- **Test vs train split:** set `split = test` for speakers S001–S015 and `train` for the rest.
  Test speakers are never used for training. Their sentences with held-out names give the final number.

## After recording
Upload the `recordings/` folder and `metadata.csv` to the project files (or a Drive link), then run:

    python segment_and_eval.py recordings metadata.csv                     # system without LoRA
    python segment_and_eval.py recordings metadata.csv --adapter ../cairo_biasing/lora/lora_adapter

It prints place-name recall for Whisper alone and for the full system, on test speakers + held-out names.
If a file cannot be cut into exactly 30 sentences (long pauses inside sentences, background talk),
the script says so; split that file by hand into `sheet_XX_NN.wav` (NN = sentence number).

## Privacy and licence
- Recordings are personal data. Keep them in a private folder, do not post them publicly.
- The consent form asks for permission to use the recordings to build and test a commercial product.
  Have your supervisor or university check the wording before you start.
- Do not record anyone under 18.
