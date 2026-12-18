"""Cut each speaker's sheet recording into the 30 sentences and score the system on them.

Folder layout expected:
  recordings/<speaker_id>/sheet_XX.<wav|mp3|m4a|ogg>   (one file per sheet, 2 s pause between sentences)
  or recordings/<speaker_id>/sheet_XX_NN.<ext>          (one file per sentence, NN = sentence number)
  metadata.csv  (speaker_id, sheet, gender, age_range, first_language, city, phone_model, place[indoor/street], split[test/train])

Run:  python segment_and_eval.py recordings metadata.csv [--adapter ../cairo_biasing/lora/lora_adapter]
Writes segments/<speaker>/sheet_XX_NN.wav, results.jsonl, and prints recall on held-out names (test speakers only).
"""
import argparse, glob, json, os, re, sys
import numpy as np, pandas as pd, librosa, soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cairo_biasing", "src"))
ap = argparse.ArgumentParser(); ap.add_argument("rec"); ap.add_argument("meta"); ap.add_argument("--adapter")
ap.add_argument("--gaz", default=os.path.join(HERE, "..", "cairo_biasing", "real_cv_test", "egypt_tourism_gazetteer.csv"))
a = ap.parse_args()
S = pd.read_csv(os.path.join(HERE, "sentences.csv")); meta = pd.read_csv(a.meta)
os.makedirs(os.path.join(HERE, "segments"), exist_ok=True)

def split_sheet(y, n=30):
    """Silence-based split; lowers the silence threshold until exactly n chunks are found."""
    for top_db in (35, 30, 40, 25, 45, 20):
        iv = librosa.effects.split(y, top_db=top_db, frame_length=2048, hop_length=512)
        merged = []                       # merge chunks separated by < 0.6 s (pauses inside a sentence)
        for s, e in iv:
            if merged and s - merged[-1][1] < 0.6 * 16000: merged[-1][1] = e
            else: merged.append([s, e])
        merged = [m for m in merged if m[1] - m[0] > 0.4 * 16000]
        if len(merged) == n: return merged
    return None

segs = []
for spk_dir in sorted(glob.glob(os.path.join(a.rec, "*"))):
    spk = os.path.basename(spk_dir)
    for f in sorted(glob.glob(os.path.join(spk_dir, "sheet_*"))):
        m = re.match(r"sheet_(\d+)(?:_(\d+))?\.", os.path.basename(f))
        if not m: continue
        sheet = int(m.group(1)); y = librosa.load(f, sr=16000, mono=True)[0]
        out = os.path.join(HERE, "segments", spk); os.makedirs(out, exist_ok=True)
        if m.group(2):
            num = int(m.group(2)); p = os.path.join(out, f"sheet_{sheet:02d}_{num:02d}.wav"); sf.write(p, y, 16000)
            segs.append((spk, sheet, num, p)); continue
        iv = split_sheet(y, 30)
        if iv is None:
            print(f"!! {spk} sheet {sheet}: could not find 30 sentences, cut this file by hand"); continue
        for num, (s, e) in enumerate(iv, 1):
            p = os.path.join(out, f"sheet_{sheet:02d}_{num:02d}.wav")
            sf.write(p, y[max(0, s - 3200):e + 3200], 16000); segs.append((spk, sheet, num, p))
print(len(segs), "sentences")

from cairo_asr import CairoASR
import methods as M
asr = CairoASR(a.gaz, adapter=a.adapter)
rows = []
for spk, sheet, num, p in segs:
    r = S[(S.sheet == sheet) & (S.num == num)].iloc[0]; o = asr.transcribe(p)
    names = json.loads(r.names)
    rows.append(dict(speaker=spk, sheet=sheet, num=num, sentence=r.sentence, names=names, split_by_name=r.split_by_name,
                     pass1=o["first_pass"], final=o["text"], cands=[c[0] for c in o["candidates"]],
                     hit1=[M.fold(n) in M.fold(o["first_pass"]) for n in names], hit=[M.fold(n) in M.fold(o["text"]) for n in names]))
with open(os.path.join(HERE, "results.jsonl"), "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
d = pd.DataFrame(rows).merge(meta[["speaker_id", "split"]].drop_duplicates(), left_on="speaker", right_on="speaker_id", how="left")
for lab, x in [("TEST speakers, held-out names", d[(d.split == "test") & (d.split_by_name == "test")]), ("all speakers, all names", d)]:
    h1 = sum(sum(v) for v in x.hit1); h = sum(sum(v) for v in x.hit); n = sum(len(v) for v in x.names)
    if n: print(f"{lab}: {n} names | Whisper pass 1 {h1/n:.1%} | system {h/n:.1%}")
