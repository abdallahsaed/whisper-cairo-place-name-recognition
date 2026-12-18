"""Batch run for the course container (offline).
Default input: the 150-clip synthetic Cairo test set baked into the image (place names and voices held out from tuning
and from LoRA training). Each clip is transcribed by plain Whisper Small (baseline) and by the full system
(pass 1 -> phoneme retrieval of Cairo names -> prompted pass 2 + trie bonus -> guard, with the LoRA adapter).
If /in holds audio files (wav/mp3/m4a/aac/mp4/ogg), those are transcribed instead (no references, so no scores).
Outputs in /out: results.csv (per clip), summary.md and summary.json (place-name recall and WER)."""
import glob, json, os, subprocess, sys, time
import numpy as np, pandas as pd, torch
from rapidfuzz.distance import Levenshtein
sys.path.insert(0, "/app/src")
import methods as M
from cairo_asr import CairoASR

OUT = os.environ.get("OUT_DIR", "/out"); IN = os.environ.get("IN_DIR", "/in")
N = int(os.environ.get("N_CLIPS", "150")); USE_LORA = os.environ.get("USE_LORA", "1") == "1"
os.makedirs(OUT, exist_ok=True)


def load(f):
    import imageio_ffmpeg
    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", f, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


user = sorted(f for f in glob.glob(os.path.join(IN, "*")) if os.path.isfile(f))
if user:
    items = [dict(id=os.path.basename(f), path=f, ref=None, names=[]) for f in user]
else:
    d = pd.read_csv("/app/data/cairo_test.csv").head(N)
    items = [dict(id=r.id, path=f"/app/data/audio/{r.id}.wav", ref=r.transcript, names=json.loads(r.names))
             for r in d.itertuples()]
print(f"{len(items)} clips ({'from /in' if user else 'built-in Cairo test set'}); LoRA={'on' if USE_LORA else 'off'}", flush=True)

t0 = time.time()
base = CairoASR("/app/gazetteer.csv")                                   # plain Whisper Small = its pass 1
sysm = CairoASR("/app/gazetteer.csv", adapter="/app/lora_adapter") if USE_LORA else base
norm = base.tok.normalize
rows = []
for i, it in enumerate(items, 1):
    y = load(it["path"])
    with torch.inference_mode():
        b0, _ = base._pass1(base.proc(y, sampling_rate=16000, return_tensors="pt").input_features)
    o = sysm.transcribe(y)
    r = dict(id=it["id"], reference=it["ref"] or "", whisper_small=b0, system=o["text"],
             candidates="; ".join(c[0] for c in o["candidates"]), fallback=o["fallback"], seconds=round(o["seconds"], 2),
             names="; ".join(it["names"]))
    if it["ref"]:
        r["hits_whisper"] = sum(M.fold(n) in M.fold(b0) for n in it["names"])
        r["hits_system"] = sum(M.fold(n) in M.fold(o["text"]) for n in it["names"])
        rw, b, s = norm(it["ref"]).split(), norm(b0).split(), norm(o["text"]).split()
        r["ref_words"], r["err_whisper"], r["err_system"] = len(rw), Levenshtein.distance(rw, b), Levenshtein.distance(rw, s)
    rows.append(r)
    print(f"[{i}/{len(items)}] {it['id']}\n  whisper: {b0}\n  system : {o['text']}", flush=True)

df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "results.csv"), index=False)
summ = dict(clips=len(df), minutes=round((time.time() - t0) / 60, 1), lora=USE_LORA, input="/in" if user else "cairo_test")
if not user:
    n = sum(len(it["names"]) for it in items); w = int(df.ref_words.sum())
    summ.update(place_names=n, recall_whisper=round(df.hits_whisper.sum() / n, 3), recall_system=round(df.hits_system.sum() / n, 3),
                wer_whisper=round(df.err_whisper.sum() / w, 3), wer_system=round(df.err_system.sum() / w, 3))
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
with open(os.path.join(OUT, "summary.md"), "w") as f:
    f.write("# Cairo place-name ASR: batch results\n\n")
    if not user:
        f.write(f"{summ['clips']} clips, {summ['place_names']} place names (synthetic Cairo test set, held-out names and voices).\n\n"
                "| | Whisper Small | Our system (v4 prompting + LoRA) |\n|---|---|---|\n"
                f"| Place-name recall | {summ['recall_whisper']:.1%} | {summ['recall_system']:.1%} |\n"
                f"| WER | {summ['wer_whisper']:.1%} | {summ['wer_system']:.1%} |\n\n")
    f.write(f"Run time: {summ['minutes']} min on CPU. Per-clip transcripts: results.csv.\n")
print(open(os.path.join(OUT, "summary.md")).read(), flush=True)
