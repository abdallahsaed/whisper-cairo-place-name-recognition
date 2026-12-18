"""Default command of the submission image: load the saved system and evaluate it on held-out test data (CPU, < 5 min).

1. Live evaluation on the first N_CLIPS (default 20) clips of the synthetic Cairo test set (names and voices never used for
   tuning or LoRA training): plain Whisper Small vs v4 retrieval prompting vs v4 + LoRA. Prints place-name recall and WER.
2. Error analysis: names fixed / broken / still wrong (with what was written), wrong names added to no-place clips.
3. LoRA training curve (loss per 10 steps, from the saved training log).
4. Reference results of the full 150-clip runs saved in the repository.
No training happens. Outputs are also written to /out (results.csv, summary.md, training_loss.csv) when /out is mounted.
Audio files mounted at /in are transcribed instead of step 1 (no references, so no scores)."""
import glob, json, os, random, subprocess, sys, time
import numpy as np, pandas as pd, torch
from rapidfuzz.distance import Levenshtein
sys.path.insert(0, "/app/src")
import methods as M
from cairo_asr import CairoASR
import imageio_ffmpeg

random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.use_deterministic_algorithms(True, warn_only=True)
OUT = os.environ.get("OUT_DIR", "/out"); IN = os.environ.get("IN_DIR", "/in")
N = int(os.environ.get("N_CLIPS", "20")); THREADS = int(os.environ.get("THREADS", "4"))
os.makedirs(OUT, exist_ok=True)
pct = lambda a, b: f"{a / b:6.1%}" if b else "   n/a"


def load(f):
    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", f, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def hits(names, text):
    return [M.fold(n) in M.fold(text) for n in names]


t0 = time.time()
print("=" * 78 + "\nCairo place-name ASR: Whisper Small + phoneme-retrieval prompting (v4) + LoRA\n" + "=" * 78, flush=True)
base = CairoASR("/app/gazetteer.csv", threads=THREADS)                                   # Whisper Small; pass 1 = baseline
lora = CairoASR("/app/gazetteer.csv", threads=THREADS, adapter="/app/lora_adapter")      # same pipeline with the LoRA adapter
print(f"models loaded in {time.time() - t0:.0f} s (offline, CPU, {THREADS} threads, greedy decoding)\n", flush=True)

user = sorted(f for f in glob.glob(os.path.join(IN, "*")) if os.path.isfile(f))
if user:
    print(f"Transcribing {len(user)} file(s) from {IN}\n")
    rows = []
    for f in user:
        try:
            y = load(f)
        except Exception as e:
            print(f"!! cannot read {f}: {e}"); continue
        o0, o1 = base.transcribe(y), lora.transcribe(y)
        rows.append(dict(file=os.path.basename(f), whisper_small=o0["first_pass"], v4=o0["text"], v4_lora=o1["text"]))
        print(f"{os.path.basename(f)}\n  Whisper Small: {o0['first_pass']}\n  v4 + LoRA    : {o1['text']}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "results.csv"), index=False)
    sys.exit(0)

# ---------------------------------------------------------------- 1. live evaluation
d = pd.read_csv("/app/data/cairo_test.csv").head(N)
norm = base.tok.normalize
rows = []
print(f"[1] Live evaluation: first {len(d)} clips of the Cairo test set (fixed order, no sampling)")
for i, r in enumerate(d.itertuples(), 1):
    y = load(f"/app/data/audio/{r.id}.wav"); names = json.loads(r.names)
    o0 = base.transcribe(y); o1 = lora.transcribe(y)
    hyp = dict(whisper=o0["first_pass"], v4=o0["text"], v4_lora=o1["text"])
    row = dict(id=r.id, reference=r.transcript, names="; ".join(names), **hyp)
    rw = norm(r.transcript).split()
    for k, h in hyp.items():
        row[f"hits_{k}"] = sum(hits(names, h)); row[f"err_{k}"] = Levenshtein.distance(rw, norm(h).split())
    row["n_names"], row["ref_words"] = len(names), len(rw)
    row["_hits"] = {k: hits(names, h) for k, h in hyp.items()}; row["_names"] = names
    rows.append(row)
    print(f"  {i:3d}/{len(d)} {r.id}  names {sum(row['_hits']['whisper'])}/{len(names)} -> {sum(row['_hits']['v4'])} -> {sum(row['_hits']['v4_lora'])}", flush=True)
df = pd.DataFrame(rows)
n, w = int(df.n_names.sum()), int(df.ref_words.sum())
table = ["| System | Place-name recall | WER |", "|---|---|---|"]
for k, lab in [("whisper", "Whisper Small (baseline)"), ("v4", "v4 retrieval prompting"), ("v4_lora", "v4 + LoRA (final)")]:
    table.append(f"| {lab} | {pct(df[f'hits_{k}'].sum(), n)} ({int(df[f'hits_{k}'].sum())}/{n}) | {pct(df[f'err_{k}'].sum(), w)} |")
print("\n" + "\n".join(table))

# ---------------------------------------------------------------- 2. error analysis
fixed, broken, wrong, ins = [], [], [], []
for r in rows:
    for j, nm in enumerate(r["_names"]):
        a, b = r["_hits"]["whisper"][j], r["_hits"]["v4_lora"][j]
        if b and not a: fixed.append((nm, r["whisper"]))
        if a and not b: broken.append((nm, r["v4_lora"]))
        if not b: wrong.append((nm, r["v4_lora"]))
    if not r["_names"]:
        if r["v4_lora"] != r["whisper"]: ins.append((r["id"], r["whisper"], r["v4_lora"]))
print(f"\n[2] Error analysis (Whisper Small -> v4 + LoRA): {len(fixed)} names fixed, {len(broken)} broken, {len(wrong)} still wrong")
for nm, h in fixed[:8]: print(f"  fixed : {nm:28s} Whisper wrote: {h}")
for nm, h in broken: print(f"  broken: {nm:28s} system wrote : {h}")
for nm, h in wrong[:8]: print(f"  wrong : {nm:28s} system wrote : {h}")
print(f"  no-place clips whose text changed (case, numbers or an added name): {len(ins)} of {sum(1 for r in rows if not r['_names'])}")
for cid, a, b in ins: print(f"    {cid}: '{a}' -> '{b}'")

# ---------------------------------------------------------------- 3. training curve
tl = pd.read_csv("/app/logs/train_loss.csv")
print(f"\n[3] LoRA training curve (cross-entropy loss, {len(tl)} points, 680 steps x batch 4, CPU)")
lo, hi, H, W = tl.loss.min(), tl.loss.max(), 10, min(68, len(tl))
grid = [[" "] * W for _ in range(H)]
for x in range(W):
    v = tl.loss.iloc[int(x * (len(tl) - 1) / max(1, W - 1))]
    grid[H - 1 - int((v - lo) / (hi - lo + 1e-9) * (H - 1))][x] = "*"
for i, line in enumerate(grid):
    lab = hi - i * (hi - lo) / (H - 1)
    print(f"  {lab:5.2f} |" + "".join(line))
print("        +" + "-" * W + f"\n         step 0{' ' * (W - 12)}step {int(tl.step.max())}")
first, last = tl.loss.head(5).mean(), tl.loss.tail(5).mean()
print(f"  mean loss first 5 points {first:.3f} -> last 5 points {last:.3f}")

# ---------------------------------------------------------------- 4. reference full-set results
s = pd.read_csv("/app/data/results_cairotest_summary.csv").set_index("cond")
print("\n[4] Reference: full 150-clip Cairo test (saved runs in the repository, same code)")
for c, lab in [("B0", "Whisper Small"), ("RETTRIEv4", "v4"), ("LORAV4", "v4 + LoRA")]:
    print(f"  {lab:14s} recall {s.loc[c, 'recall']:.1%}  WER {s.loc[c, 'WER']:.1%}")
print("  Real speech (Common Voice 17, 343 clips, 284 speakers): recall 72.2% -> 84.5% (v4) -> 86.9% (v4 + LoRA); "
      "WER 12.1% -> 11.2% -> 10.0%")

df.drop(columns=["_hits", "_names"]).to_csv(os.path.join(OUT, "results.csv"), index=False)
tl.to_csv(os.path.join(OUT, "training_loss.csv"), index=False)
open(os.path.join(OUT, "summary.md"), "w").write("\n".join(table) + "\n")
print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Files in {OUT}: results.csv, summary.md, training_loss.csv")
