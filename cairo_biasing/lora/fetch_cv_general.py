"""Real CC0 speech for LoRA regularisation: Common Voice 17 EN clips with a non-US accent tag, no Egyptian place,
speakers disjoint from the Common Voice place-name test."""
import pyarrow.parquet as pq, pandas as pd, io, os, sys, re, soundfile as sf, librosa, numpy as np, random
from huggingface_hub import HfFileSystem
sys.path.insert(0, "/home/user/scout/code"); from places import PLACES
pat = re.compile("|".join(v for vs in PLACES.values() for v in vs), re.I)
test_spk = set(pd.read_csv("/home/user/cvtest/selection.csv").speaker)
W, NW, TARGET = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
fs = HfFileSystem(); out = "/home/user/lora/cvgen"; os.makedirs(f"{out}/audio", exist_ok=True)
rng = random.Random(W); rows = []; per_spk = {}
for k in range(W, 138, NW):
    f = pq.ParquetFile(fs.open(f"datasets/fixie-ai/common_voice_17_0/en/validated-{k:05d}-of-00138.parquet", block_size=1 << 20))
    for g in rng.sample(range(f.num_row_groups), 2):
        meta = f.read_row_group(g, columns=["client_id", "sentence", "accent"]).to_pandas()
        ok = [i for i, r in meta.iterrows() if r.accent and "United States" not in r.accent and r.client_id[:12] not in test_spk
              and not pat.search(r.sentence) and per_spk.get(r.client_id, 0) < 3]
        if not ok: continue
        t = f.read_row_group(g, columns=["client_id", "path", "audio", "sentence", "accent"]).to_pylist()
        for i in ok[:12]:
            r = t[i]; y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]))
            if y.ndim > 1: y = y.mean(1)
            y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000)
            if len(y) > 16000 * 12: continue
            name = os.path.splitext(os.path.basename(r["path"]))[0]; sf.write(f"{out}/audio/{name}.wav", y, 16000)
            per_spk[r["client_id"]] = per_spk.get(r["client_id"], 0) + 1
            rows.append(dict(id=name, path=f"{out}/audio/{name}.wav", text=r["sentence"], accent=r["accent"], speaker=r["client_id"][:12]))
    pd.DataFrame(rows).to_csv(f"{out}/part_{W}.csv", index=False); print(k, len(rows), flush=True)
    if len(rows) >= TARGET: break
