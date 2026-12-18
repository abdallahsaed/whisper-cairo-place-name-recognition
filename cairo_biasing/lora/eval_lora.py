"""Evaluate a LoRA adapter: pass 1 alone (LoRA) and full v4 pipeline (LoRA) on cairotest / pilot / cv."""
import sys, os, json, time, tempfile
sys.path.insert(0, "/home/user/cairo/src")
import pandas as pd, numpy as np
import run as RUN
from cairo_asr import CairoASR
data, adapter, tag = sys.argv[1], sys.argv[2], sys.argv[3]
if data == "cv":
    sel = pd.read_csv("/home/user/cvtest/selection.csv")
    asr = CairoASR("/home/user/cvtest/egypt_tourism_gazetteer.csv", adapter=adapter)
    out = f"/home/user/cvtest/cv_{tag}.jsonl"
    with open(out, "w") as f:
        for r in sel.itertuples():
            w = f"/home/user/cvtest/audio/{os.path.splitext(r.path)[0]}.wav"
            o = asr.transcribe(w)
            f.write(json.dumps(dict(path=r.path, speaker=r.speaker, accents=r.accents if isinstance(r.accents, str) else "", names=r.names,
                                    sentence=r.sentence, pass1=o["first_pass"], final=o["text"], cands=[c[0] for c in o["candidates"]],
                                    fallback=o["fallback"], sec=o["seconds"])) + "\n")
    sys.exit()
ids, aud, gold, gaz = RUN.load_data(data)
tmp = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False); pd.DataFrame({"name": gaz}).to_csv(tmp.name, index=False)
asr = CairoASR(tmp.name, adapter=adapter)
f1 = open(f"/home/user/cairo/runs/{data}/{tag}B0.jsonl", "w"); f2 = open(f"/home/user/cairo/runs/{data}/{tag}V4.jsonl", "w")
for cid in ids:
    y = aud[cid]; o = asr.transcribe(y)
    base = dict(id=cid, prompt="", wconf=None, decode_s=o["seconds"], audio_s=round(len(y) / 16000, 2))
    f1.write(json.dumps({**base, "cond": tag + "B0", "hyp": o["first_pass"], "cands": [], "fallback": False}) + "\n")
    f2.write(json.dumps({**base, "cond": tag + "V4", "hyp": o["text"], "cands": o["candidates"], "fallback": o["fallback"]}) + "\n")
f1.close(); f2.close()
