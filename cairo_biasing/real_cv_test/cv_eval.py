import sys, re, json, os, pandas as pd
sys.path.insert(0,"/home/user/cairo/src"); sys.path.insert(0,"/home/user/scout/code")
from cairo_asr import CairoASR; from places import PLACES
k=int(sys.argv[1]); out=f"cv_k{k}.jsonl"
done=set(json.loads(l)["path"] for l in open(out)) if os.path.exists(out) else set()
asr=CairoASR("egypt_tourism_gazetteer.csv", k=k, threads=4)
sel=pd.read_csv("selection.csv")
with open(out,"a") as f:
    for _,r in sel.iterrows():
        w=f"audio/{os.path.splitext(r.path)[0]}.wav"
        if r.path in done or not os.path.exists(w): continue
        o=asr.transcribe(w)
        f.write(json.dumps(dict(path=r.path,speaker=r.speaker,accents=r.accents if isinstance(r.accents,str) else "",names=r.names,sentence=r.sentence,
            pass1=o["first_pass"],final=o["text"],cands=[c[0] for c in o["candidates"]],fallback=o["fallback"],sec=o["seconds"]))+"\n"); f.flush()
