import sys, re, json, pandas as pd, jiwer
sys.path.insert(0,"/home/user/scout/code"); from places import PLACES
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
norm=EnglishTextNormalizer({})
R={k:[re.compile(r"\b(?:%s)\b"%v,re.I) for v in vs] for k,vs in PLACES.items()}
hit=lambda name,t: any(p.search(t) for p in R[name])
rows=[json.loads(l) for l in open(sys.argv[1])]
EASY={"Cairo","Alexandria","Giza","Great Pyramid","Mount Sinai","Sinai","Port Said","Luxor","Aswan","Valley of the Kings"}
res=[]
for r in rows:
    for n in r["names"].split("|"):
        res.append(dict(path=r["path"],name=n,easy=n in EASY,b0=hit(n,r["pass1"]),v4=hit(n,r["final"]),acc=r["accents"]))
d=pd.DataFrame(res)
print("clips",len(rows),"names",len(d))
for lab,x in [("all",d),("famous",d[d.easy]),("harder",d[~d.easy])]:
    print(f"{lab:8s} n={len(x):3d}  B0 {x.b0.mean():.1%}  v4 {x.v4.mean():.1%}  fixed {int((~x.b0&x.v4).sum())} broken {int((x.b0&~x.v4).sum())}")
# wrong Egyptian places inserted
ins=0; insl=[]
for r in rows:
    refs=set(r["names"].split("|"))
    for k in R:
        if k not in refs and hit(k,r["final"]) and not hit(k,r["pass1"]) and not hit(k,r["sentence"]): ins+=1; insl.append((k,r["final"]))
print("new wrong places inserted",ins, insl[:10])
w=lambda col: jiwer.wer([norm(r["sentence"]) for r in rows],[norm(r[col]) for r in rows])
print(f"WER B0 {w('pass1'):.3f}  v4 {w('final'):.3f}; changed clips {sum(r['pass1']!=r['final'] for r in rows)}; mean sec {sum(r['sec'] for r in rows)/len(rows):.2f}")
print(d[~d.easy].groupby("name")[["b0","v4"]].agg(["sum","count"]).to_string())
