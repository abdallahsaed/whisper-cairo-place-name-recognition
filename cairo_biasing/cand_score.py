import json, sys, pandas as pd
sys.path.insert(0,"src"); from methods import fold
data,cond=sys.argv[1],sys.argv[2]; sub={"cairo":"dev","cairotest":"test"}[data]
d=pd.read_csv(f"{sub}/devset.csv").set_index("id")
rows=[]
for j in map(json.loads, open(f"runs/{data}/{cond}.jsonl")):
    ref=[fold(x) for x in json.loads(d.loc[j["id"],"names"])]; h=fold(j["hyp"])
    cs=sorted(j.get("cands") or [], key=lambda c:-c[1])
    for rank,(n,s,w) in enumerate(cs):
        if fold(n) in h:
            gap = s - (cs[rank+1][1] if rank+1<len(cs) else 0.0) if rank==0 else 0.0
            rows.append(dict(id=j["id"],name=n,score=s,rank=rank,gap=gap,correct=fold(n) in ref))
r=pd.DataFrame(rows); print(r.groupby("correct")[["score","gap","rank"]].describe().T.to_string())
for t in [0.7,0.75,0.8,0.85,0.9]:
    print(t,"correct below",int(((r.score<t)&r.correct).sum()),"/",int(r.correct.sum()),"wrong below",int(((r.score<t)&~r.correct).sum()),"/",int((~r.correct).sum()))
print("---")
for g in [0,0.01,0.03,0.05,0.1]:
    conf=(r["rank"]==0)&(r.gap>g)
    print("gap>",g,"CONFIDENT: correct",int((conf&r.correct).sum()),"wrong",int((conf&~r.correct).sum()),"| FLAG(ask user): correct",int((~conf&r.correct).sum()),"wrong",int((~conf&~r.correct).sum()))
