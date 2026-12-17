import pandas as pd, sys
data, cond = sys.argv[1], sys.argv[2]
R="/home/user/cairo"
v=pd.read_csv(f"{R}/exp/verify_{data}_{cond}.csv")
n=pd.read_csv(f"{R}/results_{data}_per_name.csv"); c=pd.read_csv(f"{R}/results_{data}_per_clip.csv")
hb=n[n.cond=="B0"].groupby("id").hit.sum(); hc=n[n.cond==cond].groupby("id").hit.sum()
ib=c[c.cond=="B0"].set_index("id").ins; ic=c[c.cond==cond].set_index("id").ins
v["fix"]=v.id.map(lambda i: hc.get(i,0)-hb.get(i,0)); v["ins"]=v.id.map(lambda i: ic.get(i,0)-ib.get(i,0))
for col in ["d","dn"]:
  for t in sorted(set([-20,-10,-5,-3,-2,-1,0,1,2])):
    t2 = t/10 if col=="dn" else t
    keep=v[v[col]>t2]; rej=v[v[col]<=t2]
    print(col,t2,"lost fixes",int(rej.fix.clip(lower=0).sum()),"removed wrong ins",int(rej.ins.clip(lower=0).sum()),"of",int(v.ins.clip(lower=0).sum()),"| kept fixes",int(keep.fix.clip(lower=0).sum()))
