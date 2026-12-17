import sys, re, pandas as pd
sys.path.insert(0,"/home/user/scout/code"); from places import PLACES
g=pd.read_csv("/home/user/cairo/egypt_gazetteer.csv")
extra=[]
for k in PLACES:
    k=re.sub(r"\s*\(.*\)","",k)
    extra += k.split("/")
names=list(dict.fromkeys(list(g.name)+extra))
pd.DataFrame({"name":names}).to_csv("egypt_tourism_gazetteer.csv",index=False); print(len(g),"->",len(names))
