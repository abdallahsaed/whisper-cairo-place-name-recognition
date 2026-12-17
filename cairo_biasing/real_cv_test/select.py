import pandas as pd
d=pd.read_csv("/home/user/scout/commonvoice17_en_matches.csv")
e=d[(d.egypt==True)&(d.split=="validated")].copy()
e=e[e.names!="Nile"]
e["names"]=e.names.str.replace("Nile|","",regex=False).str.replace("|Nile","",regex=False)
e=e.sample(frac=1,random_state=20261217)
e=e.groupby("sentence").head(2)                      # max 2 speakers per sentence
e=pd.concat([e[e.names!="Faiyum"], e[e.names=="Faiyum"].head(10)])
e.to_csv("selection.csv",index=False); print(len(e), e.sentence.nunique(), e.speaker.nunique()); print(e.names.value_counts().head(15))
