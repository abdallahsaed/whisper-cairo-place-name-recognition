# usage: scan_pq.py NAME TEXTCOL "EXTRA,COLS" PATTERN_REGEX SAMPLE_N
import sys, re, csv, json, random, collections, time
sys.path.insert(0,'/home/user/scout/code'); import places
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, HfApi
from concurrent.futures import ThreadPoolExecutor
name,repo,tcol,extra,pat,n=sys.argv[1],sys.argv[2],sys.argv[3],[c for c in sys.argv[4].split(',') if c],sys.argv[5],int(sys.argv[6])
fs=HfFileSystem(); api=HfApi()
files=sorted(s.rfilename for s in api.dataset_info(repo).siblings if re.search(pat,s.rfilename) and s.rfilename.endswith('.parquet'))
tot=len(files); random.seed(1)
if n and n<len(files): files=sorted(random.sample(files,n))
def read(f):
    for t in range(3):
        try:
            pf=pq.ParquetFile(fs.open(f"datasets/{repo}/{f}",block_size=1<<20))
            cols=[c for c in [tcol]+extra if c in pf.schema_arrow.names]
            return f,pf.read(columns=cols).to_pylist()
        except Exception as e: err=e; time.sleep(3)
    print("FAIL",f,str(err)[:100],flush=True); return f,None
st=collections.Counter(); out=open(f'/home/user/scout/{name}_matches.csv','w',newline=''); w=csv.writer(out)
w.writerow(["file","row","names","surface"]+extra+["text"])
t0=time.time()
with ThreadPoolExecutor(int(__import__("os").environ.get("THR","8"))) as ex:
    for f,rows in ex.map(read,files):
        if rows is None: st['failed']+=1; continue
        st["files"]+=1
        if st["files"]%20==0: print("progress",st["files"],len(files),round(time.time()-t0),flush=True); out.flush()
        for i,r in enumerate(rows):
            t=r.get(tcol) or ''; st['rows']+=1
            if places.EGYPT_CTX.search(t): st['rows_egypt_word']+=1
            m=places.find_fast(t)
            if m:
                names=sorted(set(a for a,_ in m)); st['match_rows']+=1
                if any(x not in places.AMBIG for x in names) or places.EGYPT_CTX.search(t): st['match_rows_strict']+=1
                w.writerow([f,i,"|".join(names),"|".join(b for _,b in m)]+[r.get(c) for c in extra]+[t.replace("\n"," ")[:2000]])
out.close()
res=dict(name=name,repo=repo,files_total=tot,files_scanned=st['files'],**st,secs=round(time.time()-t0))
print(json.dumps(res)); json.dump(res,open(f'/home/user/scout/{name}_stats.json','w'))
