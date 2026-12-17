import sys, json, csv, requests, collections, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/home/user/scout/code'); import places
K,N=int(sys.argv[1]),int(sys.argv[2])
files=json.load(open('/home/user/scout/yodas2_en_textfiles.json'))[K::N]
out=open('/home/user/scout/yodas2_en_matches_raw.%d.csv'%K+'','w',newline=''); w=csv.writer(out)
w.writerow(["subset","text_file","audio_id","utt_id","start_s","end_s","names","surface","egypt_ctx_video","text"])
stats=collections.Counter(); S=requests.Session()
ad=requests.adapters.HTTPAdapter(pool_maxsize=32); S.mount("https://",ad)
def get(f):
    for t in range(4):
        try:
            r=S.get("https://huggingface.co/datasets/espnet/yodas2/resolve/main/"+f,timeout=120)
            if r.status_code==200: return f,r.json()
        except Exception as e: pass
        time.sleep(2*(t+1))
    return f,None
t0=time.time()
def chunks(l,n):
    for k in range(0,len(l),n): yield l[k:k+n]
def gen():
    with ThreadPoolExecutor(12) as ex:
        for ch in chunks(files,96):
            yield from ex.map(get,ch)
if True:
    for i,(f,data) in enumerate(gen()):
        sub=f.split('/')[1]
        if data is None: stats['failed_files']+=1; continue
        stats['files_'+sub[:3]]+=1
        for vid in data:
            tx=vid['text']; stats['videos_'+sub[:3]]+=1; stats['utts_'+sub[:3]]+=len(tx)
            ctx=bool(places.EGYPT_CTX.search(" ".join(tx.values())))
            for uid,t in tx.items():
                m=places.find_fast(t)
                if m:
                    p=uid.rsplit('-',3)
                    try: st,en=int(p[-2])/100,int(p[-1])/100
                    except: st=en=''
                    w.writerow([sub,f,vid['audio_id'],uid,st,en,"|".join(sorted(set(a for a,_ in m))),"|".join(b for _,b in m),int(ctx),t.replace("\n"," ")])
        if i%500==0:
            out.flush(); print(i,round(time.time()-t0),dict(stats),flush=True)
out.close(); json.dump(stats,open('/home/user/scout/yodas2_scan_stats.%d.json'%K+'','w')); print("DONE",round(time.time()-t0),dict(stats))
