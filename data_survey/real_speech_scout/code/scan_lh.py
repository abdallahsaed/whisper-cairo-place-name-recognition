import sys,json,csv,requests,collections,gzip,time
sys.path.insert(0,'/home/user/scout/code'); import places
st=collections.Counter(); w=csv.writer(open('/home/user/scout/libriheavy_matches.csv','w',newline=''))
w.writerow(["subset","cut_id","start","duration","speaker","names","surface","text"])
for sp in sys.argv[1:]:
    r=requests.get(f"https://huggingface.co/datasets/pkufool/libriheavy/resolve/main/libriheavy_cuts_{sp}.jsonl.gz",stream=True,timeout=300)
    r.raw.decode_content=False
    for line in gzip.GzipFile(fileobj=r.raw):
        i=line.find(b'"texts": ["'); j=line.find(b'", "',i)
        t=line[i+11:j].decode('utf-8','replace'); st[sp+'_cuts']+=1
        m=places.find_fast(t)
        if m:
            d=json.loads(line); s=d['supervisions'][0]; t=s['custom']['texts'][0]
            m=places.find(t)
            if not m: continue
            st[sp+'_match']+=1
            w.writerow([sp,d['id'],d['start'],d['duration'],s.get('speaker'),"|".join(sorted(set(a for a,_ in m))),"|".join(b for _,b in m),t])
    print(sp,dict(st),flush=True)
json.dump(st,open('/home/user/scout/libriheavy_stats.json','w'))
