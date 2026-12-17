import sys,json,csv,requests,collections,time
sys.path.insert(0,'/home/user/scout/code'); import places
st=collections.Counter(); w=csv.writer(open('/home/user/scout/peoples_speech_matches.csv','w',newline=''))
w.writerow(["split","audio_document_id","identifier","audio_file","duration_ms","names","surface","text"])
for sp in sys.argv[1:]:
    r=requests.get(f"https://huggingface.co/datasets/MLCommons/peoples_speech_v1.0/resolve/main/train/{sp}.json",stream=True,timeout=300)
    for line in r.iter_lines():
        if not line: continue
        d=json.loads(line); td=d['training_data']; st[sp+'_docs']+=1
        for name,dur,lab in zip(td['name'],td['duration_ms'],td['label']):
            st[sp+'_utts']+=1
            m=places.find_fast(lab)
            if m:
                st[sp+'_match']+=1; w.writerow([sp,d.get('audio_document_id'),d.get('identifier'),name,dur,"|".join(sorted(set(a for a,_ in m))),"|".join(b for _,b in m),lab])
    print(sp,dict(st),flush=True)
json.dump(st,open('/home/user/scout/peoples_speech_stats.json','w'))
