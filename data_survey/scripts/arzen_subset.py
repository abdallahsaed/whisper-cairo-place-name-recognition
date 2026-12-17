import sys, csv, json
sys.path.insert(0,'/tmp/dataresearch/scripts_B')
import places
root='/tmp/dataresearch/B/marioraafat10__arzen-clean'
out=[]
for split in ['train','dev','test']:
    for r in csv.DictReader(open(f'{root}/{split}/metadata.csv',encoding='utf-8')):
        h=places.find(r['text_raw'])
        if not h: continue
        spec=[x for x in h if places.is_specific(x)]
        out.append(dict(split=split,file=f"{split}/{r['file_name']}",utt_id=r['utt_id'],speaker=r['speaker'],role=r['role'],duration=r['duration'],
                        places='|'.join(map(str,h)),specific=bool(spec),text=r['text_raw']))
w=csv.DictWriter(open(sys.argv[1],'w',encoding='utf-8',newline=''),fieldnames=list(out[0]))
w.writeheader(); w.writerows(out)
from collections import Counter
print(Counter((o['split'],o['specific']) for o in out))
print(Counter(o['role'] for o in out if o['specific']))
