import csv, sys, soundfile as sf
from huggingface_hub import hf_hub_download
rows=[r for r in csv.DictReader(open(sys.argv[1],encoding='utf-8')) if r['specific']=='True']
tot=0; bad=0
for r in rows:
    p=hf_hub_download('marioraafat10/arzen-clean', r['file'], repo_type='dataset', local_dir=sys.argv[2])
    try:
        i=sf.info(p); tot+=i.duration
        assert i.samplerate==16000
    except Exception as e: bad+=1; print('bad',p,e)
print(len(rows),'clips', round(tot/60,1),'min', 'bad',bad)
