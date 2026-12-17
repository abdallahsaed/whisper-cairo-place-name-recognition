import soundfile as sf
import csv, sys, re, json, ast, time
from faster_whisper import WhisperModel
rows=[r for r in csv.DictReader(open(sys.argv[1],encoding='utf-8')) if r['specific']=='True']
m=WhisperModel('small', device='cpu', compute_type='int8', cpu_threads=4)
places=[l.strip() for l in open('/tmp/dataresearch/egypt_places.txt') if l.strip()]
VAR={'Tagamoa':['tagamoa','tagamo','tagammo','settlement'],'Nasr City':['nasr'],'Heliopolis':['heliopolis','masr el gedida','misr el gedida'],
     'Khan el Khalili':['khalili'],'Downtown':['downtown','wust el balad'],'Valley of Kings':['valley of the kings'],'Sharm el Sheikh':['sharm'],
     'Alexandria':['alexandria','alex'],'Gouna':['gouna'],'Sokhna':['sokhna'],'Matrouh':['matrouh','matruh'],'Hurghada':['hurghada','ghardaqa']}
def ok(canon,out):
    c=canon.rstrip('*'); o=out.lower()
    vs=VAR.get(c,[c.lower()])
    return any(v in o for v in vs)
prompt="Cairo, Giza, Alexandria, Luxor, Aswan, Hurghada, Sharm el Sheikh, Dahab, Siwa, Maadi, Zamalek, Heliopolis, Nasr City, Tagamoa, Ain Shams, Dokki, Mohandessin, Sokhna, El Gouna, Port Said, White Desert."
res=[]
for mode in sys.argv[4].split(','):
    hit=n=0; t=time.time()
    for r in rows:
        kw=dict(beam_size=1, condition_on_previous_text=False, vad_filter=False)
        if mode.startswith('translate'): kw.update(task='translate', language='ar')
        else: kw.update(task='transcribe', language='en')
        if mode.endswith('prompt'): kw['initial_prompt']=prompt
        a,_=sf.read(f"{sys.argv[2]}/{r['file']}",dtype="float32"); segs,_=m.transcribe(a, **kw)
        out=' '.join(s.text for s in segs)
        canons=[c for (lang,c) in ast.literal_eval('['+r['places'].replace('|',',')+']') if not c.endswith('*') and c not in ('Egypt','Egyptian','Nile','Red Sea','Pyramids','Sphinx','Corniche','Sharm')]
        for c in canons:
            n+=1; g=ok(c,out); hit+=g
            res.append(dict(mode=mode,utt=r['utt_id'],split=r['split'],place=c,hit=g,out=out,ref=r['text']))
    json.dump(res,open(sys.argv[3],'w'),ensure_ascii=False)
    print(mode, f'{hit}/{n} = {hit/n:.1%}', f'{time.time()-t:.0f}s', flush=True)
json.dump(res,open(sys.argv[3],'w'),ensure_ascii=False,indent=0)
