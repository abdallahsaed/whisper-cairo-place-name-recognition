"""Real Egyptian speech check: ArzEn clips that name specific Egyptian places (dev+test, prepared by the
data thread). Whisper Small task=translate. Scores pass 1 (= Whisper alone) and the v4 output in one run,
with the data thread's matcher (probe.py: VAR aliases, '*' and generic names excluded)."""
import ast, csv, json, sys, soundfile as sf
from cairo_asr import CairoASR

BASE = "/mnt/project-files/data_survey/"
VAR = {'Tagamoa': ['tagamoa', 'tagamo', 'tagammo', 'settlement'], 'Nasr City': ['nasr'],
       'Heliopolis': ['heliopolis', 'masr el gedida', 'misr el gedida'], 'Khan el Khalili': ['khalili'],
       'Downtown': ['downtown', 'wust el balad'], 'Valley of Kings': ['valley of the kings'], 'Sharm el Sheikh': ['sharm'],
       'Alexandria': ['alexandria', 'alex'], 'Gouna': ['gouna'], 'Sokhna': ['sokhna'], 'Matrouh': ['matrouh', 'matruh'],
       'Hurghada': ['hurghada', 'ghardaqa']}
SKIP = ('Egypt', 'Egyptian', 'Nile', 'Red Sea', 'Pyramids', 'Sphinx', 'Corniche', 'Sharm')


def ok(c, out):
    c = c.rstrip('*'); o = out.lower()
    return any(v in o for v in VAR.get(c, [c.lower()]))


rows = [r for r in csv.DictReader(open(BASE + "arzen_place_mentions.csv", encoding="utf-8"))
        if r["specific"] == "True" and r["split"] in ("dev", "test")]
asr = CairoASR(sys.argv[1], task="translate", language="ar")
res = []
for r in rows:
    a, sr = sf.read(f"{BASE}arzen_places_audio/{r['file']}", dtype="float32")
    if a.ndim > 1: a = a.mean(1)
    if sr != 16000:
        import librosa; a = librosa.resample(a, orig_sr=sr, target_sr=16000)
    o = asr.transcribe(a)
    canons = [c for (lang, c) in ast.literal_eval('[' + r['places'].replace('|', ',') + ']')
              if not c.endswith('*') and c not in SKIP]
    res.append(dict(utt=r["utt_id"], split=r["split"], ref=r["text"], places=canons, b0=o["first_pass"], v4=o["text"],
                    cands=[c[0] for c in o["candidates"]], fallback=o["fallback"],
                    hit_b0=[ok(c, o["first_pass"]) for c in canons], hit_v4=[ok(c, o["text"]) for c in canons]))
    print(r["utt_id"], [c[0] for c in o["candidates"]], "|", o["first_pass"][:70], "||", o["text"][:70], flush=True)
json.dump(res, open("/home/user/cairo/arzen_v4.json", "w"), ensure_ascii=False, indent=1)
for sp in ("dev", "test", "all"):
    rr = [x for x in res if sp == "all" or x["split"] == sp]
    n = sum(len(x["places"]) for x in rr)
    b = sum(sum(x["hit_b0"]) for x in rr); v = sum(sum(x["hit_v4"]) for x in rr)
    fx = sum(1 for x in rr for h0, h1 in zip(x["hit_b0"], x["hit_v4"]) if h1 and not h0)
    br = sum(1 for x in rr for h0, h1 in zip(x["hit_b0"], x["hit_v4"]) if h0 and not h1)
    print(f"{sp}: names {n}  Whisper alone {b}/{n}={b/n:.1%}  v4 {v}/{n}={v/n:.1%}  fixed {fx} broken {br}  "
          f"clips changed {sum(x['b0'] != x['v4'] for x in rr)}/{len(rr)}")
