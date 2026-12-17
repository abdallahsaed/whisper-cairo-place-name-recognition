"""Synthetic Cairo tourist-query dev set: template sentences x Overture/OSM Cairo names x Piper voices.
Writes ../dev/{audio/*.wav, devset.csv}. Seeded; the gazetteer is the only name source."""
import json, random, wave, os, io
import numpy as np, pandas as pd, soundfile as sf, librosa
from piper import PiperVoice
from piper.config import SynthesisConfig
import sys
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 20261217
OUTD = sys.argv[2] if len(sys.argv) > 2 else "dev"
EXCL = set()
if len(sys.argv) > 3:
    for v in pd.read_csv(sys.argv[3]).names: EXCL |= set(json.loads(v))
rng = random.Random(SEED)
ROOT = "/home/user/cairo"; VOX = "/home/user/models/piper"
g = pd.read_csv(f"{ROOT}/cairo_gazetteer.csv")
g["k"] = g.kind.str.split(":").str[0]
g = g[~g.name.isin(EXCL)]
ONE = ["How do I get to {a} from here?", "Is {a} far from my hotel?", "Can you take me to {a}, please?",
       "What time does {a} open tomorrow?", "We want to visit {a} this afternoon.", "Is there a metro station near {a}?",
       "How much is a taxi to {a}?", "I'm lost, where is {a}?", "My hotel is next to {a}.",
       "Is {a} worth visiting with kids?", "Drop me off at {a}, thanks.", "Let's meet in front of {a} at six."]
TWO = ["How long does it take from {a} to {b}?", "Should we see {a} or {b} first?",
       "Is there a bus from {a} to {b}?", "We walked from {a} to {b} yesterday.",
       "Take me to {a}, then wait for me and go to {b}."]
NEG = ["How much does a bottle of water cost?", "Can I pay with a credit card?", "Where can I buy a SIM card?",
       "Is the museum ticket cheaper for students?", "What is the best time of day to avoid traffic?",
       "Could you recommend a good place for breakfast?", "Do I need to cover my shoulders inside?",
       "Please turn on the meter.", "Is it safe to drink the tap water?", "How do I say thank you in Arabic?",
       "Can we stop for five minutes to take photos?", "Is there an English speaking guide available?",
       "What is the weather like this week?", "Where is the nearest pharmacy?", "I'd like to book a table for four.",
       "My phone battery is almost dead.", "How many minutes until we arrive?", "Can you write the price down for me?",
       "Is tipping expected here?", "We lost our tickets, what should we do?"]
def pick():
    k = rng.choices(["poi", "area", "street"], weights=[5, 3, 2])[0]
    return g[g.k == k].sample(1, random_state=rng.randrange(10**9)).iloc[0]["name"]
VOICES = [("en_US-lessac-medium", None), ("en_US-amy-medium", None), ("en_US-ryan-medium", None),
          ("en_GB-alan-medium", None), ("en_GB-southern_english_female-low", None),
          ("en_US-l2arctic-medium", "ABA"), ("en_US-l2arctic-medium", "SKA"),
          ("en_US-l2arctic-medium", "YBAA"), ("en_US-l2arctic-medium", "ZHAA")]
items = []
for i in range(80):
    a = pick(); items.append((rng.choice(ONE).format(a=a), [a]))
for i in range(40):
    a, b = pick(), pick()
    while b == a: b = pick()
    items.append((rng.choice(TWO).format(a=a, b=b), [a, b]))
for s in NEG + NEG[:10]:
    items.append((s, []))
rng.shuffle(items)
os.makedirs(f"{ROOT}/{OUTD}/audio", exist_ok=True)
cache = {}
rows = []
for i, (text, names) in enumerate(items):
    vname, spk = VOICES[i % len(VOICES)]
    if vname not in cache: cache[vname] = PiperVoice.load(f"{VOX}/{vname}.onnx")
    v = cache[vname]
    cfg = SynthesisConfig(speaker_id=v.config.speaker_id_map[spk] if spk else None,
                          length_scale=rng.uniform(0.9, 1.15))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w: v.synthesize_wav(text, w, syn_config=cfg)
    buf.seek(0); y, sr = sf.read(buf, dtype="float32")
    y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    cid = f"cairo{i:03d}"
    sf.write(f"{ROOT}/{OUTD}/audio/{cid}.wav", y, 16000)
    rows.append(dict(id=cid, transcript=text, names=json.dumps(names), voice=vname + (f":{spk}" if spk else ""),
                     duration_s=round(len(y) / 16000, 2)))
pd.DataFrame(rows).to_csv(f"{ROOT}/{OUTD}/devset.csv", index=False)
print(len(rows), sum(r["duration_s"] for r in rows) / 60, "min")
