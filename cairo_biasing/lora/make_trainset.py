"""LoRA training set (commercial-safe): Piper voices trained on CC BY 4.0 / CC0 data only (LibriTTS-R 904 spk, VCTK 109 spk, joe),
none of them used in dev/test. Names: Cairo gazetteer minus dev+test names, plus Egypt names not said in the Common Voice test.
Templates are new (not the dev/test templates)."""
import json, random, wave, io, os, re, sys
import numpy as np, pandas as pd, soundfile as sf, librosa
sys.path.insert(0, "/home/user/cairo/src")
import methods as M
from piper import PiperVoice
from piper.config import SynthesisConfig
rng = random.Random(20261218 + 7)
OUT = "/home/user/lora/train"; os.makedirs(f"{OUT}/audio", exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
excl = set()
for f in ["/home/user/cairo/dev/devset.csv", "/home/user/cairo/test/devset.csv"]:
    for v in pd.read_csv(f).names: excl |= set(json.loads(v))
cv = pd.read_csv("/home/user/cvtest/selection.csv")
cvtext = " ".join(cv.sentence.map(M.fold))
gaz = pd.read_csv("/home/user/cvtest/egypt_tourism_gazetteer.csv").name.tolist()
pool = [n for n in gaz if n not in excl and M.fold(n) not in cvtext and len(M.fold(n)) > 2]
print("pool", len(pool), "of", len(gaz))
G = M.Gazetteer(gaz)
T1 = ["Could you show me the way to {a}?", "I need a ride to {a} as soon as possible.", "Which entrance of {a} is closest?",
      "Are there any good restaurants around {a}?", "We are staying near {a} for three nights.", "Is {a} open on Fridays?",
      "How far is {a} by foot?", "I'd like to go to {a} please.", "Can I walk to {a} from the hotel?",
      "Does the bus stop at {a}?", "What's the fastest way to {a}?", "We got stuck in traffic near {a}.",
      "Our tour starts at {a} tomorrow morning.", "Is parking available at {a}?", "Wake me up when we reach {a}."]
T2 = ["Which is closer, {a} or {b}?", "First {a}, and after that {b}.", "Can we stop at {a} on the way to {b}?",
      "Is {a} near {b}?", "The driver went from {a} straight to {b}."]
NEG = ["Can you lower the air conditioning a bit?", "Do you accept euros or only pounds?", "We would like two tickets please.",
       "Where is the closest ATM?", "How long is the boat ride?", "Is breakfast included in the price?",
       "Could you speak a little slower?", "I think we're going the wrong way.", "What's the password for the wifi?",
       "Please wait here for ten minutes."]
VOX = "/home/user/models/piper"
VOICES = [("en_US-libritts_r-medium", 0.6), ("en_GB-vctk-medium", 0.3), ("en_US-joe-medium", 0.1)]
cache = {n: PiperVoice.load(f"{VOX}/{n}.onnx") for n, _ in VOICES}
rows = []
for i in range(N):
    r = rng.random()
    if r < 0.1: text, names = rng.choice(NEG), []
    elif r < 0.75:
        a = rng.choice(pool); text, names = rng.choice(T1).format(a=a), [a]
    else:
        a, b = rng.sample(pool, 2); text, names = rng.choice(T2).format(a=a, b=b), [a, b]
    vname = rng.choices([v for v, _ in VOICES], weights=[w for _, w in VOICES])[0]; v = cache[vname]
    spk = rng.choice(list(v.config.speaker_id_map.values())) if v.config.speaker_id_map else None
    cfg = SynthesisConfig(speaker_id=spk, length_scale=rng.uniform(0.85, 1.2))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w: v.synthesize_wav(text, w, syn_config=cfg)
    buf.seek(0); y, sr = sf.read(buf, dtype="float32"); y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    cid = f"tr{i:05d}"; sf.write(f"{OUT}/audio/{cid}.wav", y, 16000)
    distr = []
    for n in names:   # phonetic neighbours = hard distractors for prompt-aware training
        distr += [c for c, s, w in M.retrieve(n, G, k=6, thr=0.5) if c not in names][:3]
    rows.append(dict(id=cid, path=f"{OUT}/audio/{cid}.wav", text=text, names=json.dumps(names),
                     distractors=json.dumps(list(dict.fromkeys(distr))), voice=f"{vname}:{spk}", dur=round(len(y)/16000, 2)))
    if i % 200 == 0: print(i, flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/train_synth.csv", index=False); print("done", len(rows))
