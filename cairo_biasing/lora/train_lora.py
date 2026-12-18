"""Prompt-aware LoRA fine-tune of Whisper Small on CPU (resumable).
Data: Piper synthetic (CC BY 4.0 / CC0 voices, held-out voices, names, templates) + Common Voice EN real (CC0, non-US accents)."""
import json, random, os, sys, glob, time, math
import numpy as np, pandas as pd, soundfile as sf, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import LoraConfig, get_peft_model, PeftModel, set_peft_model_state_dict, get_peft_model_state_dict
torch.set_num_threads(4); torch.manual_seed(0)
MODEL, REV = "openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d"
OUT = "/home/user/lora/ckpt"; os.makedirs(OUT, exist_ok=True)
BS, LR, EPOCHS, R = 4, 5e-4, 1, 16
proc = WhisperProcessor.from_pretrained(MODEL, revision=REV); tok = proc.tokenizer
model = WhisperForConditionalGeneration.from_pretrained(MODEL, revision=REV)
cfg = LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "out_proj"])
model = get_peft_model(model, cfg); model.print_trainable_parameters()
syn = pd.read_csv("/home/user/lora/train/train_synth.csv")
gen = pd.concat([pd.read_csv(f) for f in glob.glob("/home/user/lora/cvgen/part_*.csv")])
gaz = pd.read_csv("/home/user/cvtest/egypt_tourism_gazetteer.csv").name.tolist()
items = [dict(path=r.path, text=r.text, names=json.loads(r.names), distr=json.loads(r.distractors), real=False) for r in syn.itertuples()]
items += [dict(path=r.path, text=r.text, names=[], distr=[], real=True) for r in gen.itertuples()]
rng = random.Random(0); order = []
for e in range(EPOCHS):
    o = list(range(len(items))); rng.shuffle(o); order += o
steps = math.ceil(len(order) / BS)
noise = sf.read("/home/user/data/demand/STRAFFIC/ch09.wav", dtype="float32")[0], sf.read("/home/user/data/demand/SPSQUARE/ch09.wav", dtype="float32")[0]
pre = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
prev = tok.convert_tokens_to_ids("<|startofprev|>")
def example(it, r):
    """returns audio, prompt tokens (with <|startofprev|>) and target ids (+eot)."""
    y = sf.read(it["path"], dtype="float32")[0]
    if not it["real"] and r.random() < 0.3:      # street noise 5-20 dB (DEMAND ch09; tests use ch01)
        n = noise[r.randrange(2)]; st = r.randrange(0, len(n) - len(y)); n = n[st:st + len(y)]
        snr = r.uniform(5, 20); y = y + n * np.sqrt(np.mean(y**2) / ((np.mean(n**2) + 1e-12) * 10**(snr / 10)))
    prompt = None; u = r.random()
    if it["names"]:
        if u < 0.40: p = it["names"] + it["distr"]; r.shuffle(p); prompt = p
        elif u < 0.55 and it["distr"]: prompt = it["distr"][:]   # prompt WITHOUT the true name: learn to ignore it
    elif u < 0.2: prompt = r.sample(gaz, 4)                       # irrelevant prompt on place-free speech
    ids = tok(" " + it["text"].strip(), add_special_tokens=False).input_ids + [tok.eos_token_id]
    ptoks = ([prev] + tok(" " + ", ".join(prompt) + ".", add_special_tokens=False).input_ids) if prompt else []
    return y.astype(np.float32), ptoks, ids
start = 0
if os.path.exists(f"{OUT}/state.json"):
    st = json.load(open(f"{OUT}/state.json")); start = st["step"]
    set_peft_model_state_dict(model, torch.load(f"{OUT}/adapter_{start}.pt"))
    print("resumed at", start)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
if start and os.path.exists(f"{OUT}/opt_{start}.pt"): opt.load_state_dict(torch.load(f"{OUT}/opt_{start}.pt"))
sched = lambda s: LR * min(1, (s + 1) / 30) * max(0.05, 1 - s / steps)
model.train(); t0 = time.time(); run = 0
for s in range(start, steps):
    r = random.Random(1000 + s)
    batch = [items[i] for i in order[s * BS:(s + 1) * BS]]
    feats, D, L = [], [], []
    for it in batch:
        yy, ptoks, ids = example(it, r)
        feats.append(yy)
        full = ptoks + pre + ids                    # decoder sees full[:-1], predicts full[1:]
        D.append(full[:-1]); L.append([-100] * (len(ptoks) + len(pre) - 1) + ids)
    m = max(map(len, D))
    dec = torch.tensor([d + [tok.eos_token_id] * (m - len(d)) for d in D])
    lab = torch.tensor([l + [-100] * (m - len(l)) for l in L])
    x = proc.feature_extractor(feats, sampling_rate=16000, return_tensors="pt").input_features
    for g in opt.param_groups: g["lr"] = sched(s)
    loss = model(input_features=x, decoder_input_ids=dec, labels=None).logits
    loss = torch.nn.functional.cross_entropy(loss.reshape(-1, loss.size(-1)), lab.reshape(-1), ignore_index=-100)
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad()
    run = loss.item() if s == start else 0.9 * run + 0.1 * loss.item()
    if s % 10 == 0: print(f"step {s}/{steps} loss {run:.3f} {(time.time()-t0)/(s-start+1):.1f}s/step", flush=True)
    if (s + 1) % 50 == 0 or s + 1 == steps:
        torch.save(get_peft_model_state_dict(model), f"{OUT}/adapter_{s+1}.pt"); torch.save(opt.state_dict(), f"{OUT}/opt_{s+1}.pt")
        for old in glob.glob(f"{OUT}/opt_*.pt"):
            if old != f"{OUT}/opt_{s+1}.pt": os.remove(old)
        json.dump({"step": s + 1, "steps": steps}, open(f"{OUT}/state.json", "w"))
print("done")
