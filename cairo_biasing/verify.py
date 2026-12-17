"""Teacher-forced audio verification: score pass-1 and pass-2 texts with NO prompt; Δ = LL(final) - LL(pass1)."""
import json, sys, torch, librosa, pandas as pd
sys.path.insert(0, "/home/user/cairo/src")
from transformers import WhisperForConditionalGeneration, WhisperProcessor
torch.set_num_threads(2)
MODEL, REV = "openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d"
proc = WhisperProcessor.from_pretrained(MODEL, revision=REV)
model = WhisperForConditionalGeneration.from_pretrained(MODEL, revision=REV).eval()
tok = proc.tokenizer
pre = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
data, cond = sys.argv[1], sys.argv[2]
sub = {"cairo": "dev", "cairotest": "test"}[data]
R = "/home/user/cairo"
p1 = {j["id"]: j["hyp"] for j in map(json.loads, open(f"{R}/runs/{data}/B0S.jsonl"))}
p2 = {j["id"]: j["hyp"] for j in map(json.loads, open(f"{R}/runs/{data}/{cond}.jsonl"))}
def ll(enc, text):
    ids = tok(" " + text.strip(), add_special_tokens=False).input_ids + [tok.eos_token_id]
    inp = torch.tensor([pre + ids[:-1]])
    out = model(encoder_outputs=(enc,), decoder_input_ids=inp).logits[0].log_softmax(-1)
    tgt = torch.tensor(ids); lp = out[len(pre) - 1:].gather(1, tgt[:, None])[:, 0]
    return float(lp.sum()), len(ids)
rows = []
with torch.inference_mode():
    for cid in sorted(p2):
        if p1[cid].strip() == p2[cid].strip():
            continue
        y = librosa.load(f"{R}/{sub}/audio/{cid}.wav", sr=16000)[0]
        enc = model.model.encoder(proc(y, sampling_rate=16000, return_tensors="pt").input_features).last_hidden_state
        a, na = ll(enc, p1[cid]); b, nb = ll(enc, p2[cid])
        rows.append(dict(id=cid, ll1=a, ll2=b, n1=na, n2=nb, d=b - a, dn=b / nb - a / na))
pd.DataFrame(rows).to_csv(f"{R}/exp/verify_{data}_{cond}.csv", index=False)
print(len(rows), "changed clips scored")
