"""Run Whisper Small (CPU, greedy) on the Cairo synthetic dev set or the 80 pilot clips.
usage: python run.py DATA COND [--snr 5] [--bc 3.0] [--bs 0.0] [--k 5] [--thr 0.75]
DATA: cairo | pilot      COND: B0 | ORACLE | RET | TRIE | RETTRIE
ORACLE uses the clip's gold names (upper bound only). RET/RETTRIE read the B0 run of the same DATA/SNR."""
import argparse, io, json, os, random, sys, time
import numpy as np, pandas as pd, soundfile as sf, librosa, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor, LogitsProcessorList
import methods as M

torch.set_num_threads(4)
ROOT = "/home/user/cairo"
MODEL, REV = "openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d"


def load_data(name):
    if name in ("cairo", "cairotest"):
        sub = "dev" if name == "cairo" else "test"
        d = pd.read_csv(f"{ROOT}/{sub}/devset.csv")
        aud = {r.id: sf.read(f"{ROOT}/{sub}/audio/{r.id}.wav", dtype="float32")[0] for r in d.itertuples()}
        gold = {r.id: json.loads(r.names) for r in d.itertuples()}
        gaz = pd.read_csv(f"{ROOT}/cairo_gazetteer.csv").name.tolist()
        return d.id.tolist(), aud, gold, gaz
    s = pd.read_csv("/mnt/project-files/pilot_geo_asr/results/pilot_sample.csv")
    cache = f"{ROOT}/pilot_audio16k.npz"
    if not os.path.exists(cache):
        import glob, pyarrow.parquet as pq
        out = {}
        for f in sorted(glob.glob("/home/user/data/modulate/data/*.parquet")):
            t = pq.read_table(f, columns=["id", "audio"]).to_pandas()
            for _, r in t[t.id.isin(set(s.id))].iterrows():
                y, sr = sf.read(io.BytesIO(r.audio["bytes"]), dtype="float32", always_2d=True)
                y = y.mean(axis=1)
                out[r.id] = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
        np.savez(cache, **out)
    z = np.load(cache)
    aud = {k: z[k] for k in z.files}
    gold = {r.id: [e for e, t in zip(json.loads(r.entities), json.loads(r.entity_types)) if t in ("GPE", "LOC")]
            for r in s.itertuples()}
    sys.path.insert(0, "/mnt/project-files/pilot_geo_asr/src")
    import gazetteer as G  # GeoNames world gazetteer used in the pilot (no benchmark data)
    return s.id.tolist(), aud, gold, list(G.load().keys())


def mix(y, cid, snr):
    rng = random.Random(f"{cid}-{snr}")
    env = rng.choice(["STRAFFIC", "SPSQUARE"])
    n, _ = sf.read(f"/home/user/data/demand/{env}/ch01.wav", dtype="float32")
    st = rng.randrange(0, len(n) - len(y))
    n = n[st:st + len(y)]
    n = n * np.sqrt(np.mean(y ** 2) / ((np.mean(n ** 2) + 1e-12) * 10 ** (snr / 10)))
    m = y + n
    pk = np.max(np.abs(m))
    return (m / pk * 0.99 if pk > 1 else m).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("cond")
    ap.add_argument("--snr", type=float); ap.add_argument("--bc", type=float, default=3.0)
    ap.add_argument("--bs", type=float, default=0.0); ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--thr", type=float, default=0.75); ap.add_argument("--tag", default="")
    ap.add_argument("--gaz", default="metaphone", choices=["metaphone", "fused"])
    ap.add_argument("--ret", default="v2", choices=["v2", "v3", "v4"])
    ap.add_argument("--conf", type=float, default=0.7)
    a = ap.parse_args()
    sfx = "" if a.snr is None else f"_snr{int(a.snr)}"
    tag = a.cond + a.tag + sfx
    os.makedirs(f"{ROOT}/runs/{a.data}", exist_ok=True)
    path = f"{ROOT}/runs/{a.data}/{tag}.jsonl"
    ids, aud, gold, gazn = load_data(a.data)
    if a.gaz == "fused":
        import ipa
        gaz = ipa.FusedGazetteer(gazn)
    else:
        gaz = M.Gazetteer(gazn)
    b0 = {}
    if a.cond in ("RET", "RETTRIE", "RETNB"):
        b0 = {j["id"]: j["hyp"] for j in map(json.loads, open(f"{ROOT}/runs/{a.data}/B0{sfx}.jsonl"))}
        wc = {}
        if a.ret == "v4":
            wc = {j["id"]: j["wconf"] for j in map(json.loads, open(f"{ROOT}/runs/{a.data}/B0S{sfx}.jsonl"))}
    proc = WhisperProcessor.from_pretrained(MODEL, revision=REV)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL, revision=REV).eval()
    tok = proc.tokenizer
    full_trie_names = gaz.names if a.cond == "TRIE" else None
    with open(path, "w") as fo:
        for cid in ids:
            y = aud[cid] if a.snr is None else mix(aud[cid], cid, a.snr)
            names, cands = [], []
            if a.cond == "ORACLE":
                names = gold[cid]
            elif a.cond in ("RET", "RETTRIE"):
                if a.ret == "v2":
                    cands = M.retrieve(b0[cid], gaz, k=a.k, thr=a.thr)
                elif a.ret == "v3":
                    cands = M.retrieve_v3(b0[cid], gaz, k=a.k, thr=a.thr)
                else:
                    cands = M.retrieve_v4(b0[cid], gaz, wc[cid], k=a.k, thr=a.thr, conf=a.conf)
                names = [n for n, _, _ in sorted(cands, key=lambda c: c[1])]  # best match last
            elif a.cond == "RETNB":  # retrieve over the 5-best list of a beam-5 first pass
                f0 = proc(y, sampling_rate=16000, return_tensors="pt").input_features
                with torch.inference_mode():
                    nb = model.generate(f0, language="en", task="transcribe", num_beams=5, num_return_sequences=5,
                                        do_sample=False, max_new_tokens=200)
                pool = {}
                for h in [b0[cid]] + [tok.decode(x, skip_special_tokens=True).strip() for x in nb]:
                    for n, sc, w in M.retrieve(h, gaz, k=a.k, thr=a.thr):
                        if sc > pool.get(n, (0, ""))[0]:
                            pool[n] = (sc, w)
                cands = [(n, sc, w) for n, (sc, w) in sorted(pool.items(), key=lambda kv: -kv[1][0])[:a.k]]
                names = [n for n, _, _ in sorted(cands, key=lambda c: c[1])]  # best match last
            kw = dict(language="en", task="transcribe", num_beams=1, do_sample=False, max_new_tokens=200)
            prompt = ""
            if names and a.cond != "TRIE":
                prompt = ", ".join(names) + "."
                kw["prompt_ids"] = torch.tensor(tok.get_prompt_ids(prompt))
            trie_names = full_trie_names if a.cond == "TRIE" else (names if a.cond in ("RETTRIE", "RETNB") else None)
            if trie_names:
                if a.cond == "TRIE":  # one trie over the whole gazetteer, built once
                    full_trie = globals().setdefault("_FT", M.TrieBias(tok, trie_names, a.bc, a.bs))
                    full_trie.t0 = None
                    kw["logits_processor"] = LogitsProcessorList([full_trie])
                else:
                    kw["logits_processor"] = LogitsProcessorList([M.TrieBias(tok, trie_names, a.bc, a.bs)])
            feats = proc(y, sampling_rate=16000, return_tensors="pt").input_features
            t0 = time.time()
            wconf = None
            with torch.inference_mode():
                if a.cond == "B0S":
                    g = model.generate(feats, **kw, return_dict_in_generate=True, output_scores=True)
                    out = g.sequences
                    gen = out[0, -len(g.scores):].tolist()
                    probs = [float(torch.softmax(sc[0].float(), -1)[t]) for sc, t in zip(g.scores, gen)]
                    wconf = []  # [word, min prob of its tokens]
                    for t, p in zip(gen, probs):
                        piece = tok.decode([t])
                        if t >= tok.eos_token_id or not piece:
                            continue
                        if piece.startswith(" ") or not wconf:
                            wconf.append([piece.strip(), p])
                        else:
                            wconf[-1][0] += piece; wconf[-1][1] = min(wconf[-1][1], p)
                else:
                    out = model.generate(feats, **kw)
            dt = time.time() - t0
            hyp = tok.decode(out[0], skip_special_tokens=True).strip()
            if prompt and hyp.startswith(prompt):
                hyp = hyp[len(prompt):].strip()
            fb = False
            if b0 and M.degenerate(hyp, b0[cid]):
                hyp, fb = b0[cid], True
            elif prompt and a.cond == "ORACLE":
                pass
            rec = dict(id=cid, cond=tag, hyp=hyp, prompt=prompt, cands=cands, fallback=fb, wconf=wconf,
                       decode_s=round(dt, 3), audio_s=round(len(y) / 16000, 2))
            fo.write(json.dumps(rec) + "\n"); fo.flush()
    print("done", a.data, tag, flush=True)


if __name__ == "__main__":
    main()
