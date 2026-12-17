"""Score runs: name recall (strict = folded exact containment; fuzzy = best same-length window with
normalized Levenshtein >= 0.85), gazetteer-name insertions, WER, fallback rate, paired McNemar vs B0."""
import glob, json, sys, re
import jiwer, numpy as np, pandas as pd
from rapidfuzz.distance import Levenshtein
from scipy.stats import binomtest
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
from wordfreq import zipf_frequency
import methods as M
from run import load_data

DATA = sys.argv[1]
ROOT = "/home/user/cairo"
WN = EnglishTextNormalizer({})
ids, _, gold, gazn = load_data(DATA)
refs = (pd.read_csv(f"{ROOT}/{'dev' if DATA == 'cairo' else 'test'}/devset.csv") if DATA.startswith("cairo") else
        pd.read_csv("/mnt/project-files/pilot_geo_asr/results/pilot_sample.csv")).set_index("id").transcript
GZ = [g for g in {M.fold(n) for n in gazn}
      if len(g.split()) >= 2 or zipf_frequency(g, "en") < 3.0]


def contains(h, n):
    return f" {n} " in f" {h} "


def fuzzy(h, n, thr=0.85):
    ht, k = h.split(), len(n.split())
    return any(Levenshtein.normalized_similarity(" ".join(ht[i:i + k]), n) >= thr for i in range(len(ht) - k + 1))


def score(recs):
    m, c = [], []
    for r in recs:
        h, ref = M.fold(r["hyp"]), refs[r["id"]]
        fr = M.fold(ref)
        for n in gold[r["id"]]:
            fn = M.fold(n)
            m.append(dict(id=r["id"], name=n, hit=contains(h, fn), fuzzy=fuzzy(h, fn)))
        ins = [g for g in GZ if contains(h, g) and not contains(fr, g)]
        rr, hh = WN(ref), WN(r["hyp"])
        o = jiwer.process_words(rr or "<empty>", hh or "")
        c.append(dict(id=r["id"], neg=len(gold[r["id"]]) == 0, ins=len(ins), ins_list="|".join(ins),
                      errs=o.substitutions + o.deletions + o.insertions, n=len(rr.split()),
                      fb=r.get("fallback", False), dt=r["decode_s"], au=r["audio_s"]))
    return pd.DataFrame(m), pd.DataFrame(c)


runs = {f.split("/")[-1][:-6]: [json.loads(l) for l in open(f)] for f in sorted(glob.glob(f"{ROOT}/runs/{DATA}/*.jsonl"))}
runs = {k: v for k, v in runs.items() if len(v) == len(ids)}  # skip runs still in progress
S, MM, CC = [], {}, {}
for k, recs in runs.items():
    m, c = score(recs); MM[k], CC[k] = m, c
    S.append(dict(cond=k, clips=len(c), recall=m.hit.mean(), fuzzy_recall=m.fuzzy.mean(), n_names=len(m),
                  WER=c.errs.sum() / c.n.sum(), WER_neg=c[c.neg].errs.sum() / c[c.neg].n.sum(),
                  ins=int(c.ins.sum()), neg_with_ins=f"{int((c[c.neg].ins > 0).sum())}/{int(c.neg.sum())}",
                  fallbacks=int(c.fb.sum()), sec_per_clip=c.dt.mean()))
S = pd.DataFrame(S)
T = []
for k in runs:
    b = "B0" + ("_snr" + k.split("_snr")[1] if "_snr" in k else "")
    if k == b or b not in MM:
        continue
    a, n = MM[b].set_index(["id", "name"]).hit, MM[k].set_index(["id", "name"]).hit
    n = n.reindex(a.index)
    fx, br = int((~a & n).sum()), int((a & ~n).sum())
    T.append(dict(cond=k, vs=b, fixed=fx, broken=br, p=binomtest(fx, fx + br).pvalue if fx + br else 1.0,
                  dWER=(CC[k].errs.sum() - CC[b].errs.sum()) / CC[b].n.sum()))
pd.set_option("display.width", 250)
print(S.round(3).to_string(index=False)); print(pd.DataFrame(T).round(4).to_string(index=False))
S.to_csv(f"{ROOT}/results_{DATA}_summary.csv", index=False)
pd.DataFrame(T).to_csv(f"{ROOT}/results_{DATA}_paired.csv", index=False)
pd.concat([d.assign(cond=k) for k, d in CC.items()]).to_csv(f"{ROOT}/results_{DATA}_per_clip.csv", index=False)
pd.concat([d.assign(cond=k) for k, d in MM.items()]).to_csv(f"{ROOT}/results_{DATA}_per_name.csv", index=False)
