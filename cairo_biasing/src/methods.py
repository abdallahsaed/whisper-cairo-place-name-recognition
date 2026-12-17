"""Training-free name biasing for Whisper Small (CPU, greedy).

- Gazetteer: phonetic index (metaphone + normalized spelling) over a name list.
- retrieve(): two-pass phoneme retrieval, scoring every 1-5 word window of the first-pass hypothesis.
- TrieBias: LogitsProcessor that adds a bonus to tokens continuing a gazetteer name (shallow-fusion trie).
- guard(): CB-Whisper-style fallback to the unprompted pass when the prompted output degenerates.
"""
import re, unicodedata, zlib
from functools import lru_cache
import jellyfish, torch
from rapidfuzz.distance import Levenshtein
from transformers import LogitsProcessor
from wordfreq import zipf_frequency

STOP = set("the a an of and or in on at to for from by with is was are be this that it as me my we our i you your "
           "how do get here far what time does open tomorrow want visit there near much taxi where next worth kids "
           "drop off thanks let meet front long take should see first bus walked yesterday then wait go please can".split())
GENERIC = set("street st square mosque museum church palace park bridge garden gardens city area village market gate "
              "tower towers new old al el the of and".split())


def fold(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[-_/]", " ", s)
    s = re.sub(r"['’.,!?;:()\"]", "", s)
    toks = ["al" if t in ("el", "il", "ul") else t for t in s.split()]
    return " ".join(t for t in toks if t != "the")


def phon(s):
    return jellyfish.metaphone(fold(s).replace(" ", ""))


class Gazetteer:
    def __init__(self, names):
        self.names = list(dict.fromkeys(names))
        self.norm = [fold(n) for n in self.names]
        self.key = [phon(n) for n in self.names]
        self.nw = [len(n.split()) for n in self.norm]

    def score(self, q, i):
        qk = phon(q)
        if not qk or not self.key[i]:
            return 0.0
        return 0.5 * Levenshtein.normalized_similarity(qk, self.key[i]) + \
               0.5 * Levenshtein.normalized_similarity(fold(q), self.norm[i])


def windows(hyp, nmax=5):
    toks = re.findall(r"[A-Za-z][A-Za-z'\-]*", hyp)
    out = set()
    for n in range(1, nmax + 1):
        for i in range(len(toks) - n + 1):
            w = toks[i:i + n]
            if w[0].lower() in STOP or w[-1].lower() in STOP:
                continue
            # Windows made only of common lowercase words are skipped; a capitalized non-generic word
            # (Whisper's proper-noun signal, e.g. "El Boston") keeps the window even if it is a common word.
            cap = any(t[0].isupper() for t in w if t.lower() not in GENERIC) and not (i == 0 and n == 1)
            if not cap and all(t.lower() in GENERIC or zipf_frequency(t.lower(), "en") >= 4.0 for t in w):
                continue
            out.add(" ".join(w))
    return out


def retrieve(hyp, gaz, k=5, thr=0.75):
    """Top-k gazetteer names phonetically close to some window of the first-pass hypothesis."""
    best = {}
    for w in windows(hyp):
        nw = len(fold(w).split())
        for i in range(len(gaz.names)):
            if abs(gaz.nw[i] - nw) > 1:
                continue
            s = gaz.score(w, i)
            if s >= thr and s > best.get(i, (0, ""))[0]:
                best[i] = (s, w)
    top = sorted(best.items(), key=lambda kv: -kv[1][0])[:k]
    return [(gaz.names[i], round(s, 3), w) for i, (s, w) in top]


def compression_ratio(t):
    b = t.encode()
    return len(b) / max(1, len(zlib.compress(b)))


def degenerate(hyp, base_hyp):
    return compression_ratio(hyp) > 2.4 or len(hyp.split()) < 0.5 * len(base_hyp.split())


class TrieBias(LogitsProcessor):
    """Shallow-fusion trie. bonus_cont is added to every token that continues a name prefix already
    emitted (prefix must start on a word boundary); bonus_start to first tokens of names."""

    def __init__(self, tok, names, bonus_cont=3.0, bonus_start=0.0):
        self.cont, self.start_ids, self.maxd = {}, set(), 1
        for n in names:
            for variant in {" " + n, " " + n.replace("-", " ")}:
                ids = tok.encode(variant, add_special_tokens=False)
                if not ids:
                    continue
                self.start_ids.add(ids[0])
                self.maxd = max(self.maxd, len(ids))
                for j in range(1, len(ids)):
                    self.cont.setdefault(tuple(ids[:j]), set()).add(ids[j])
        self.firsts = {p[0] for p in self.cont if len(p) == 1}
        self.bc, self.bs, self.t0 = bonus_cont, bonus_start, None

    def __call__(self, input_ids, scores):
        if self.t0 is None:
            self.t0 = input_ids.shape[1]
        for b in range(input_ids.shape[0]):
            gen = input_ids[b, self.t0:].tolist()
            boost = set()
            for j in range(1, min(self.maxd, len(gen)) + 1):
                nxt = self.cont.get(tuple(gen[-j:]))
                if nxt:
                    boost |= nxt
            if boost:
                idx = torch.tensor(sorted(boost))
                scores[b, idx] += self.bc
            if self.bs:
                scores[b, torch.tensor(sorted(self.start_ids))] += self.bs
        return scores


def retrieve_v3(hyp, gaz, k=5, thr=0.65):
    """v3 = v2 + exact-window rule: when a window of the first pass already IS a gazetteer name,
    near neighbours retrieved from that same window are dropped (Vermont must not become Fremont)."""
    best = {}
    exact_windows = set()
    for w in windows(hyp):
        nw = len(fold(w).split())
        fw = fold(w)
        for i in range(len(gaz.names)):
            if abs(gaz.nw[i] - nw) > 1:
                continue
            if gaz.norm[i] == fw:
                exact_windows.add(w)
            s = gaz.score(w, i)
            if s >= thr and s > best.get(i, (0, ""))[0]:
                best[i] = (s, w)
    keep = {i: v for i, v in best.items() if v[1] not in exact_windows or gaz.norm[i] == fold(v[1])}
    top = sorted(keep.items(), key=lambda kv: -kv[1][0])[:k]
    return [(gaz.names[i], round(s, 3), w) for i, (s, w) in top]


def retrieve_v4(hyp, gaz, wconf, k=5, thr=0.65, conf=0.8, plain_zipf=None):
    """v4 = v3 + confidence gate: only windows holding at least one word that Whisper's first pass
    emitted with token probability below `conf` may retrieve names (confident words are left alone).
    plain_zipf (optional strict mode, e.g. 4.5): also skip windows made only of common English words
    (zipf >= plain_zipf). Fewer wrong insertions on general speech, about 3 points lower Cairo recall."""
    low = {re.sub(r"[^a-z']", "", w.lower()) for w, p in (wconf or []) if p < conf}
    low.discard("")
    out = []
    for name, s, w in retrieve_v3(hyp, gaz, k=50, thr=thr):
        toks = {re.sub(r"[^a-z']", "", t.lower()) for t in w.split()}
        if not toks & low:
            continue
        if plain_zipf is not None and all(t.lower() in GENERIC or zipf_frequency(t.lower(), "en") >= plain_zipf
                                          for t in (x.strip("'-") for x in w.split()) if t):
            continue
        out.append((name, s, w))
    return out[:k]
