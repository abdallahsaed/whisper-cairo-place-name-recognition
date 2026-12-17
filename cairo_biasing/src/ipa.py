"""IPA (espeak-ng via piper) phoneme retrieval: score = 0.5 * IPA similarity + 0.5 * consonant-skeleton similarity."""
import re
from functools import lru_cache
from rapidfuzz.distance import Levenshtein
from piper.phonemize_espeak import EspeakPhonemizer
import methods as M

_P = EspeakPhonemizer()
VOW = set("aeiouyæɑɐɒɔəɘɛɜɞɤɨɪʉʊʌʏøœɶ")


@lru_cache(maxsize=200000)
def ipa(s):
    ph = "".join("".join(x) for x in _P.phonemize("en-us", M.fold(s)))
    return re.sub(r"[ˈˌːˑ\s‿ʲ]", "", ph)


def skel(p):
    return "".join(ch for ch in p if ch not in VOW)


class IPAGazetteer(M.Gazetteer):
    def __init__(self, names):
        super().__init__(names)
        self.ipa = [ipa(n) for n in self.names]
        self.sk = [skel(p) for p in self.ipa]

    def score(self, q, i):
        qi = ipa(q)
        if not qi or not self.ipa[i]:
            return 0.0
        return 0.5 * Levenshtein.normalized_similarity(qi, self.ipa[i]) + \
               0.5 * Levenshtein.normalized_similarity(skel(qi), self.sk[i])


class FusedGazetteer(IPAGazetteer):
    """Average of the metaphone+spelling score and the IPA score."""

    def score(self, q, i):
        return 0.5 * M.Gazetteer.score(self, q, i) + 0.5 * IPAGazetteer.score(self, q, i)
