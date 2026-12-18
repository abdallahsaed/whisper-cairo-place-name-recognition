"""Production entry point: Whisper Small + Cairo place-name biasing (training-free, CPU).

    from cairo_asr import CairoASR
    asr = CairoASR("cairo_gazetteer.csv")
    out = asr.transcribe("question.wav")   # dict: text, first_pass, candidates, fallback, seconds

    python cairo_asr.py cairo_gazetteer.csv clip1.wav [clip2.wav ...]

Pipeline (v4, see the report): pass 1 greedy with per-word confidence -> phoneme retrieval of up to
5 gazetteer names from low-confidence windows (exact gazetteer names in pass 1 are protected) ->
pass 2 with the names in the prompt (best last) + trie bonus on those names -> guard that falls back
to pass 1 if pass 2 loops or loses more than half the words.
"""
import sys, time
import librosa, pandas as pd, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor, LogitsProcessorList
import methods as M

MODEL, REV = "openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d"


class CairoASR:
    def __init__(self, gazetteer_csv, k=5, thr=0.65, conf=0.8, trie_bonus=3.0, plain_zipf=None, threads=4,
                 task="transcribe", language="en", adapter=None):
        """task="translate", language="ar" turns Egyptian Arabic or code-switched speech into English text.
        adapter: path to a LoRA adapter folder (e.g. lora_adapter/) to use the fine-tuned model."""
        torch.set_num_threads(threads)
        self.proc = WhisperProcessor.from_pretrained(MODEL, revision=REV)
        self.model = WhisperForConditionalGeneration.from_pretrained(MODEL, revision=REV).eval()
        if adapter:  # optional LoRA adapter (folder saved with save_pretrained), merged for plain CPU inference
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload().eval()
        self.tok = self.proc.tokenizer
        self.gaz = M.Gazetteer(pd.read_csv(gazetteer_csv).name.tolist())
        self.k, self.thr, self.conf, self.bonus, self.plain_zipf = k, thr, conf, trie_bonus, plain_zipf
        self.task, self.language = task, language

    def _pass1(self, feats):
        g = self.model.generate(feats, language=self.language, task=self.task, num_beams=1, do_sample=False,
                                max_new_tokens=200, return_dict_in_generate=True, output_scores=True)
        gen = g.sequences[0, -len(g.scores):].tolist()
        wconf = []
        for sc, t in zip(g.scores, gen):
            piece = self.tok.decode([t])
            if t >= self.tok.eos_token_id or not piece:
                continue
            p = float(torch.softmax(sc[0].float(), -1)[t])
            if piece.startswith(" ") or not wconf:
                wconf.append([piece.strip(), p])
            else:
                wconf[-1][0] += piece; wconf[-1][1] = min(wconf[-1][1], p)
        return self.tok.decode(g.sequences[0], skip_special_tokens=True).strip(), wconf

    def transcribe(self, audio):
        y = librosa.load(audio, sr=16000, mono=True)[0] if isinstance(audio, str) else audio
        feats = self.proc(y, sampling_rate=16000, return_tensors="pt").input_features
        t0 = time.time()
        with torch.inference_mode():
            hyp1, wconf = self._pass1(feats)
            cands = M.retrieve_v4(hyp1, self.gaz, wconf, k=self.k, thr=self.thr, conf=self.conf,
                                  plain_zipf=self.plain_zipf)
            if not cands:
                return dict(text=hyp1, first_pass=hyp1, candidates=[], fallback=False, seconds=time.time() - t0)
            names = [n for n, _, _ in sorted(cands, key=lambda c: c[1])]  # best match last
            prompt = ", ".join(names) + "."
            out = self.model.generate(feats, language=self.language, task=self.task, num_beams=1, do_sample=False,
                                      max_new_tokens=200, prompt_ids=torch.tensor(self.tok.get_prompt_ids(prompt)),
                                      logits_processor=LogitsProcessorList([M.TrieBias(self.tok, names, self.bonus)]))
        hyp2 = self.tok.decode(out[0], skip_special_tokens=True).strip()
        if hyp2.startswith(prompt):
            hyp2 = hyp2[len(prompt):].strip()
        fb = M.degenerate(hyp2, hyp1)
        return dict(text=hyp1 if fb else hyp2, first_pass=hyp1, candidates=cands, fallback=fb,
                    seconds=time.time() - t0)


if __name__ == "__main__":
    asr = CairoASR(sys.argv[1])
    for f in sys.argv[2:]:
        r = asr.transcribe(f)
        print(f"{f}\n  pass 1: {r['first_pass']}\n  final : {r['text']}\n  names : {[c[0] for c in r['candidates']]}  ({r['seconds']:.1f}s)")
