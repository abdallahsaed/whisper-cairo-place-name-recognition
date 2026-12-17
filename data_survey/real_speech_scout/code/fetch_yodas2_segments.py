"""Fetch only matched utterance clips from YODAS2.
usage: python -I fetch_yodas2_segments.py MATCHES_CSV OUT_DIR [max_shards]
For each needed audio shard (data/enXXX/audio/NNNNNNNN.tar.gz, ~1-1.5 GB) it streams the tar.gz
over HTTPS, extracts only the needed <audio_id>.wav members (24 kHz) into memory, cuts [start_s,end_s]
(+0.3 s padding), writes 16 kHz wavs + a manifest; nothing else is stored on disk."""
import sys, csv, tarfile, requests, io, collections, os, soundfile as sf, numpy as np
from math import gcd
from scipy.signal import resample_poly
src, out = sys.argv[1], sys.argv[2]; maxsh = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
os.makedirs(out, exist_ok=True)
need = collections.defaultdict(list)
for r in csv.DictReader(open(src)): need[r['audio_tar_yodas2']].append(r)
man = csv.writer(open(os.path.join(out, 'manifest.csv'), 'a', newline=''))
for k, (tarp, rows) in enumerate(sorted(need.items(), key=lambda x: -len(x[1]))):
    if k >= maxsh: break
    want = collections.defaultdict(list)
    for r in rows: want['./%s.wav' % r['audio_id']].append(r)
    resp = requests.get('https://huggingface.co/datasets/espnet/yodas2/resolve/main/' + tarp, stream=True, timeout=600)
    with tarfile.open(fileobj=resp.raw, mode='r|gz') as tf:
        for m in tf:
            if m.name not in want: continue
            wav, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype='float32')
            for r in want.pop(m.name):
                a = max(0, int((float(r['start_s']) - .3) * sr)); b = int((float(r['end_s']) + .3) * sr)
                seg = resample_poly(wav[a:b], 16000 // gcd(16000, sr), sr // gcd(16000, sr))
                fn = os.path.join(out, r['utt_id'] + '.wav'); sf.write(fn, seg, 16000)
                man.writerow([fn, r['utt_id'], r['names'], r['text'], r['youtube_url']])
            if not want: break   # stop streaming once all needed videos are found
    resp.close(); print('done', tarp, flush=True)
