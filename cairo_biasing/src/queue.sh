#!/bin/bash
export HF_HOME=/home/user/models/hf HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error
PY=/home/user/venv/bin/python
while pgrep -f "run.py cairo" >/dev/null; do sleep 10; done
r() { $PY run.py "$@" 2>&1 | grep -v Loading; }
r cairo RET --thr 0.65 --tag v2
r cairo RETTRIE --thr 0.65 --tag v2
for d in cairotest; do
  r $d B0; r $d RET --thr 0.65 --tag v2; r $d RETTRIE --thr 0.65 --tag v2; r $d TRIE; r $d ORACLE
  r $d B0 --snr 5; r $d RET --thr 0.65 --tag v2 --snr 5; r $d RETTRIE --thr 0.65 --tag v2 --snr 5; r $d ORACLE --snr 5
done
r pilot B0; r pilot RET --thr 0.65 --tag v2; r pilot RETTRIE --thr 0.65 --tag v2; r pilot TRIE
echo QUEUEDONE
