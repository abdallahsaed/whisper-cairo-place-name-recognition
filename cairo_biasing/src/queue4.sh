#!/bin/bash
export HF_HOME=/home/user/models/hf HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error
PY=/home/user/venv/bin/python
while ! grep -q B0SDONE queue3.log; do sleep 15; done
r() { $PY run.py "$@" 2>&1 | grep -v Loading; }
r pilot RETTRIE --ret v4 --conf 0.8 --thr 0.65 --tag v4
r cairotest RETTRIE --ret v4 --conf 0.8 --thr 0.65 --tag v4
r cairo RETTRIE --ret v4 --conf 0.8 --thr 0.65 --tag v4
echo V4DONE
