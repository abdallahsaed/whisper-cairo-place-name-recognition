#!/bin/bash
export HF_HOME=/home/user/models/hf HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error
PY=/home/user/venv/bin/python
while ! grep -q QUEUEDONE queue.log; do sleep 15; done
r() { $PY run.py "$@" 2>&1 | grep -v Loading; }
r cairo B0S; r pilot B0S; r cairotest B0S
echo B0SDONE
