#!/bin/bash
cd "$(dirname "$0")/.."; export USE_HUB_KERNELS=0; PY="${PYTHON:-python}"
$PY scripts/known.py build && PYTHONPATH=scripts $PY scripts/known_base.py && $PY scripts/score_known.py main_17 main_29 main_43 noq_17 base_17 && echo SCORED
$PY scripts/qwen_known.py
$PY scripts/cost.py
for s in 17 29 43; do $PY scripts/train_curves.py $s; done; echo NIGHT DONE
