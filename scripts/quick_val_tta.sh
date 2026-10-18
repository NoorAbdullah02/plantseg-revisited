#!/usr/bin/env bash
# Fast VAL-only inference sweep for one checkpoint (no boundary metrics): scripts/quick_val_tta.sh CKPT
cd "$(dirname "$0")/.."
PY=/home/ice/miniforge3/envs/plantseg-q1/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CK=$1; tag=$(basename $(dirname $CK))_$(basename $CK .pth)
F="--split val --fusion single --fusions none single cls cls+pix --no_boundary"
run() { $PY -m src.evaluation.evaluate --ckpt $CK $F "$@" > "logs/qv_${tag}_$(echo "$@" | tr -c 'a-z0-9' '_').log" 2>&1 || echo "FAILED $tag $*"; }
run
run --flip
run --flip --scales 0.5 0.75 1.0 1.25 1.5 1.75
run --flip --short_side 640
run --flip --short_side 768
echo "=== $(date) quick_val_tta done $tag"
