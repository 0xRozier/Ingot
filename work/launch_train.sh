#!/bin/bash
set -euo pipefail
cd /root/Ingot
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec python work/run_layerwise_kd.py \
    --gguf models/genesis/Ingot-genesis-9B-Q2.gguf \
    --teacher /root/teacher \
    --data work/train_data.jsonl \
    --work work/layerwise_kd_run \
    --max-seq 1024 \
    --layers-per-pass 2 \
    --steps-per-pass 200 \
    --lr-latent 0.02 \
    --lr-scale 1e-5 \
    --pack
