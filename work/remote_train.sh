#!/usr/bin/env bash
# Remote training script for layerwise KD on A6000 (45GB VRAM)
# Expects: Ingot repo already rsynced to /root/Ingot
set -euo pipefail

export PATH=$HOME/.local/bin:$PATH

echo "=== GPU check ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

echo "=== STEP 1: Install dependencies ==="
pip install -q torch safetensors transformers loguru huggingface_hub[hf_transfer] 2>&1 | tail -5

echo "=== STEP 2: Download teacher (Qwen3.5-9B) ==="
if [ ! -d /root/teacher ]; then
  HF_HUB_ENABLE_HF_TRANSFER=1 python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.5-9B', local_dir='/root/teacher')
"
fi
echo "Teacher ready: $(ls /root/teacher/*.safetensors 2>/dev/null | wc -l) shards"

echo "=== STEP 3: Run layerwise KD ==="
cd /root/Ingot
python work/run_layerwise_kd.py \
    --gguf models/genesis/Ingot-genesis-9B-Q2.gguf \
    --teacher /root/teacher \
    --data work/train_data.jsonl \
    --work work/layerwise_kd_run \
    --max-seq 1024 \
    --layers-per-pass 4 \
    --steps-per-pass 200 \
    --lr-latent 0.02 \
    --lr-scale 1e-5 \
    --pack

echo "=== DONE ==="
ls -lh work/layerwise_kd_run/
