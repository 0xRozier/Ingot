#!/usr/bin/env bash
# Remote benchmark eval on A6000 (45GB VRAM)
# Steps: install deps, download models, run self-eval + genesis baseline
set -euo pipefail

export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== GPU check ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

echo "=== STEP 1: Install dependencies ==="
pip install -q torch safetensors transformers loguru huggingface_hub[hf_transfer] pyarrow 2>&1 | tail -5

echo "=== STEP 2: Download teacher (Qwen3.5-9B) ==="
if [ ! -d /root/teacher ]; then
  HF_HUB_ENABLE_HF_TRANSFER=1 python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.5-9B',
    revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a',
    local_dir='/root/teacher',
    ignore_patterns=['*.bin', '*.gguf'])
"
fi
echo "Teacher ready: $(ls /root/teacher/*.safetensors 2>/dev/null | wc -l) shards"

echo "=== STEP 3: Download genesis GGUF ==="
if [ ! -d /root/genesis ]; then
  HF_HUB_ENABLE_HF_TRANSFER=1 python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('dendriteholdings/Ingot-genesis-9B-Q2',
    revision='d3e7f1e9d3bb23e8946cbacb723ae309326c6973',
    local_dir='/root/genesis')
"
fi
echo "Genesis ready: $(ls /root/genesis/*.gguf 2>/dev/null | wc -l) GGUF file(s)"

cd /root/Ingot

echo "=== STEP 4: Self-eval (genesis vs genesis) ==="
echo "Expected: delta = 0.0"
rm -rf /tmp/canonical_eval_cache
python3 work/canonical_eval.py \
    --teacher /root/teacher \
    --king /root/genesis \
    --challenger /root/genesis \
    --data work/eval_benchmark.jsonl \
    --max-answer 512 \
    --cache-dir /tmp/canonical_eval_cache \
    --out /root/self_eval_results.jsonl

echo ""
echo "=== STEP 5: Genesis baseline ==="
echo "Expected: KL ~0.04-0.06"
# Reuse cached teacher answers from self-eval
python3 work/canonical_eval.py \
    --teacher /root/teacher \
    --king /root/genesis \
    --challenger /root/genesis \
    --data work/eval_benchmark.jsonl \
    --max-answer 512 \
    --cache-dir /tmp/canonical_eval_cache \
    --out /root/genesis_baseline_results.jsonl

echo ""
echo "=== DONE ==="
echo "Results saved to /root/self_eval_results.jsonl and /root/genesis_baseline_results.jsonl"
