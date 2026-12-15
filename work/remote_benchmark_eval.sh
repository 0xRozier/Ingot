#!/usr/bin/env bash
# Remote benchmark eval on A6000 (45GB VRAM)
# Full 117-sample benchmark: genesis baseline + Exp 3 challenger
set -euo pipefail

export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== GPU check ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

echo "=== STEP 1: Install dependencies ==="
pip install -q torch safetensors transformers loguru huggingface_hub[hf_transfer] pyarrow accelerate 2>&1 | tail -5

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
GENESIS_GGUF=$(ls /root/genesis/*.gguf 2>/dev/null | head -1)
echo "Genesis GGUF: $GENESIS_GGUF"

cd /root/Ingot

echo "=== STEP 4: Pack Exp 3 challenger GGUF ==="
if [ ! -f /root/challenger.gguf ]; then
  cd /root/Ingot/ingot
  python3 -m miner.ternary.pack \
    --base "$GENESIS_GGUF" \
    --delta /root/Ingot/work/e2e_run/best.safetensors \
    --teacher-dir /root/teacher \
    --out /root/challenger.gguf
  cd /root/Ingot
  echo "Challenger GGUF packed: $(du -h /root/challenger.gguf | cut -f1)"
else
  echo "Using existing /root/challenger.gguf"
fi

echo "=== STEP 5: Teacher phase (117 samples, all domains) ==="
echo "This generates teacher answers + logprobs. Takes ~2-3h for long prompts."
rm -rf /tmp/canonical_eval_cache
python3 work/canonical_eval.py \
    --teacher /root/teacher \
    --king /root/genesis \
    --challenger /root/genesis \
    --data work/eval_benchmark.jsonl \
    --max-answer 512 \
    --cache-dir /tmp/canonical_eval_cache \
    --out /root/genesis_self_eval.jsonl

echo ""
echo "=== STEP 6: Genesis vs Exp 3 challenger ==="
python3 work/canonical_eval.py \
    --teacher /root/teacher \
    --king /root/genesis \
    --challenger /root/challenger.gguf \
    --data work/eval_benchmark.jsonl \
    --max-answer 512 \
    --cache-dir /tmp/canonical_eval_cache \
    --out /root/exp3_vs_genesis.jsonl

echo ""
echo "=== DONE ==="
echo "Results:"
echo "  Genesis self-eval:  /root/genesis_self_eval.jsonl"
echo "  Exp3 vs Genesis:    /root/exp3_vs_genesis.jsonl"
