#!/usr/bin/env bash
# All-in-one remote eval script for multi-GPU pod
# Expects: GGUFs already uploaded to /root/king/ and /root/challenger/
set -euo pipefail

REPO=/root/repo
export PATH=$HOME/.local/bin:$PATH

echo "=== GPU check ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
NUM_GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
echo "Detected $NUM_GPUS GPUs"

echo "=== STEP 1: Clone repo ==="
if [ ! -d "$REPO" ]; then
  cd /root
  git clone --recurse-submodules https://github.com/DendriteLabs/ingot.git repo
fi
cd "$REPO"

echo "=== STEP 2: Download teacher ==="
if [ ! -d /root/teacher ]; then
  pip install -q huggingface_hub[hf_transfer] hf_transfer 2>/dev/null || true
  HF_HUB_ENABLE_HF_TRANSFER=1 python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.5-9B', local_dir='/root/teacher')
"
fi
echo "Teacher ready: $(ls /root/teacher/*.safetensors 2>/dev/null | wc -l) shards"

echo "=== STEP 3: Setup eval box (vLLM + patches) ==="
if [ ! -f .venv/bin/python ]; then
  bash scripts/setup_eval_box.sh
fi

echo "=== STEP 4: Build llama-states ==="
if [ ! -f build/llama_states/llama-states ]; then
  cmake -S llama-prism -B llama-prism/build \
    -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build llama-prism/build -j "$(nproc)" --target llama ggml ggml-base
  cmake -S src/eval_service/llama_states -B build/llama_states \
    -DLLAMA_DIR="$PWD/llama-prism" -DCMAKE_BUILD_TYPE=Release
  cmake --build build/llama_states -j "$(nproc)"
fi
ls -la build/llama_states/llama-states
echo "=== llama-states built ==="

echo "=== STEP 5: Verify GGUFs ==="
ls -lh /root/king/*.gguf /root/challenger/*.gguf

echo "=== STEP 6: Run eval_smoke ==="
# With 2 GPUs: teacher on GPU 0 (vLLM, needs ~18GB + KV cache)
# King and challenger both on GPU 1 (llama-states)
# llama_per_gpu=2: 2 king + 2 challenger = 4 processes × ~5.65 GiB = 22.6 GiB + 1.89 GiB head = 24.5 GiB (fits in 48 GiB)
LAST_GPU=$((NUM_GPUS - 1))
INGOT_TEACHER_GPUS=0 INGOT_KING_GPUS=$LAST_GPU INGOT_CHALLENGER_GPUS=$LAST_GPU \
  INGOT_LLAMA_PER_GPU=2 \
  .venv/bin/python scripts/eval_smoke.py \
    --family qwen35_9b --quant q2 \
    --teacher /root/teacher \
    --king /root/king \
    --challenger /root/challenger \
    --samples 8

echo "=== DONE ==="
