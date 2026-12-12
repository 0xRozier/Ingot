#!/usr/bin/env python3
"""Run layerwise KD on a GPU pod. Self-contained entry point.

Usage on the pod:
    cd /root/Ingot
    python work/run_layerwise_kd.py \
        --gguf models/genesis/Ingot-genesis-9B-Q2.gguf \
        --teacher models/teacher \
        --data work/train_data.jsonl \
        --work work/layerwise_kd_run
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

# Add ingot paths
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ingot"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ingot" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "strategies"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", type=Path, required=True, help="Base GGUF (genesis)")
    p.add_argument("--teacher", type=Path, required=True, help="Teacher model dir")
    p.add_argument("--data", type=Path, required=True, help="Training data JSONL")
    p.add_argument("--work", type=Path, default=Path("work/layerwise_kd_run"))
    p.add_argument("--layers-per-pass", type=int, default=4)
    p.add_argument("--steps-per-pass", type=int, default=200)
    p.add_argument("--lr-latent", type=float, default=0.02)
    p.add_argument("--lr-scale", type=float, default=1e-5)
    p.add_argument("--max-seq", type=int, default=2048)
    p.add_argument("--pack", action="store_true", help="Also pack delta into GGUF")
    a = p.parse_args()

    import torch
    logger.info("CUDA available: {c}, devices: {n}", c=torch.cuda.is_available(),
                n=torch.cuda.device_count())
    if torch.cuda.is_available():
        logger.info("GPU: {g}, VRAM: {v:.1f} GB",
                     g=torch.cuda.get_device_name(0),
                     v=torch.cuda.get_device_properties(0).total_memory / 1e9)

    config = {
        "strategies": {
            "layerwise_kd": {
                "layers_per_pass": a.layers_per_pass,
                "steps_per_pass": a.steps_per_pass,
                "lr_latent": a.lr_latent,
                "lr_scale": a.lr_scale,
                "max_seq": a.max_seq,
            }
        }
    }

    from strategies.layerwise_kd import LayerwiseKDStrategy
    strategy = LayerwiseKDStrategy(config)

    t0 = time.monotonic()
    result = asyncio.run(strategy.run(
        base_gguf=a.gguf,
        teacher_dir=a.teacher,
        data_path=a.data,
        work_dir=a.work,
    ))

    elapsed = time.monotonic() - t0
    logger.info("Result: success={s}, codes_flipped={f}, time={t:.0f}s",
                s=result.success, f=result.codes_flipped, t=elapsed)

    if result.success and result.output_path:
        logger.info("Delta saved to: {p}", p=result.output_path)

        if a.pack:
            logger.info("Packing delta into GGUF...")
            from miner.ternary.pack import pack
            from transformers import AutoConfig
            from safetensors.torch import load_file

            cfg = AutoConfig.from_pretrained(str(a.teacher))
            text = getattr(cfg, "text_config", cfg)
            delta = load_file(result.output_path)

            out_gguf = a.work / "model.gguf"
            n = pack(a.gguf, delta, out_gguf, text)
            logger.info("Packed {n} tensors -> {p}", n=n, p=out_gguf)
    elif result.error:
        logger.error("Failed: {e}", e=result.error)


if __name__ == "__main__":
    main()
