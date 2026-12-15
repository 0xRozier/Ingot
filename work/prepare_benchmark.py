#!/usr/bin/env python3
"""Download the Ingot Parquet dataset and produce stratified benchmark JSONL files.

Produces:
  work/eval_benchmark.jsonl  — 120 samples, proportional to qwen35_9b domain shares
  work/eval_holdout.jsonl    — 30 samples, same proportions

Requires: pip install pyarrow huggingface_hub
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

# ── Config (matches ingot/src/eval_service/config.py for qwen35_9b) ──────

DATASET_REPO = "dendriteholdings/ingot_dataset"
DATASET_REVISION = "6b1c916f2ca24818ba9f6886221b3007fa93599f"
DATASET_SPLIT = "chungus"
LINE = "9b"  # qwen35_9b line filter

# Domain shares for qwen35_9b (from config.py DOMAIN_SHARES)
DOMAIN_SHARES = {
    "function_calling": 17.5,
    "policy_tool_use": 12.5,
    "instruction_following": 10,
    "long_context": 10,
    "date_time": 5,
    "math": 8.75,
    "knowledge": 8.75,
    "science_hard": 5,
    "competitive_coding": 2.5,
    "reasoning": 7.5,
    "terminal": 7.5,
    "swe": 5,
}

# Target counts (120 benchmark, 30 holdout) — pre-computed from shares
BENCHMARK_SIZE = 120
HOLDOUT_SIZE = 30

# All other families' line values — rows tagged with these are excluded
OTHER_LINES = frozenset({"27b", "35b"})

OUT_DIR = Path(__file__).resolve().parent


def _rank(seed: str, name: str) -> int:
    """Deterministic ranking — same SHA256 algo as upstream dataset.py._rank."""
    return int.from_bytes(hashlib.sha256(f"{seed}\x00{name}".encode()).digest(), "big")


def _quotas(total: int) -> dict[str, int]:
    """Allocate `total` samples across domains proportionally to DOMAIN_SHARES.
    Uses largest-remainder method to hit exactly `total`."""
    raw = {d: total * share / 100 for d, share in DOMAIN_SHARES.items()}
    floored = {d: int(v) for d, v in raw.items()}
    remainder = {d: raw[d] - floored[d] for d in raw}
    allocated = sum(floored.values())
    # give remaining slots to domains with largest fractional parts
    for d in sorted(remainder, key=lambda d: -remainder[d]):
        if allocated >= total:
            break
        floored[d] += 1
        allocated += 1
    return floored


def _object_arguments(messages: list[dict]) -> list[dict]:
    """Ensure tool call arguments are dicts, not JSON strings (matches upstream)."""
    for message in messages:
        for call in message.get("tool_calls") or ():
            function = call.get("function", call)
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                arguments = json.loads(arguments) if arguments.strip() else {}
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                raise ValueError("tool-call arguments that are not a JSON object")
            function["arguments"] = arguments
    return messages


def _parse_row(row: dict) -> dict | None:
    """Parse a Parquet row into a sample dict. Returns None if unparseable."""
    # Filter by line: keep rows with no line or line matching ours
    line = (row.get("line") or "").strip().lower()
    if line and line != LINE and line in OTHER_LINES | {LINE}:
        # Has a line tag that isn't ours
        if line != LINE:
            return None

    domain = row.get("domain", "")
    if domain not in DOMAIN_SHARES:
        return None

    # Build sample ID: dataset/split/entry_name/language
    parts = [row.get("dataset", ""), row.get("split", ""), row.get("entry_name", ""), row.get("language", "")]
    sample_id = "/".join(parts)

    # Parse messages
    conversation = row.get("conversation")
    if conversation:
        try:
            chat = json.loads(conversation)
            messages = _object_arguments(chat["messages"])
            tools = chat.get("tools")
        except (json.JSONDecodeError, KeyError, ValueError):
            return None
    else:
        user_prompt = row.get("user_prompt", "")
        if not user_prompt:
            return None
        messages = [{"role": "user", "content": user_prompt}]
        tools = None

    result = {
        "id": sample_id,
        "domain": domain,
        "messages": messages,
    }
    if tools:
        result["tools"] = tools
    return result


def main():
    print(f"Downloading {DATASET_REPO}@{DATASET_REVISION} split={DATASET_SPLIT}...")
    pattern = f"data/{DATASET_SPLIT}-*.parquet"
    root = Path(snapshot_download(
        DATASET_REPO,
        revision=DATASET_REVISION,
        repo_type="dataset",
        allow_patterns=pattern,
    ))
    files = sorted(root.glob(pattern))
    if not files:
        raise ValueError(f"No parquet files found matching {pattern} in {root}")
    print(f"Found {len(files)} parquet file(s)")

    # Read all rows, group by domain
    by_domain: dict[str, list[dict]] = defaultdict(list)
    total_rows = 0
    skipped = 0

    for path in files:
        table = pq.read_table(path)
        rows = table.to_pylist()
        total_rows += len(rows)
        for row in rows:
            sample = _parse_row(row)
            if sample is None:
                skipped += 1
                continue
            by_domain[sample["domain"]].append(sample)

    print(f"Total rows: {total_rows}, parsed: {sum(len(v) for v in by_domain.values())}, skipped: {skipped}")
    for domain in sorted(by_domain):
        print(f"  {domain}: {len(by_domain[domain])} samples available")

    # Stratified sampling with deterministic ranking
    seed = "benchmark_v1"
    benchmark_quotas = _quotas(BENCHMARK_SIZE)
    holdout_quotas = _quotas(HOLDOUT_SIZE)

    print(f"\nBenchmark quotas ({BENCHMARK_SIZE} total):")
    for d in sorted(benchmark_quotas):
        print(f"  {d}: {benchmark_quotas[d]}")

    print(f"\nHoldout quotas ({HOLDOUT_SIZE} total):")
    for d in sorted(holdout_quotas):
        print(f"  {d}: {holdout_quotas[d]}")

    benchmark_samples = []
    holdout_samples = []

    for domain, samples in by_domain.items():
        bq = benchmark_quotas.get(domain, 0)
        hq = holdout_quotas.get(domain, 0)
        needed = bq + hq

        if len(samples) < needed:
            print(f"WARNING: {domain} has only {len(samples)} samples, need {needed}")

        # Rank all samples deterministically
        ranked = sorted(samples, key=lambda s: _rank(seed, s["id"]))

        # First bq go to benchmark, next hq go to holdout (no overlap)
        benchmark_samples.extend(ranked[:bq])
        holdout_samples.extend(ranked[bq:bq + hq])

    # Sort by ID for reproducibility
    benchmark_samples.sort(key=lambda s: s["id"])
    holdout_samples.sort(key=lambda s: s["id"])

    # Write output
    benchmark_path = OUT_DIR / "eval_benchmark.jsonl"
    holdout_path = OUT_DIR / "eval_holdout.jsonl"

    with open(benchmark_path, "w") as f:
        for sample in benchmark_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    with open(holdout_path, "w") as f:
        for sample in holdout_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"\nWritten {len(benchmark_samples)} samples to {benchmark_path}")
    print(f"Written {len(holdout_samples)} samples to {holdout_path}")

    # Verify domain distribution
    print("\nBenchmark domain distribution:")
    domain_counts = defaultdict(int)
    for s in benchmark_samples:
        domain_counts[s["domain"]] += 1
    for d in sorted(domain_counts):
        print(f"  {d}: {domain_counts[d]} (target: {benchmark_quotas.get(d, 0)})")

    print("\nHoldout domain distribution:")
    domain_counts = defaultdict(int)
    for s in holdout_samples:
        domain_counts[s["domain"]] += 1
    for d in sorted(domain_counts):
        print(f"  {d}: {domain_counts[d]} (target: {holdout_quotas.get(d, 0)})")


if __name__ == "__main__":
    main()
