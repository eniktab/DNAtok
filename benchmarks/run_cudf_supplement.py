#!/usr/bin/env python3
"""Standalone cuDF baseline benchmark, designed to run *inside* a RAPIDS
singularity container.

Why standalone: the main bench (`run_publication_bench.py`) runs inside
the NGC PyTorch container, which does not ship cuDF. The cuDF library
lives in its own RAPIDS container. Rather than try to merge the two
runtimes (which would require a custom image with both, ~25 GB), we
run cuDF separately and emit a small CSV that the figure-generation
script can splice into the cross-platform comparison.

Usage (inside a RAPIDS container):
    python benchmarks/run_cudf_supplement.py \
        --out-dir ${RESULTS_DIR:-results_hpc/publication_cudf}

Output schema mirrors `run_publication_bench.py`'s `bench_summary.csv`
columns (subset) so the figure code can concatenate.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

try:
    import cudf
except Exception as exc:
    sys.stderr.write(f"FATAL: cuDF not importable; ensure you are inside a RAPIDS container.  ({exc})\n")
    sys.exit(2)


SCENARIOS = [
    ("standard",    32, 1000),
    ("short",      128,  128),
    ("long",         8, 8000),
    ("large_batch",256, 1000),
    ("ultra_long",   2,32000),
]


def measure(fn, warmup: int, iters: int) -> tuple[float, float, float, float, float, float]:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    arr = np.array(ts)
    return (float(np.median(arr)), float(np.quantile(arr, 0.95)),
            float(np.quantile(arr, 0.99)),
            float(arr.min()), float(arr.max()), float(arr.mean()))


def gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
        ).decode().strip().split("\n")[0]
        return out
    except Exception:
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
    run_dir = args.out_dir / ts
    run_dir.mkdir(exist_ok=True)

    rows = []
    rng = random.Random(args.seed)
    for name, B, T in SCENARIOS:
        seqs = [''.join(rng.choices("ACGT", k=T)) for _ in range(B)]

        # cudf.str.character_tokenize
        def char_fn():
            _ = cudf.Series(seqs).str.character_tokenize().count()
        p50, p95, p99, mn, mx, mean = measure(char_fn, args.warmup, args.iters)
        rows.append(dict(
            method="cudf_character_tokenize",
            model="__cudf_baseline__",
            scenario=name,
            batch_size=B, seq_len=T,
            tokens_per_iter=B*T,
            phase="encode",
            wall_ms=mean, p50_ms=p50, p95_ms=p95, p99_ms=p99,
            min_ms=mn, max_ms=mx,
            tokens_per_sec=B*T / (p50/1000.0),
            seqs_per_sec=B / (p50/1000.0),
            bytes_h2d=B*T,
            h2d_gbps=0.0,
            peak_memory_mb=0.0,
            energy_j=0.0,
            trials=args.iters, warmup=args.warmup,
            notes="RAPIDS cudf.str.character_tokenize (in apptainer)",
        ))

        # cudf.str.ngrams_tokenize n=6
        def ngram_fn():
            _ = cudf.Series(seqs).str.ngrams_tokenize(n=6, separator="-").count()
        p50, p95, p99, mn, mx, mean = measure(ngram_fn, args.warmup, args.iters)
        rows.append(dict(
            method="cudf_ngrams_tokenize_k6",
            model="__cudf_baseline__",
            scenario=name,
            batch_size=B, seq_len=T,
            tokens_per_iter=B*T,
            phase="encode",
            wall_ms=mean, p50_ms=p50, p95_ms=p95, p99_ms=p99,
            min_ms=mn, max_ms=mx,
            tokens_per_sec=B*T / (p50/1000.0),
            seqs_per_sec=B / (p50/1000.0),
            bytes_h2d=B*T,
            h2d_gbps=0.0,
            peak_memory_mb=0.0,
            energy_j=0.0,
            trials=args.iters, warmup=args.warmup,
            notes="RAPIDS cudf.str.ngrams_tokenize n=6 (in apptainer)",
        ))
        print(f"  {name}: char={rows[-2]['tokens_per_sec']/1e6:.1f} M tok/s, "
              f"ngram={rows[-1]['tokens_per_sec']/1e6:.1f} M tok/s")

    # Emit summary CSV
    cols = list(rows[0].keys())
    (run_dir / "bench_summary.csv").write_text(
        ",".join(cols) + "\n" +
        "\n".join(",".join(str(r[c]) for c in cols) for r in rows) + "\n"
    )
    # Full JSON
    (run_dir / "bench_full.json").write_text(json.dumps(rows, indent=2))
    # Meta
    meta = {
        "timestamp": ts,
        "host": socket.gethostname(),
        "gpu": gpu_name(),
        "cudf_version": cudf.__version__,
        "container": os.environ.get("APPTAINER_NAME", "rapids_26.04-cuda13-py3.12"),
        "scenarios": SCENARIOS,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nWrote {len(rows)} rows to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
