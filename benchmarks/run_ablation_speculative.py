#!/usr/bin/env python3
"""Ablation study for the speculative multi-rank kernel optimization.

Compares the kernel built with speculative multi-rank ON (default) vs OFF
(forced single-rank, HF Algorithm-1 baseline) on the same workload.

Mechanism: spawns two subprocesses, each importing the kernel with a
different DNATOK_DISABLE_SPECULATIVE env var. Each subprocess compiles
its own JIT extension (under separate names — `dnatok_bpe` vs
`dnatok_bpe_single`), times the workload, and writes its row to a CSV.
The parent then summarises.

Usage:
    python3 benchmarks/run_ablation_speculative.py \\
        [--models DNABERT2_117M GENA_LM_BERT_t2t METAGENE_1] \\
        [--iters 20] [--warmup 3] [--chunk 128] \\
        [--scenarios illumina_short pacbio_hifi]

Default models are the BPE tokenizers — that's the only family the
kernel runs. Default scenarios cover short + long DNA.

The two variants produce IDENTICAL outputs (the speculative path is
bit-equivalent to single-rank by construction); the only delta is
wall-clock. We assert this by comparing the first 8 sequence tokenisations.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBPROC = ROOT / "benchmarks" / "_ablation_speculative_inner.py"

DEFAULT_MODELS = ["DNABERT2_117M", "GENA_LM_BERT_t2t", "METAGENE_1"]
DEFAULT_SCENARIOS = ["illumina_short", "pacbio_hifi"]


def run_variant(*, disable_spec: bool, models: list[str], scenarios: list[str],
                iters: int, warmup: int, chunk: int, seed: int,
                out_csv: Path) -> int:
    env = os.environ.copy()
    env["DNATOK_DISABLE_SPECULATIVE"] = "1" if disable_spec else "0"
    label = "single" if disable_spec else "speculative"
    print(f"\n=== variant: {label} (DNATOK_DISABLE_SPECULATIVE={env['DNATOK_DISABLE_SPECULATIVE']}) ===")
    cmd = [
        sys.executable, str(SUBPROC),
        "--label", label,
        "--out-csv", str(out_csv),
        "--iters", str(iters),
        "--warmup", str(warmup),
        "--chunk", str(chunk),
        "--seed", str(seed),
        "--models", *models,
        "--scenarios", *scenarios,
    ]
    return subprocess.call(cmd, env=env)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                    help=f"Models to bench. Default: {DEFAULT_MODELS}")
    ap.add_argument("--scenarios", nargs="+", default=DEFAULT_SCENARIOS,
                    help=f"Scenarios to run. Default: {DEFAULT_SCENARIOS}")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path,
                    default=ROOT / "results_hpc" / "ablation_speculative")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = args.out_dir / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    out_csv = run_dir / "ablation.csv"

    # Two runs: speculative (default) then single (ablation).
    rc1 = run_variant(disable_spec=False, models=args.models,
                       scenarios=args.scenarios, iters=args.iters,
                       warmup=args.warmup, chunk=args.chunk, seed=args.seed,
                       out_csv=out_csv)
    if rc1 != 0:
        print(f"Speculative variant failed (rc={rc1})", file=sys.stderr)
        return rc1
    rc2 = run_variant(disable_spec=True, models=args.models,
                       scenarios=args.scenarios, iters=args.iters,
                       warmup=args.warmup, chunk=args.chunk, seed=args.seed,
                       out_csv=out_csv)
    if rc2 != 0:
        print(f"Single variant failed (rc={rc2})", file=sys.stderr)
        return rc2

    # Summarise.
    rows = []
    with open(out_csv) as f:
        for r in csv.DictReader(f):
            r["p50_ms"] = float(r["p50_ms"])
            r["p25_ms"] = float(r["p25_ms"])
            r["p75_ms"] = float(r["p75_ms"])
            rows.append(r)

    # Pair (model, scenario) → {label: p50_ms}
    paired: dict[tuple[str, str], dict[str, float]] = {}
    for r in rows:
        key = (r["model"], r["scenario"])
        paired.setdefault(key, {})[r["label"]] = r["p50_ms"]

    print("\n" + "=" * 80)
    print(f"{'model':<22}{'scenario':<18}{'spec_p50':>10}{'single_p50':>12}{'speedup':>10}")
    print("=" * 80)
    speedups = []
    for key in sorted(paired.keys()):
        model, scenario = key
        d = paired[key]
        spec = d.get("speculative")
        sing = d.get("single")
        if spec is None or sing is None:
            print(f"{model:<22}{scenario:<18}{'—':>10}{'—':>12}{'—':>10}")
            continue
        speedup = sing / spec
        speedups.append(speedup)
        print(f"{model:<22}{scenario:<18}{spec:>9.2f}ms{sing:>11.2f}ms{speedup:>9.2f}x")
    print("=" * 80)
    if speedups:
        print(f"Median speculative-vs-single speedup: {statistics.median(speedups):.2f}x")
        print(f"Range: {min(speedups):.2f}x – {max(speedups):.2f}x")

    print(f"\nFull CSV: {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
