#!/usr/bin/env python3
"""Post-process the realistic-bench output into a publication table.

Reads results_hpc/realistic/<latest>/bench.csv and emits:
  - A wide table per (model, scenario, chunk) of HF / DNATok p50 / speedup.
  - A summary table per (class, scenario) with median speedup.
  - Throughput in seqs/sec and Mbase/sec.

Run after `benchmarks/run_realistic_benchmark.py` completes.
"""
from __future__ import annotations
import argparse, csv, glob, os, sys
from collections import defaultdict
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def find_latest(root: Path) -> Path:
    candidates = sorted(root.glob("*/bench.csv"))
    if not candidates:
        raise FileNotFoundError(f"No bench.csv under {root}/*/")
    return candidates[-1]


def load(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ("p50_ms", "p25_ms", "p75_ms", "min_ms", "max_ms",
                       "mean_ms", "seqs_per_s", "bases_per_s"):
                r[k] = float(r[k])
            for k in ("chunk", "n_reads", "total_bases"):
                r[k] = int(r[k])
            rows.append(r)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-csv", type=Path, default=None,
                    help="Path to bench.csv (default: latest under results_hpc/realistic/).")
    args = ap.parse_args()

    csv_path = args.bench_csv or find_latest(ROOT / "results_hpc" / "realistic")
    print(f"Reading {csv_path}\n")
    rows = load(csv_path)

    # Per-(model, scenario, chunk) table.
    print("=" * 100)
    print("Per-cell wall-clock and throughput")
    print("=" * 100)
    by_key: dict[tuple[str, str, int], dict[str, dict]] = defaultdict(dict)
    for r in rows:
        key = (r["model"], r["scenario"], r["chunk"])
        by_key[key][r["method"]] = r
    print(f"  {'model':<25}{'scenario':<18}{'chunk':>6}{'HF_p50':>10}"
          f"{'DNAtok_p50':>12}{'speedup':>10}{'Mbase/s':>10}")
    for key in sorted(by_key.keys()):
        model, scenario, chunk = key
        cell = by_key[key]
        if "hf_native" not in cell or "dnatok" not in cell:
            continue
        hf, bk = cell["hf_native"], cell["dnatok"]
        speedup = hf["p50_ms"] / bk["p50_ms"]
        mbase = bk["bases_per_s"] / 1e6
        print(f"  {model:<25}{scenario:<18}{chunk:>6}"
              f"{hf['p50_ms']:>8.2f}ms{bk['p50_ms']:>10.2f}ms"
              f"{speedup:>8.2f}x{mbase:>9.2f}")

    # Aggregate by (class, scenario).
    print("\n" + "=" * 100)
    print("Median speedup per model-class × scenario (over chunks)")
    print("=" * 100)
    agg: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        if r["method"] != "dnatok":
            continue
        key = (r["model"], r["scenario"], r["chunk"])
        hf_cell = by_key[key].get("hf_native")
        if hf_cell is None:
            continue
        speedup = hf_cell["p50_ms"] / r["p50_ms"]
        agg[(r["model_class"], r["scenario"])].append(speedup)
    print(f"  {'class':<12}{'scenario':<20}{'n':>4}{'p25':>9}{'p50':>9}{'p75':>9}{'min':>9}{'max':>9}")
    for (cls, scn), ss in sorted(agg.items()):
        ss_sorted = sorted(ss)
        n = len(ss)
        p25 = ss_sorted[max(0, n // 4)]
        p50 = ss_sorted[n // 2]
        p75 = ss_sorted[min(n - 1, (3 * n) // 4)]
        print(f"  {cls:<12}{scn:<20}{n:>4}"
              f"{p25:>7.2f}x{p50:>7.2f}x{p75:>7.2f}x"
              f"{ss_sorted[0]:>7.2f}x{ss_sorted[-1]:>7.2f}x")

    # Per-class headline median across all scenarios.
    print("\n" + "=" * 100)
    print("Headline: median speedup per class across ALL scenarios")
    print("=" * 100)
    cls_all: dict[str, list[float]] = defaultdict(list)
    for (cls, scn), ss in agg.items():
        cls_all[cls].extend(ss)
    for cls, ss in sorted(cls_all.items()):
        ss_sorted = sorted(ss)
        n = len(ss)
        print(f"  {cls:<12} n={n}  p25={ss_sorted[n//4]:.2f}x  "
              f"p50={ss_sorted[n//2]:.2f}x  p75={ss_sorted[(3*n)//4]:.2f}x  "
              f"min={ss_sorted[0]:.2f}x  max={ss_sorted[-1]:.2f}x")

    return 0


if __name__ == "__main__":
    sys.exit(main())
