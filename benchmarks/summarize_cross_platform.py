#!/usr/bin/env python3
"""Cross-platform summary of the realistic-bench output.

Reads bench.csv files from one or more hosts (typically GB10 / H200 /
A100 / V100) and emits a single side-by-side table per (model, scenario,
chunk, method). Intended for the publication's Table-3 / Figure-3
panels.

Usage:
    python3 benchmarks/summarize_cross_platform.py \
        --csv name=h200,path=results_hpc/realistic_h200/*/bench.csv \
        --csv name=a100,path=results_hpc/realistic_a100/*/bench.csv \
        --csv name=v100,path=results_hpc/realistic_v100/*/bench.csv

Multiple --csv flags accumulate; the first is taken as the reference for
column ordering. Missing cells on a host print as "—".
"""
from __future__ import annotations
import argparse, csv, glob, sys
from collections import defaultdict
from pathlib import Path


def parse_csv_arg(s: str) -> tuple[str, Path]:
    parts = dict(p.split("=", 1) for p in s.split(","))
    name = parts.get("name")
    path = parts.get("path")
    if not (name and path):
        sys.exit(f"--csv must be name=NAME,path=PATH (got {s!r})")
    matches = sorted(glob.glob(path))
    if not matches:
        sys.exit(f"--csv path matched nothing: {path}")
    return name, Path(matches[-1])


def load(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ("p50_ms", "p25_ms", "p75_ms", "min_ms", "max_ms",
                      "mean_ms", "seqs_per_s", "bases_per_s"):
                if r.get(k):
                    r[k] = float(r[k])
            for k in ("chunk", "n_reads", "total_bases"):
                if r.get(k):
                    r[k] = int(r[k])
            rows.append(r)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="append", required=True,
                    help="Host CSV spec: name=NAME,path=PATH (glob)")
    ap.add_argument("--out", type=Path, default=None,
                    help="Optional output file (default stdout).")
    args = ap.parse_args()

    hosts: list[tuple[str, Path]] = [parse_csv_arg(s) for s in args.csv]
    print(f"Loading {len(hosts)} hosts: {[h[0] for h in hosts]}", file=sys.stderr)

    # key = (model, scenario, chunk, method) -> {host: p50_ms}
    table: dict[tuple, dict[str, float]] = defaultdict(dict)
    speedup_vs_hf: dict[tuple, dict[str, float]] = defaultdict(dict)

    for host, path in hosts:
        rows = load(path)
        print(f"  {host}: {len(rows)} rows from {path}", file=sys.stderr)
        # Find HF baseline for each (model, scenario, chunk) to compute speedup.
        hf_by_key: dict[tuple, float] = {}
        for r in rows:
            if r["method"] == "hf_native":
                hf_by_key[(r["model"], r["scenario"], r["chunk"])] = r["p50_ms"]
        for r in rows:
            key = (r["model"], r["scenario"], r["chunk"], r["method"])
            table[key][host] = r["p50_ms"]
            hf = hf_by_key.get((r["model"], r["scenario"], r["chunk"]))
            if hf and hf > 0:
                speedup_vs_hf[key][host] = hf / r["p50_ms"]

    out = sys.stdout if args.out is None else open(args.out, "w")
    try:
        host_names = [h for h, _ in hosts]

        # Table 1: p50_ms per (model, scenario, chunk, method) × host
        out.write("=" * 120 + "\n")
        out.write("Cross-platform p50 wall-clock (ms) — lower is better\n")
        out.write("=" * 120 + "\n")
        hdr = f"{'model':<22}{'scenario':<18}{'chunk':>6}{'method':<22}"
        for h in host_names:
            hdr += f"{h:>12}"
        out.write(hdr + "\n")
        for key in sorted(table.keys()):
            model, scenario, chunk, method = key
            row = f"{model:<22}{scenario:<18}{chunk:>6}{method:<22}"
            for h in host_names:
                v = table[key].get(h)
                row += f"{v:>12.2f}" if v is not None else f"{'—':>12}"
            out.write(row + "\n")

        # Table 2: speedup vs hf_native per non-HF method × host
        out.write("\n" + "=" * 120 + "\n")
        out.write("Cross-platform speedup vs hf_native (higher is better)\n")
        out.write("=" * 120 + "\n")
        hdr = f"{'model':<22}{'scenario':<18}{'chunk':>6}{'method':<22}"
        for h in host_names:
            hdr += f"{h:>12}"
        out.write(hdr + "\n")
        for key in sorted(speedup_vs_hf.keys()):
            model, scenario, chunk, method = key
            if method == "hf_native":
                continue
            row = f"{model:<22}{scenario:<18}{chunk:>6}{method:<22}"
            for h in host_names:
                v = speedup_vs_hf[key].get(h)
                row += f"{v:>11.2f}x" if v is not None else f"{'—':>12}"
            out.write(row + "\n")

        # Summary: median speedup per (method, host).
        out.write("\n" + "=" * 80 + "\n")
        out.write("Headline: median speedup vs hf_native, per host\n")
        out.write("=" * 80 + "\n")
        by_method_host: dict[tuple[str, str], list[float]] = defaultdict(list)
        for key, hosts_map in speedup_vs_hf.items():
            method = key[3]
            for h, v in hosts_map.items():
                by_method_host[(method, h)].append(v)
        methods = sorted({k[0] for k in by_method_host.keys()})
        out.write(f"{'method':<22}")
        for h in host_names:
            out.write(f"{h:>12}")
        out.write("\n")
        for m in methods:
            if m == "hf_native":
                continue
            row = f"{m:<22}"
            for h in host_names:
                vals = by_method_host.get((m, h))
                if vals:
                    vals_s = sorted(vals)
                    median = vals_s[len(vals_s) // 2]
                    row += f"{median:>11.2f}x"
                else:
                    row += f"{'—':>12}"
            out.write(row + "\n")

    finally:
        if out is not sys.stdout:
            out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
