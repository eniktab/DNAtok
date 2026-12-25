#!/usr/bin/env python3
"""RR-MULTITHREAD: HF Rust BPE throughput at RAYON_NUM_THREADS={1,2,4,8}.

Provides the multi-thread HF baseline for the paper's "speedup vs N-thread HF"
claim. The Cached LMM is single-thread CPU; we want to show it beats even
8-thread HF on long-sequence regimes.

Output: figure_supp_multithread.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import subprocess
import time
from pathlib import Path

# Note: RAYON_NUM_THREADS must be set BEFORE transformers/tokenizers import.
# So we run each thread-count as a fresh subprocess.

ROOT = Path(__file__).resolve().parents[1]


SINGLE_RUN_PY = """
import os, sys, time, random, json
sys.path.insert(0, "{ROOT}/src")
import dnatok_compat  # noqa
from transformers import AutoTokenizer
from pathlib import Path

ROOT = Path("{ROOT}")
N = {N}
WIN = {WIN}

def load_chrom(name):
    p = ROOT / "bio_examples" / "_data" / f"{{name}}.fa"
    parts = []
    with p.open() as f:
        for line in f:
            if not line.startswith(">"):
                parts.append(line.strip())
    return "".join(parts).upper()

chrom = load_chrom("chr21")
rng = random.Random(42)
upper = max(1, len(chrom) - WIN - 1)
seqs = [chrom[rng.randrange(0, upper):][:WIN] for _ in range(N)]

tok = AutoTokenizer.from_pretrained("{MODEL}", trust_remote_code=True)

# Use encode_batch for multi-thread benefit (Rust side)
t0 = time.perf_counter()
out = tok(seqs, add_special_tokens=False)["input_ids"]
t = time.perf_counter() - t0
bp = sum(len(s) for s in seqs)
print(json.dumps({{
    "model": "{MODEL}",
    "threads": int(os.environ.get("RAYON_NUM_THREADS", -1)),
    "n_seqs": N,
    "window_bp": WIN,
    "total_s": round(t, 4),
    "throughput_mbp_per_s": round((bp / 1e6) / t, 4),
    "throughput_seq_per_s": round(N / t, 4),
}}))
"""


def run_one(model: str, threads: int, n: int, win: int) -> dict:
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = str(threads)
    env["TOKENIZERS_PARALLELISM"] = "true"
    py = SINGLE_RUN_PY.format(ROOT=ROOT, MODEL=model, N=n, WIN=win)
    r = subprocess.run([sys.executable, "-c", py], env=env,
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        return {"model": model, "threads": threads, "n_seqs": n, "window_bp": win,
                "error": r.stderr.strip().splitlines()[-1] if r.stderr else "(no output)"}
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[
        "zhihan1996/DNABERT-2-117M",
        "AIRI-Institute/gena-lm-bert-base-t2t",
    ])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--window-bp", type=int, default=4096)
    ap.add_argument("--n-seqs", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for model_id in args.models:
        for t in args.threads:
            print(f"  {model_id}  RAYON_NUM_THREADS={t} ...", flush=True)
            r = run_one(model_id, t, args.n_seqs, args.window_bp)
            print(f"    {r}", flush=True)
            results.append(r)

    out_json = args.out_dir / "multithread_hf.json"
    out_json.write_text(json.dumps({"cells": results}, indent=2))
    out_csv = args.out_dir / "multithread_hf.csv"
    if results and "error" not in results[0]:
        with out_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)
    print(f"\nWrote {out_json}", flush=True)


if __name__ == "__main__":
    main()


import json  # imported here to keep the SINGLE_RUN_PY template clean
