#!/usr/bin/env python3
"""RR-PERCHROM: per-chromosome SPEEDUP for Fig 4d.

For each (model × chromosome × window size), measure the Cached LMM
encoder's throughput vs HF Rust BPE. The encoder is warmed up once on
chr21 (the canonical warmup), then evaluated on each chromosome's
validation slice.

Differs from RR4a (meticulous_validation) which only measures IDENTITY.

Output: figure4_panel_d.csv with columns
  model, chrom, window_bp, n_seqs, identity_rate, throughput_mbp_per_s, speedup_vs_hf
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import dnatok_compat  # noqa: F401, E402


def load_chrom(name: str) -> str:
    p = ROOT / "bio_examples" / "_data" / f"{name}.fa"
    parts = []
    with p.open() as f:
        for line in f:
            if not line.startswith(">"):
                parts.append(line.strip())
    return "".join(parts).upper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[
        "zhihan1996/DNABERT-2-117M",
        "AIRI-Institute/gena-lm-bert-base-t2t",
    ])
    ap.add_argument("--chromosomes", nargs="+",
                    default=["chr21", "chr17", "chr19", "chr22", "chr1", "chrX", "chrY"])
    ap.add_argument("--window-bp", type=int, nargs="+",
                    default=[1024, 4096, 8192, 16384])
    ap.add_argument("--n-seqs-per-cell", type=int, default=100)
    ap.add_argument("--warmup-mbp", type=int, default=10)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    from dnatok_lmm_bpe import CachedLMMBPE

    print("Loading chromosomes ...", flush=True)
    chrom_cache = {c: load_chrom(c) for c in args.chromosomes}

    results = []
    for model_id in args.models:
        print(f"\n=== {model_id} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        vocab = tok.get_vocab()
        max_tok_len = max(len(s) for s in vocab if not (s.startswith("[") and s.endswith("]")))

        enc = CachedLMMBPE(hf_tok=tok, K=6 * max_tok_len, safety=max_tok_len)

        # Warmup on chr21 (canonical)
        warmup_seq = chrom_cache["chr21"][:args.warmup_mbp * 1_000_000]
        tile = 4096
        stride = tile // 2
        print(f"  warming up on chr21 ({args.warmup_mbp} Mbp) ...", flush=True)
        for i in range(0, len(warmup_seq) - tile, stride):
            enc.encode_one(warmup_seq[i:i + tile])
        print(f"  cache_after_warmup = {len(enc.cache)}", flush=True)

        # Evaluate per (chrom × window)
        rng = random.Random(7)
        for chrom in args.chromosomes:
            chrom_seq = chrom_cache[chrom]
            # Reserve a held-out region for evaluation (skip first 50 Mbp on chr21 since warmup hit those)
            if chrom == "chr21":
                eval_seq = chrom_seq[50_000_000:]
            else:
                eval_seq = chrom_seq
            for win in args.window_bp:
                upper = max(1, len(eval_seq) - win - 1)
                if upper < 1:
                    print(f"  skip {chrom} {win}bp (too short)", flush=True)
                    continue
                seqs = [eval_seq[rng.randrange(0, upper):][:win]
                        for _ in range(args.n_seqs_per_cell)]

                t_dn = 0.0
                t_hf = 0.0
                bp_total = 0
                n_match = 0
                for s in seqs:
                    bp_total += len(s)
                    t0 = time.perf_counter()
                    out_dn = enc.encode_one(s)
                    t_dn += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    out_hf = tok.encode(s, add_special_tokens=False)
                    t_hf += time.perf_counter() - t0
                    if list(out_dn) == list(out_hf):
                        n_match += 1

                speedup = t_hf / t_dn if t_dn > 0 else float("inf")
                mbp_per_s = (bp_total / 1e6) / t_dn if t_dn > 0 else 0.0
                row = {
                    "model": model_id,
                    "chrom": chrom,
                    "window_bp": win,
                    "n_seqs": args.n_seqs_per_cell,
                    "identity_rate": n_match / args.n_seqs_per_cell,
                    "throughput_mbp_per_s": round(mbp_per_s, 4),
                    "speedup_vs_hf": round(speedup, 4),
                }
                results.append(row)
                print(f"  {chrom:>5s} win={win:>6d} bp  spd={speedup:.2f}×  id={n_match}/{args.n_seqs_per_cell}",
                      flush=True)

    out_json = args.out_dir / "per_chromosome.json"
    out_json.write_text(json.dumps({"cells": results}, indent=2))
    out_csv = args.out_dir / "per_chromosome.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"\nWrote {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()
