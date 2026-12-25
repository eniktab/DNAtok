#!/usr/bin/env python3
"""RR-WARMUP: Cache warm-up curve for the Cached LMM encoder.

For each (model, warmup_size_mbp), warm a fresh Cached LMM cache with
that many Mbp of chr21 warmup data (sequential tiled, 50% overlap),
then measure encode throughput on a fixed 200-sequence chr21 validation
corpus.

Output: figure3_panel_d_warmup.csv-compatible rows.
"""

from __future__ import annotations

import argparse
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
    if not p.exists():
        raise FileNotFoundError(p)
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
    ap.add_argument("--warmup-mbp", type=int, nargs="+",
                    default=[1, 5, 10, 20, 50, 100, 200])
    ap.add_argument("--validation-n", type=int, default=200)
    ap.add_argument("--validation-window-bp", type=int, default=4096)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    from dnatok_lmm_bpe import CachedLMMBPE

    chrom = load_chrom("chr21")
    n_total = len(chrom)
    print(f"chr21: {n_total:,} bp", flush=True)

    rng = random.Random(42)
    # validation windows from a held-out 5 Mbp tail to avoid overlap with warmup
    if n_total < 5_000_000 + args.validation_window_bp * args.validation_n:
        validation_start = n_total - 5_000_000
    else:
        validation_start = n_total - 5_000_000
    val_region = chrom[validation_start:]
    upper = max(1, len(val_region) - args.validation_window_bp - 1)
    val_seqs = [val_region[rng.randrange(0, upper):][:args.validation_window_bp]
                for _ in range(args.validation_n)]
    print(f"validation: {args.validation_n} windows × {args.validation_window_bp} bp", flush=True)

    results = []
    for model_id in args.models:
        print(f"\n=== {model_id} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        for w_mbp in args.warmup_mbp:
            warmup_bp = min(w_mbp * 1_000_000, validation_start)
            print(f"  warmup={w_mbp} Mbp ...", end=" ", flush=True)

            # Fresh encoder
            vocab = tok.get_vocab()
            max_tok_len = max(len(s) for s in vocab if not (s.startswith("[") and s.endswith("]")))
            enc = CachedLMMBPE(hf_tok=tok, K=6 * max_tok_len, safety=max_tok_len)

            # Sequential tiled warmup, 50% overlap
            tile = 4096
            stride = tile // 2
            t_warm = time.perf_counter()
            for i in range(0, warmup_bp - tile, stride):
                enc.encode_one(chrom[i:i + tile])
            t_warm = time.perf_counter() - t_warm

            # Measure throughput vs HF
            t_dnatok = 0.0
            t_hf = 0.0
            bp_total = 0
            n_match = 0
            for seq in val_seqs:
                bp_total += len(seq)
                t0 = time.perf_counter()
                out_dn = enc.encode_one(seq)
                t_dnatok += time.perf_counter() - t0
                t0 = time.perf_counter()
                out_hf = tok.encode(seq, add_special_tokens=False)
                t_hf += time.perf_counter() - t0
                if list(out_dn) == list(out_hf):
                    n_match += 1

            speedup = t_hf / t_dnatok if t_dnatok > 0 else float("inf")
            mbp_per_s = (bp_total / 1e6) / t_dnatok if t_dnatok > 0 else 0.0
            row = {
                "model": model_id,
                "warmup_mbp": w_mbp,
                "warmup_time_s": round(t_warm, 2),
                "validation_n": args.validation_n,
                "throughput_mbp_per_s": round(mbp_per_s, 4),
                "speedup": round(speedup, 4),
                "identity_rate": n_match / args.validation_n,
                "cache_size_at_end": len(enc.cache),
            }
            results.append(row)
            print(f"speedup={speedup:.2f}× id={n_match}/{args.validation_n} cache={len(enc.cache)}", flush=True)

    out_json = args.out_dir / "warmup_sweep.json"
    out_json.write_text(json.dumps({"cells": results}, indent=2))
    out_csv = args.out_dir / "warmup_sweep.csv"
    import csv
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"\nWrote {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()
