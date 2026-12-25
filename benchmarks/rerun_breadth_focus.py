#!/usr/bin/env python3
"""RR-BREADTH: Cache breadth-focus tradeoff (Fig 3e).

Sweep warmup-policy variants and evaluate on the warm-up chromosome
vs a held-out chromosome:

  Policies tested:
    P1 — focused:   100 Mbp from chr21 only
    P2 — broad:     25 Mbp each from chr21+chr1+chr17+chr22 (100 Mbp total)
    P3 — wide:      15 Mbp each from chr21+chr17+chr19+chr22+chr1+chrX+chrY (105 Mbp total)
    P4 — minimal:   10 Mbp from chr21 only (baseline)

For each (model × policy) we measure:
  - speedup on warmup-chrom (chr21, validation slice)
  - speedup on held-out chrom (chrX)

Output: figure3_panel_e_breadth.csv-compatible rows.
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

POLICIES = {
    "focused":   [("chr21", 100)],
    "broad":     [("chr21", 25), ("chr1", 25), ("chr17", 25), ("chr22", 25)],
    "wide":      [("chr21", 15), ("chr17", 15), ("chr19", 15), ("chr22", 15),
                  ("chr1", 15), ("chrX", 15), ("chrY", 15)],
    "minimal":   [("chr21", 10)],
}


def load_chrom(name: str) -> str:
    p = ROOT / "bio_examples" / "_data" / f"{name}.fa"
    parts = []
    with p.open() as f:
        for line in f:
            if not line.startswith(">"):
                parts.append(line.strip())
    return "".join(parts).upper()


def warmup_cache(enc, policy_spec, chrom_cache):
    tile = 4096
    stride = tile // 2
    for chrom_name, mbp in policy_spec:
        seq = chrom_cache[chrom_name]
        n_bp = min(mbp * 1_000_000, len(seq))
        for i in range(0, n_bp - tile, stride):
            enc.encode_one(seq[i:i + tile])


def measure_on(enc, tok, eval_chrom_seq, n=200, win=4096, seed=0):
    rng = random.Random(seed)
    upper = max(1, len(eval_chrom_seq) - win - 1)
    seqs = [eval_chrom_seq[rng.randrange(0, upper):][:win] for _ in range(n)]
    t_dn = 0.0
    t_hf = 0.0
    n_match = 0
    for s in seqs:
        t0 = time.perf_counter()
        out_dn = enc.encode_one(s)
        t_dn += time.perf_counter() - t0
        t0 = time.perf_counter()
        out_hf = tok.encode(s, add_special_tokens=False)
        t_hf += time.perf_counter() - t0
        if list(out_dn) == list(out_hf):
            n_match += 1
    speedup = t_hf / t_dn if t_dn > 0 else float("inf")
    return speedup, n_match / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[
        "zhihan1996/DNABERT-2-117M",
        "AIRI-Institute/gena-lm-bert-base-t2t",
    ])
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    from dnatok_lmm_bpe import CachedLMMBPE

    print("Loading chromosomes ...", flush=True)
    chrom_cache = {c: load_chrom(c) for c in ["chr21", "chr1", "chr17", "chr19", "chr22", "chrX", "chrY"]}

    results = []
    for model_id in args.models:
        print(f"\n=== {model_id} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        vocab = tok.get_vocab()
        max_tok_len = max(len(s) for s in vocab if not (s.startswith("[") and s.endswith("]")))

        for policy_name, spec in POLICIES.items():
            print(f"  policy={policy_name} (chr21 + {len(spec)-1} others) ...", flush=True)
            enc = CachedLMMBPE(hf_tok=tok, K=6 * max_tok_len, safety=max_tok_len)
            warmup_cache(enc, spec, chrom_cache)

            # Evaluate on warmup chr (chr21) AND on held-out (chrX for focused; chr19 for broad/wide)
            warmup_eval_chr = "chr21"
            held_out_chr = "chrX" if "chrX" not in [c for c, _ in spec] else "chrY"

            spd_warm, id_warm = measure_on(enc, tok, chrom_cache[warmup_eval_chr], seed=1)
            spd_held, id_held = measure_on(enc, tok, chrom_cache[held_out_chr], seed=2)

            row = {
                "model": model_id,
                "policy": policy_name,
                "warmup_chrom": warmup_eval_chr,
                "held_out_chrom": held_out_chr,
                "speedup_warmup_chrom": round(spd_warm, 4),
                "speedup_held_out_chrom": round(spd_held, 4),
                "identity_warmup": id_warm,
                "identity_held_out": id_held,
                "cache_size_at_end": len(enc.cache),
            }
            results.append(row)
            print(f"    warmup_spd={spd_warm:.2f}×  held_spd={spd_held:.2f}×  cache={len(enc.cache)}", flush=True)

    out_json = args.out_dir / "breadth_focus.json"
    out_json.write_text(json.dumps({"cells": results}, indent=2))
    out_csv = args.out_dir / "breadth_focus.csv"
    import csv
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"\nWrote {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()
