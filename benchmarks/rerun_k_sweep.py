#!/usr/bin/env python3
"""RR7: Cached LMM K-hyperparameter sweep.

For each (model, K) combination, build a Cached LMM with the given
lookahead-window K and the default safety = max_vocab_token_len,
encode a fixed validation corpus (chr21, n=200 random 4-kbp windows),
verify bit-identity against the Hugging Face Rust tokeniser, and
measure encode speed.

Output: one JSON per (model, K), plus a summary CSV with columns
{model, K, safety, n_sequences, identity_rate, speedup_vs_hf,
encode_ms_per_seq_dnatok, encode_ms_per_seq_hf, cache_size_at_end}.

The K = 2*max_vocab_token_len + 2 threshold is annotated by the
plotter; this runner just measures.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

# MUST come before any transitive `from transformers import ...`
# (HF hub 1.x version shim on Gadi NGC venv)
import dnatok_compat  # noqa: F401, E402

import numpy as np  # noqa: E402

# Primary corpus location (bio_examples/_data) with legacy fallback.
CHROM_PATH = ROOT / "bio_examples" / "_data" / "chr21.fa"
_LEGACY_CHROM_PATH = ROOT / "experiments" / "bpe_acceleration" / "corpus" / "chr21.fa"
if not CHROM_PATH.exists() and _LEGACY_CHROM_PATH.exists():
    CHROM_PATH = _LEGACY_CHROM_PATH


@dataclass
class KCell:
    model: str
    K: int
    safety: int
    max_vocab_token_len: int
    n_sequences: int
    identity_matches: int
    identity_rate: float
    encode_ms_per_seq_dnatok: float
    encode_ms_per_seq_hf: float
    speedup_vs_hf: float
    cache_size_at_end: int


def load_chr21_sequence() -> str:
    if not CHROM_PATH.exists():
        raise FileNotFoundError(
            f"chr21 corpus not at {CHROM_PATH}. "
            f"Run experiments/bpe_acceleration/src/download_corpus.py first."
        )
    seq_parts = []
    with CHROM_PATH.open() as fh:
        for line in fh:
            if line.startswith(">"):
                continue
            seq_parts.append(line.strip())
    return "".join(seq_parts).upper()


def sample_windows(chrom: str, n: int, window_bp: int, rng: random.Random) -> list[str]:
    out = []
    upper = len(chrom) - window_bp - 1
    for _ in range(n):
        start = rng.randrange(0, upper)
        out.append(chrom[start : start + window_bp])
    return out


def run_one_k(
    model_id: str,
    K: int,
    sequences: list[str],
    hf_tokenizer,
    max_vocab_token_len: int,
) -> KCell:
    """Build a Cached LMM with the given K and measure identity + speed."""
    from dnatok_lmm_bpe import CachedLMMBPE

    safety = max_vocab_token_len
    lmm = CachedLMMBPE(
        hf_tok=hf_tokenizer,
        K=K,
        safety=safety,
    )

    matches = 0
    t_dnatok = 0.0
    t_hf = 0.0

    for seq in sequences:
        t0 = time.perf_counter()
        dnatok_ids = lmm.encode_one(seq)
        t_dnatok += time.perf_counter() - t0

        t0 = time.perf_counter()
        hf_ids = hf_tokenizer.encode(seq, add_special_tokens=False)
        t_hf += time.perf_counter() - t0

        if dnatok_ids == hf_ids:
            matches += 1

    n = len(sequences)
    return KCell(
        model=model_id,
        K=K,
        safety=safety,
        max_vocab_token_len=max_vocab_token_len,
        n_sequences=n,
        identity_matches=matches,
        identity_rate=matches / n,
        encode_ms_per_seq_dnatok=1000.0 * t_dnatok / n,
        encode_ms_per_seq_hf=1000.0 * t_hf / n,
        speedup_vs_hf=t_hf / t_dnatok if t_dnatok > 0 else float("inf"),
        cache_size_at_end=len(lmm.cache),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--k-values", type=int, nargs="+", required=True)
    ap.add_argument("--safety-policy", default="max_vocab_token_len")
    ap.add_argument("--n-sequences", type=int, default=200)
    ap.add_argument("--window-bp", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    chrom = load_chr21_sequence()
    rng = random.Random(args.seed)
    sequences = sample_windows(chrom, args.n_sequences, args.window_bp, rng)

    from transformers import AutoTokenizer

    all_cells: list[KCell] = []

    for model_id in args.models:
        print(f"[RR7] Loading {model_id} ...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        max_vocab_token_len = max(len(t) for t in tok.get_vocab().keys())
        print(f"       max_vocab_token_len = {max_vocab_token_len}")

        for K in args.k_values:
            if K <= max_vocab_token_len:
                print(f"  K={K} ... SKIP (must be > max_vocab_token_len={max_vocab_token_len})", flush=True)
                continue
            print(f"  K={K} ...", end=" ", flush=True)
            cell = run_one_k(
                model_id=model_id,
                K=K,
                sequences=sequences,
                hf_tokenizer=tok,
                max_vocab_token_len=max_vocab_token_len,
            )
            all_cells.append(cell)
            print(
                f"identity={cell.identity_rate:.4f} "
                f"speedup={cell.speedup_vs_hf:.2f}× "
                f"cache={cell.cache_size_at_end}"
            )

            # Write per-cell JSON
            cell_path = out_dir / f"k_sweep_{model_id.replace('/', '_')}_K{K}.json"
            with cell_path.open("w") as fh:
                json.dump(asdict(cell), fh, indent=2)

    # Summary CSV
    csv_path = out_dir / "k_sweep_summary.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(asdict(all_cells[0]).keys()))
        w.writeheader()
        for c in all_cells:
            w.writerow(asdict(c))
    print(f"[RR7] Summary: {csv_path}")

    # Annotate threshold for plotter
    threshold = {
        m: 2 * max(len(t) for t in AutoTokenizer.from_pretrained(m, trust_remote_code=True).get_vocab().keys()) + 2
        for m in args.models
    }
    with (out_dir / "k_threshold.json").open("w") as fh:
        json.dump(threshold, fh, indent=2)
    print(f"[RR7] Threshold annotation: {threshold}")


if __name__ == "__main__":
    main()
