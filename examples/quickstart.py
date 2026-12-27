#!/usr/bin/env python3
"""DNAtok quickstart — one-line Hugging Face drop-in acceleration & SHA-256 certification.

Run from anywhere after `pip install dnatok` (or from the repository root):

    python3 examples/quickstart.py --model zhihan1996/DNABERT-2-117M
    python3 examples/quickstart.py --model InstaDeepAI/NTv3_650M_post_131kb
    python3 examples/quickstart.py --model arcinstitute/evo2_1b_base
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT)):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)


def _load_upstream_tokenizer(model_id: str):
    import dnatok_compat

    dnatok_compat.apply_compat_patches(include_importlib=True)
    if "evo2" in model_id.lower():
        return dnatok_compat.Evo2ByteTokenizer()
    try:
        from dnatok_cli import _load_tokenizer

        return _load_tokenizer(model_id)
    except Exception:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model",
        default="zhihan1996/DNABERT-2-117M",
        help="Hugging Face model ID (or arcinstitute/evo2_1b_base for zero-network offline demo).",
    )
    ap.add_argument("--length", type=int, default=1024, help="Sequence length in bp.")
    ap.add_argument("--batch", type=int, default=256, help="Batch size.")
    ap.add_argument("--repeats", type=int, default=5, help="Timed repeats (median reported).")
    args = ap.parse_args()

    import torch
    import dnatok

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_tok = _load_upstream_tokenizer(args.model)

    # 1. Issue a SHA-256 structural + empirical parity certificate
    cert = dnatok.certify(base_tok, device=device, n_random=32, window_bp=min(args.length, 512))

    # 2. One-line Hugging Face drop-in wrapper
    fast_tok = dnatok.accelerate(_load_upstream_tokenizer(args.model), device=device)

    rng = random.Random(42)
    alphabet = "acgt" if "glm2" in args.model.lower() else "ACGT"
    seqs = ["".join(rng.choices(alphabet, k=args.length)) for _ in range(args.batch)]

    # Block 1: DNAtok drop-in timing (warm-up + median of timed repeats)
    for _ in range(2):
        _ = fast_tok(seqs, padding=True, return_tensors="pt")
    if device == "cuda":
        torch.cuda.synchronize()
    dn_times = []
    got = None
    for _ in range(max(1, args.repeats)):
        t0 = time.perf_counter()
        got = fast_tok(seqs, padding=True, return_tensors="pt")
        if device == "cuda":
            torch.cuda.synchronize()
        dn_times.append((time.perf_counter() - t0) * 1000.0)

    # Block 2: Symmetric device-ready upstream baseline timing
    for _ in range(2):
        _r = base_tok(seqs, padding=True, return_tensors="pt")
        _ = _r["input_ids"].to(device)
        if "attention_mask" in _r:
            _ = _r["attention_mask"].to(device)
    if device == "cuda":
        torch.cuda.synchronize()
    hf_times = []
    ref_ids = None
    ref_mask = None
    for _ in range(max(1, args.repeats)):
        t0 = time.perf_counter()
        ref = base_tok(seqs, padding=True, return_tensors="pt")
        ref_ids = ref["input_ids"].to(device)
        ref_mask = ref["attention_mask"].to(device) if "attention_mask" in ref else None
        if device == "cuda":
            torch.cuda.synchronize()
        hf_times.append((time.perf_counter() - t0) * 1000.0)

    hf_ms = statistics.median(hf_times)
    dn_ms = statistics.median(dn_times)

    exact = bool(
        got is not None
        and ref_ids is not None
        and torch.equal(got["input_ids"].cpu(), ref_ids.cpu())
        and (ref_mask is None or torch.equal(got["attention_mask"].cpu(), ref_mask.cpu()))
    )
    mbp = (args.batch * args.length) / 1e6

    print(f"Model:          {args.model}")
    print(f"Device:         {device} (backend={cert.selected_backend}, proof={cert.proof_tier})")
    print(f"Workload:       {args.batch} sequences x {args.length:,} bp ({mbp:.3f} Mbp, median of {len(dn_times)} runs)")
    print(f"Upstream + H2D: {hf_ms:8.2f} ms ({mbp / (hf_ms / 1e3):7.1f} Mbp/s)")
    print(f"DNAtok drop-in: {dn_ms:8.2f} ms ({mbp / (dn_ms / 1e3):7.1f} Mbp/s)  ->  {hf_ms / max(dn_ms, 1e-6):.2f}x")
    print(f"Bit-identical:  {'PASS (0 mismatches)' if exact and cert.verified_exact else 'FAIL'}")
    return 0 if (exact and cert.verified_exact) else 1


if __name__ == "__main__":
    raise SystemExit(main())
