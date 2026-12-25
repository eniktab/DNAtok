#!/usr/bin/env python3
"""DNAtok quickstart — the canonical 10-line example.

Wraps any supported genomic foundation model's tokenizer with DNAtok
and runs a small batch through it. Output is bit-identical to Hugging
Face's `tokenizer(seqs)["input_ids"]`.

Run from the project root:

    python3 examples/quickstart.py
    python3 examples/quickstart.py --model arcinstitute/evo2_1b_base
    python3 examples/quickstart.py --model zhihan1996/DNABERT-2-117M

Inside the Docker image:

    docker run --gpus all -v $HOME/.cache/huggingface:/work/.hf-cache \\
        dnatok:dev python3 examples/quickstart.py
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

# Make `dna_tokenizer` importable when running from source.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="InstaDeepAI/NTv3_650M_post_131kb",
                    help="HF model ID. Default: NTv3-650M-131kb.")
    ap.add_argument("--length", type=int, default=2048,
                    help="Per-sequence length in bp.")
    ap.add_argument("--batch", type=int, default=64,
                    help="Batch size.")
    args = ap.parse_args()

    import torch
    from dna_tokenizer import DNATok

    # Some models (Evo2, NTv3) ship custom tokenizers without
    # AutoTokenizer dispatch. The project loader handles both.
    try:
        from benchmarks.tokenizer_adapters import load_hf_tokenizer
        hf_tok = load_hf_tokenizer(args.model)
    except Exception:
        from transformers import AutoTokenizer
        hf_tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Model:  {args.model}")
    print(f"Device: {device}")

    # Minimal embedder shim DNATok expects.
    class _Embedder:
        def __init__(self, tok):
            self.tokenizer = tok
            vocab = int(getattr(tok, "vocab_size", 0)) or len(tok.get_vocab())
            self.embed_table = torch.nn.Embedding(vocab + 4, 64).to(device)

        def embed_tokens(self, ids):
            return self.embed_table(ids)

    dnatok = DNATok(_Embedder(hf_tok), normalize_case=False, handle_invalid_chars=False)
    dnatok.discover()  # auto-routes to k-mer / BPE / char-level fast path

    # Generate a deterministic synthetic batch.
    rng = random.Random(42)
    seqs = ["".join(rng.choices("ACGT", k=args.length)) for _ in range(args.batch)]

    # Warm up (kernel JIT on first call).
    _ = dnatok.encode_batch_to_ids(seqs[:4])
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Time HF.
    t0 = time.perf_counter()
    hf_ids = [hf_tok(s, add_special_tokens=False)["input_ids"] for s in seqs]
    hf_ms = (time.perf_counter() - t0) * 1000

    # Time DNAtok.
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ids = dnatok.encode_batch_to_ids(seqs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dn_ms = (time.perf_counter() - t0) * 1000

    # Bit-identical check.
    pad_id = int(dnatok.id_pad)
    side = dnatok.padding_side
    ids_cpu = ids.cpu().tolist()
    mismatch = 0
    for i, row in enumerate(ids_cpu):
        if side == "left":
            j = 0
            while j < len(row) and row[j] == pad_id:
                j += 1
            valid = row[j:]
        else:
            j = len(row)
            while j > 0 and row[j - 1] == pad_id:
                j -= 1
            valid = row[:j]
        if valid != list(hf_ids[i]):
            mismatch += 1

    speedup = hf_ms / dn_ms if dn_ms > 0 else float("inf")
    print()
    print(f"Workload:      {args.batch} sequences × {args.length} bp")
    print(f"HF tokenize:   {hf_ms:>8.2f} ms")
    print(f"DNAtok:        {dn_ms:>8.2f} ms")
    print(f"Speedup:       {speedup:>8.2f}x")
    if mismatch == 0:
        print(f"Correctness:   BIT-IDENTICAL ✓")
        return 0
    print(f"Correctness:   {mismatch} / {args.batch} mismatched ✗")
    return 1


if __name__ == "__main__":
    sys.exit(main())
