#!/usr/bin/env python3
"""NTv3 long-context regulatory scoring: encode 131 kbp windows.

The Nucleotide Transformer v3 (InstaDeepAI, Dec 2025) uses
single-nucleotide tokenisation and supports contexts up to 1 Mbp. For
genome-scale regulatory annotation, the natural pattern is:

    for window in chr21:
        ids = tokenize(window)   # CPU-bound in HF — bottleneck
        emb = ntv3_model(ids)    # GPU-bound

DNAtok puts tokenisation on the GPU and matches HF bit-identically.

This example demonstrates the workflow on 4 synthetic 32 kbp windows.
For the full chr21 sweep see ``bio_examples/02_ntv3_chr21_regulatory/``.

Run from the project root:

    python3 examples/ntv3_long_context.py
"""
from __future__ import annotations
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


def main() -> int:
    import torch
    from transformers import AutoTokenizer
    from dna_tokenizer import DNATok

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading NTv3-650M-131kb tokenizer ...")
    hf_tok = AutoTokenizer.from_pretrained(
        "InstaDeepAI/NTv3_650M_post_131kb", trust_remote_code=True)

    class _Embedder:
        def __init__(self, tok):
            self.tokenizer = tok
            v = int(getattr(tok, "vocab_size", 0)) or len(tok.get_vocab())
            self.embed_table = torch.nn.Embedding(v + 4, 16).to(device)

        def embed_tokens(self, ids):
            return self.embed_table(ids)

    dnatok = DNATok(_Embedder(hf_tok), normalize_case=False, handle_invalid_chars=False)
    dnatok.discover()

    # 4 windows × 32 kbp. The published NTv3 case study uses 131 kbp
    # windows; we use 32 kbp here so the demo finishes in seconds.
    rng = random.Random(2026)
    L = 32_768
    seqs = ["".join(rng.choices("ACGT", k=L)) for _ in range(4)]
    total_bp = sum(len(s) for s in seqs)

    # HF baseline
    t0 = time.perf_counter()
    hf_ids = [hf_tok(s, add_special_tokens=False)["input_ids"] for s in seqs]
    hf_ms = (time.perf_counter() - t0) * 1000

    # Warm up DNAtok (kernel JIT on first call)
    _ = dnatok.encode_batch_to_ids(seqs[:2])
    if device.type == "cuda":
        torch.cuda.synchronize()

    # DNAtok
    t0 = time.perf_counter()
    ids = dnatok.encode_batch_to_ids(seqs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dn_ms = (time.perf_counter() - t0) * 1000

    # Bit-identical check
    pad_id = int(dnatok.id_pad)
    side = dnatok.padding_side
    rows = ids.cpu().tolist()
    ok = True
    for row, hf in zip(rows, hf_ids):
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
        hf_list = hf.tolist() if hasattr(hf, "tolist") else list(hf)
        if valid != hf_list:
            ok = False; break

    print()
    print(f"Workload:    {len(seqs)} windows × {L:,} bp = {total_bp:,} bp total")
    print(f"HF tok:      {hf_ms:>8.2f} ms ({total_bp/hf_ms*1e-3:.2f} Mbase/s)")
    print(f"DNAtok:      {dn_ms:>8.2f} ms ({total_bp/dn_ms*1e-3:.2f} Mbase/s)")
    print(f"Speedup:     {hf_ms / max(dn_ms, 1e-9):>8.2f}x")
    print(f"Correctness: {'BIT-IDENTICAL ✓' if ok else 'MISMATCH ✗'}")
    print()
    print("Pattern for genome-scale regulatory scoring:")
    print("    chr21_windows = [genome.fetch('chr21', i, i + 131_072)")
    print("                     for i in range(0, len(chr21), stride_bp)]")
    print("    for batch in chunked(chr21_windows, B=8):")
    print("        ids = dnatok.encode_batch_to_ids(batch)")
    print("        out = ntv3_model(ids.cuda())")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
