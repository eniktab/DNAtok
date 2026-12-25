#!/usr/bin/env python3
"""Evo2 variant effect: score a single SNV with the Evo2-1b model.

Evo2 (Arc Institute, Nature 2026) is an autoregressive nucleotide
foundation model. The canonical variant effect score is the
log-likelihood difference between the reference and alternate sequences
under the model — no fine-tuning required.

This example demonstrates the workflow on a synthetic 4 kbp window
without downloading any external data. For the full ClinVar-scale
pipeline see ``bio_examples/01_evo2_clinvar_variants/``.

Run from the project root:

    python3 examples/evo2_variant_effect.py

Inside the Docker image:

    docker run --gpus all -v $HOME/.cache/huggingface:/work/.hf-cache \\
        dnatok:dev python3 examples/evo2_variant_effect.py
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
    from benchmarks.tokenizer_adapters import load_hf_tokenizer
    from dna_tokenizer import DNATok

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) Load Evo2's byte-level tokenizer via the project loader. The
    # official Evo2 weights config has no `model_type` field so vanilla
    # AutoTokenizer can't dispatch — `load_hf_tokenizer` handles that.
    print("Loading Evo2-1b tokenizer ...")
    hf_tok = load_hf_tokenizer("arcinstitute/evo2_1b_base")

    # 2) Wrap with DNATok. The `discover()` call auto-routes Evo2 through
    # the GPU char-level LUT path.
    class _Embedder:
        def __init__(self, tok):
            self.tokenizer = tok
            self.embed_table = torch.nn.Embedding(512 + 4, 16).to(device)

        def embed_tokens(self, ids):
            return self.embed_table(ids)

    dnatok = DNATok(_Embedder(hf_tok), normalize_case=False, handle_invalid_chars=False)
    dnatok.discover()

    # 3) Build a synthetic 4 kbp window around a synthetic SNV.
    rng = random.Random(42)
    L = 4_096
    pos = L // 2
    ref_base = "A"
    alt_base = "T"

    ctx = "".join(rng.choices("ACGT", k=L))
    ref_window = ctx[:pos] + ref_base + ctx[pos + 1:]
    alt_window = ctx[:pos] + alt_base + ctx[pos + 1:]

    # 4) Tokenise. Both windows in one call so we exploit batched GPU
    # work; the output is bit-identical to HF's per-sequence call.
    seqs = [ref_window, alt_window]

    # HF baseline
    t0 = time.perf_counter()
    hf_ids = [hf_tok(s, add_special_tokens=False)["input_ids"] for s in seqs]
    hf_ms = (time.perf_counter() - t0) * 1000

    # Warm up DNAtok
    _ = dnatok.encode_batch_to_ids(seqs)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # DNAtok timing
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
    print(f"Variant:   chr{rng.randint(1, 22)}:{pos} {ref_base}>{alt_base}  (synthetic)")
    print(f"Window:    {L} bp ref + {L} bp alt = {2 * L} bp total")
    print(f"HF tok:    {hf_ms:>8.2f} ms")
    print(f"DNAtok:    {dn_ms:>8.2f} ms")
    print(f"Speedup:   {hf_ms / max(dn_ms, 1e-9):>8.2f}x")
    print(f"Correctness: {'BIT-IDENTICAL ✓' if ok else 'MISMATCH ✗'}")
    print()
    print(f"Output IDs shape: {tuple(ids.shape)}  dtype: {ids.dtype}")
    print("Next step: feed `ids.cuda()` into Evo2's forward pass and")
    print("compute mean per-base log-likelihood difference (alt − ref).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
