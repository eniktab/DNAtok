"""Correctness gate for the variable-length single-nucleotide path.

NTv3 and Evo2 ship character-level / single-base tokenisers. Real
biology workloads (nanopore long reads, gene-length log-uniform) have
variable per-sequence lengths. Before May 2026, the char-level fast
path raised ``ValueError("All sequences in a batch must have equal
length")``. After the variable-length wrapper landed, the same call
must return bit-identical IDs to HF's per-sequence tokenisation,
right-padded with ``id_pad`` on the configured side.

This test pins that invariant.
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import dnatok_compat  # noqa: F401
from benchmarks.model_registry import MODEL_SPECS, resolve_model_path
from benchmarks.tokenizer_adapters import load_hf_tokenizer


REQUIRES_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


# Single-base / char-level tokenisers in the registry. NTv3 is the
# modern example (vocab 11); Evo2-1b is byte-level (vocab 512); Caduceus
# and HyenaDNA are char-level LUT.
SINGLE_BASE_MODELS = [
    "NTv3_650M_post_131kb",
    "Evo2_1b_base",
    "Caduceus_ph_1k_4L",
    "HyenaDNA_small_32k",
]


def _build_dnatok(model_name: str):
    spec = next((s for s in MODEL_SPECS if s.name == model_name), None)
    if spec is None:
        pytest.skip(f"{model_name} not in registry")
    p = resolve_model_path(spec)
    if p is None:
        pytest.skip(f"{model_name} cache missing")
    hf_tok = load_hf_tokenizer(str(p))
    from dna_tokenizer import DNATok

    class _Emb(torch.nn.Module):
        def __init__(self, tok):
            super().__init__()
            self.tokenizer = tok
            try:
                v = int(getattr(tok, "vocab_size", 0)) or len(tok.get_vocab())
            except Exception:
                v = 1024
            self.embed_table = torch.nn.Embedding(v + 4, 32).cuda()

        def embed_tokens(self, ids):
            return self.embed_table(ids)

    dna = DNATok(_Emb(hf_tok), normalize_case=False, handle_invalid_chars=False)
    dna.discover()
    return dna, hf_tok


def _strip_pad(row, pad_id: int, side: str):
    if side == "left":
        j = 0
        while j < len(row) and row[j] == pad_id:
            j += 1
        return row[j:]
    j = len(row)
    while j > 0 and row[j - 1] == pad_id:
        j -= 1
    return row[:j]


@REQUIRES_CUDA
@pytest.mark.parametrize("model_name", SINGLE_BASE_MODELS)
def test_single_base_variable_length_matches_hf(model_name):
    """Variable-length batch must produce HF-bit-identical IDs per row."""
    dna, hf_tok = _build_dnatok(model_name)

    rng = random.Random(7)
    # Mix short, medium and long sequences in the same call — the regime
    # that broke before the fix.
    lengths = [200, 1500, 350, 4096, 800, 2048, 150, 3000]
    seqs = ["".join(rng.choices("ACGT", k=L)) for L in lengths]

    ids = dna.encode_batch_to_ids(seqs)
    assert ids.shape[0] == len(seqs)
    assert ids.shape[1] == max(lengths)  # padded to max within the batch

    pad_id = int(dna.id_pad)
    side = dna.padding_side
    rows = ids.cpu().tolist()
    for i, s in enumerate(seqs):
        hf_out = hf_tok(s, add_special_tokens=False)["input_ids"]
        hf_ids = hf_out.tolist() if hasattr(hf_out, "tolist") else list(hf_out)
        ours = list(_strip_pad(rows[i], pad_id, side))
        assert ours == hf_ids, (
            f"{model_name} seq[{i}] (len={len(s)}): "
            f"HF[:8]={hf_ids[:8]}  ours[:8]={ours[:8]}"
        )


@REQUIRES_CUDA
@pytest.mark.parametrize("model_name", SINGLE_BASE_MODELS)
def test_single_base_equal_length_unchanged(model_name):
    """Equal-length batches still go through the fast (non-varlen) path."""
    dna, hf_tok = _build_dnatok(model_name)

    rng = random.Random(11)
    seqs = ["".join(rng.choices("ACGT", k=512)) for _ in range(6)]

    ids = dna.encode_batch_to_ids(seqs)
    assert ids.shape == (6, 512) or ids.shape[1] >= 512
    rows = ids.cpu().tolist()
    pad_id = int(dna.id_pad)
    side = dna.padding_side
    for i, s in enumerate(seqs):
        hf_out = hf_tok(s, add_special_tokens=False)["input_ids"]
        hf_ids = hf_out.tolist() if hasattr(hf_out, "tolist") else list(hf_out)
        ours = list(_strip_pad(rows[i], pad_id, side))
        assert ours == hf_ids
