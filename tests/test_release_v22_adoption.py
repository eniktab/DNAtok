"""Zero-network regression tests for DNAtok v2.2 pre-submission audit & adoption fixes."""
from __future__ import annotations

import itertools
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dnatok
from dna_tokenizer import DNATok
from gputok_bpe_backend import GPUTokBPEBackend, _compile_normalizer, _try_compile_cpp_norm_steps


def _make_synthetic_bpe_hf_tok():
    """Build an offline >=110-vocab genomic BPE PreTrainedTokenizerFast supported by both GPUTokBPEBackend and CachedLMMBPE."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "A": 2,
        "C": 3,
        "G": 4,
        "T": 5,
        "N": 6,
    }
    merges = []
    # Add all 16 dimers and 64 trimers + selected 4-mers so len(vocab) >= 110
    bases = ("A", "C", "G", "T")
    for a, b in itertools.product(bases, repeat=2):
        tok_s = a + b
        vocab[tok_s] = len(vocab)
        merges.append((a, b))
    for a, b, c in itertools.product(bases, repeat=3):
        ab = a + b
        tok_s = ab + c
        vocab[tok_s] = len(vocab)
        merges.append((ab, c))
    for a, b in itertools.product(bases, repeat=2):
        ab = a + b
        tok_s = ab + ab
        if tok_s not in vocab:
            vocab[tok_s] = len(vocab)
            merges.append((ab, ab))
    assert len(vocab) >= 100

    tk = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="[UNK]"))
    tk.normalizer = normalizers.Strip()
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]")


class _UppercaseConfigTokenizerWrapper:
    """Wraps a fast BPE tokenizer while exposing an 'Uppercase' JSON normalizer config."""

    def __init__(self, base_tok):
        self._base = base_tok
        cfg = json.loads(base_tok.backend_tokenizer.to_str())
        cfg["normalizer"] = {
            "type": "Sequence",
            "normalizers": [
                {"type": "Strip", "strip_left": True, "strip_right": True},
                {"type": "Uppercase"},
            ],
        }
        self._cfg_str = json.dumps(cfg)
        self.pad_token_id = base_tok.pad_token_id
        self.unk_token_id = base_tok.unk_token_id
        self.padding_side = base_tok.padding_side
        self.is_fast = True

        class _BackendProxy:
            def __init__(self, s: str):
                self._s = s

            def to_str(self) -> str:
                return self._s

        self.backend_tokenizer = _BackendProxy(self._cfg_str)

    def get_vocab(self):
        return self._base.get_vocab()

    def __call__(self, seqs, **kwargs):
        if isinstance(seqs, str):
            normed = seqs.strip().upper()
        else:
            normed = [s.strip().upper() for s in seqs]
        return self._base(normed, **kwargs)


def test_uppercase_normalizer_supported_and_bit_identical():
    cfg = {
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Strip", "strip_left": True, "strip_right": True},
                {"type": "Uppercase"},
            ],
        }
    }
    py_norm = _compile_normalizer(cfg)
    assert py_norm is not None
    assert py_norm("  acgtn  ") == "ACGTN"
    cpp_ops = _try_compile_cpp_norm_steps(cfg["normalizer"])
    assert cpp_ops == [(1, 1, 1, "", ""), (3, 0, 0, "", "")]

    base_tok = _make_synthetic_bpe_hf_tok()
    up_tok = _UppercaseConfigTokenizerWrapper(base_tok)
    assert GPUTokBPEBackend.is_supported(up_tok) is True

    if torch.cuda.is_available():
        be = GPUTokBPEBackend(up_tok)
        assert be is not None
        be.set_force_gpu(True)
        seqs = ["  acgtacgt  ", "tgcaACGTn", "acgt" * 25 + "tgca" * 10] * 8
        ids_gpu, mask_gpu = be.encode_batch(seqs, device="cuda")
        ref = up_tok(seqs, padding=True, return_tensors="pt", add_special_tokens=False)
        assert torch.equal(ids_gpu.cpu(), ref["input_ids"].cpu())
        assert torch.equal(mask_gpu.cpu(), ref["attention_mask"].cpu())


def test_cached_lmm_dispatch_priority_behind_cuda_bpe():
    tok = _make_synthetic_bpe_hf_tok()
    dn = DNATok.from_tokenizer(tok, enable_lmm_cache=True)
    assert dn.lmm_bpe is not None
    if torch.cuda.is_available():
        assert dn.bpe_backend is not None
        # With enable_lmm_cache=True and default prefer_lmm_cache=False, CUDA encode must NOT increment CPU LMM stats
        dn.lmm_bpe.reset_stats()
        seqs = ["ACGTACGT" * 20, "TGCATGCA" * 20] * 4
        ids_gpu, mask_gpu = dn.encode_batch_to_device(seqs, device="cuda")
        assert ids_gpu.device.type == "cuda"
        assert dn.lmm_bpe.stats()["n_misses"] == 0 and dn.lmm_bpe.stats()["n_hits"] == 0
        # On CPU, lmm_bpe IS used
        ids_cpu, _ = dn.encode_batch_to_device(seqs, device="cpu")
        assert ids_cpu.device.type == "cpu"
        assert (dn.lmm_bpe.stats()["n_misses"] + dn.lmm_bpe.stats()["n_hits"]) > 0
        assert torch.equal(ids_gpu.cpu(), ids_cpu)


def test_refresh_effective_ascii_lut_method_exists():
    from dnatok_compat import Evo2ByteTokenizer

    dn = DNATok.from_tokenizer(Evo2ByteTokenizer())
    dn.handle_invalid_chars = True
    dn._refresh_effective_ascii_lut()
    ids, mask = dn.encode_batch_to_device(["ACGTN", "TGCA"], device="cpu")
    assert ids.shape == (2, 5)
    assert mask.sum().item() == 9


def test_cli_version_doctor_and_list_models():
    assert dnatok.__version__ == "2.2.0"
    v_out = subprocess.check_output([sys.executable, str(ROOT / "src" / "dnatok_cli.py"), "--version"], text=True).strip()
    assert v_out == "dnatok 2.2.0"

    doc_raw = subprocess.check_output([sys.executable, str(ROOT / "src" / "dnatok_cli.py"), "doctor", "--json"], text=True)
    doc = json.loads(doc_raw)
    assert doc["dnatok_version"] == "2.2.0"
    assert doc["offline_byte_lut_parity"] == "PASS"

    lm_raw = subprocess.check_output([sys.executable, str(ROOT / "src" / "dnatok_cli.py"), "list-models", "--json"], text=True)
    rows = json.loads(lm_raw)
    assert len(rows) == 19
    assert all(r["tested_on"] == "H200/A100/GB10" for r in rows)


def test_bio_examples_data_download_importable():
    sys.path.insert(0, str(ROOT / "bio_examples"))
    import _data.download as dl

    assert hasattr(dl, "download_hg38_chrom")
    assert hasattr(dl, "download_clinvar_vcf")
    assert hasattr(dl, "download_encode_ctcf_gm12878")
    assert hasattr(dl, "load_chrom_sequence")
