"""Unit tests for `src/dnatok_lmm_bpe.py` (opt-in CPU Cached LMM BPE)."""
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dnatok_compat  # noqa: F401
from dnatok_lmm_bpe import CachedLMMBPE, is_supported


def _load_tok_or_skip(repo_id: str):
    from benchmarks.model_registry import MODEL_SPECS, resolve_model_path
    from transformers import AutoTokenizer

    for sp in MODEL_SPECS:
        if getattr(sp, "hf_repo", None) == repo_id:
            rp = resolve_model_path(sp)
            if rp is not None:
                return AutoTokenizer.from_pretrained(str(rp), trust_remote_code=True, local_files_only=True)
    if os.environ.get("HF_HUB_OFFLINE", "0") in ("1", "true"):
        pytest.skip(f"{repo_id} not cached in offline mode")
    try:
        return AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
    except Exception as exc:
        pytest.skip(f"Unable to load {repo_id}: {exc}")


def test_is_supported():
    for name, expected in [
        ("zhihan1996/DNABERT-2-117M", True),
        ("AIRI-Institute/gena-lm-bert-base-t2t", True),
        ("metagene-ai/METAGENE-1", False),
    ]:
        tok = _load_tok_or_skip(name)
        assert is_supported(tok) is expected


def test_bit_identity_dnabert2():
    tok = _load_tok_or_skip("zhihan1996/DNABERT-2-117M")
    enc = CachedLMMBPE(tok)
    for s in [
        "ACGTACGTACGT",
        "ATCGATCGATCGAT",
        "NNNNNNNNNNAAAAACCCCCGGGGG",
        "AGTC" * 500,
        "A" * 200,
        "ACGT" * 50,
    ]:
        hf_ids = list(tok(s, add_special_tokens=False)["input_ids"])
        assert enc.encode_one(s) == hf_ids


def test_persistent_round_trip(tmp_path: Path):
    tok = _load_tok_or_skip("zhihan1996/DNABERT-2-117M")
    enc1 = CachedLMMBPE(tok)
    enc1.warm_up(["ACGT" * 100, "A" * 200, "ATCGATCG" * 50])
    path = str(tmp_path / f"lmm_cache_{uuid.uuid4().hex[:8]}.bin")
    enc1.save(path)
    enc2 = CachedLMMBPE(tok, cache_path=path)
    assert len(enc2.cache) == len(enc1.cache)
    probe = "ATCGATCGATCG" * 30
    assert enc1.encode_one(probe) == enc2.encode_one(probe)

    altered = dict(enc1._vocab)
    altered["[FAKE]"] = 99999
    enc_bad = CachedLMMBPE(tok)
    enc_bad._vocab = altered
    with pytest.raises(ValueError):
        enc_bad.load(path)


def test_stats_and_reset():
    tok = _load_tok_or_skip("zhihan1996/DNABERT-2-117M")
    enc = CachedLMMBPE(tok)
    enc.warm_up(["ACGT" * 50])
    enc.reset_stats()
    s2 = enc.stats()
    assert s2["n_hits"] == 0 and s2["n_misses"] == 0


def test_sp_rejection():
    tok = _load_tok_or_skip("metagene-ai/METAGENE-1")
    with pytest.raises(ValueError):
        CachedLMMBPE(tok)


def test_n_run_handling():
    tok = _load_tok_or_skip("AIRI-Institute/gena-lm-bert-base-t2t")
    enc = CachedLMMBPE(tok)
    test = "ACGT" + "N" * 100 + "ACGT"
    hf_ids = list(tok(test, add_special_tokens=False)["input_ids"])
    assert enc.encode_one(test) == hf_ids
