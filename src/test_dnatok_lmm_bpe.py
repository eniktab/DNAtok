"""Unit tests for src/dnatok_lmm_bpe.py.

Run: python3 src/test_dnatok_lmm_bpe.py
"""
import os
import sys
import time
from pathlib import Path

# Make repo modules importable
THIS = Path(__file__).resolve()
ROOT = THIS.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "bpe_acceleration" / "src"))

os.environ["RAYON_NUM_THREADS"] = "8"
os.environ["TOKENIZERS_PARALLELISM"] = "true"

import dnatok_compat  # noqa: F401
from transformers import AutoTokenizer
from dnatok_lmm_bpe import CachedLMMBPE, is_supported, auto_detect_sp_prefix


def test_is_supported():
    print("\ntest_is_supported")
    for name, expected in [
        ("zhihan1996/DNABERT-2-117M", True),
        ("AIRI-Institute/gena-lm-bert-base-t2t", True),
        ("metagene-ai/METAGENE-1", False),  # SP tokenizer; reject
    ]:
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        got = is_supported(tok)
        status = "OK" if got == expected else "FAIL"
        print(f"  [{status}] {name}: expected={expected} got={got}")
        assert got == expected, f"{name}: {expected} vs {got}"


def test_bit_identity_dnabert2():
    print("\ntest_bit_identity (DNABERT-2)")
    tok = AutoTokenizer.from_pretrained(
        "zhihan1996/DNABERT-2-117M", trust_remote_code=True)
    enc = CachedLMMBPE(tok)
    test_seqs = [
        "ACGTACGTACGT",
        "ATCGATCGATCGAT",
        "NNNNNNNNNNAAAAACCCCCGGGGG",
        "AGTC" * 500,
        "A" * 200,
        "ACGT" * 50,
    ]
    for s in test_seqs:
        hf_ids = tok(s, add_special_tokens=False)["input_ids"]
        if hasattr(hf_ids, "tolist"):
            hf_ids = hf_ids.tolist()
        my_ids = enc.encode_one(s)
        ok = list(hf_ids) == my_ids
        status = "OK" if ok else "FAIL"
        print(f"  [{status}] len={len(s)} hf={len(hf_ids)} my={len(my_ids)}")
        assert ok, f"mismatch on {s[:20]!r}"


def test_persistent_round_trip():
    print("\ntest_persistent_round_trip")
    tok = AutoTokenizer.from_pretrained(
        "zhihan1996/DNABERT-2-117M", trust_remote_code=True)
    enc1 = CachedLMMBPE(tok)
    # Warm up
    enc1.warm_up(["ACGT" * 100, "A" * 200, "ATCGATCG" * 50])
    print(f"  enc1 cache size: {len(enc1.cache)}")
    import uuid
    scratch_base = Path(os.environ.get("DNATOK_TEST_SCRATCH") or os.environ.get("TMPDIR") or "/tmp")
    scratch_base.mkdir(parents=True, exist_ok=True)
    path = str(scratch_base / f"test_lmm_bpe_cache_{os.getpid()}_{uuid.uuid4().hex[:8]}.bin")
    size, n_entries = enc1.save(path)
    print(f"  save: {size} bytes, {n_entries} entries")
    # Load into fresh encoder
    enc2 = CachedLMMBPE(tok, cache_path=path)
    assert len(enc2.cache) == len(enc1.cache), \
        f"cache size mismatch: {len(enc1.cache)} vs {len(enc2.cache)}"
    # Encode same seqs with both
    test = "ATCGATCGATCG" * 30
    out1 = enc1.encode_one(test)
    out2 = enc2.encode_one(test)
    assert out1 == out2, "enc1 vs enc2 mismatch"
    print(f"  [OK] enc1 == enc2 (cache reload exact)")
    # Vocab mismatch test
    altered = dict(enc1._vocab); altered["[FAKE]"] = 99999
    try:
        enc_bad = CachedLMMBPE(tok)
        enc_bad._vocab = altered  # corrupt for the test
        enc_bad.load(path)
        assert False, "should have raised"
    except ValueError as e:
        print(f"  [OK] vocab mismatch correctly detected")


def test_stats_and_reset():
    print("\ntest_stats_and_reset")
    tok = AutoTokenizer.from_pretrained(
        "zhihan1996/DNABERT-2-117M", trust_remote_code=True)
    enc = CachedLMMBPE(tok)
    enc.warm_up(["ACGT" * 50])
    s1 = enc.stats()
    print(f"  stats after warm-up: {s1}")
    enc.reset_stats()
    s2 = enc.stats()
    print(f"  after reset: hits={s2['n_hits']} misses={s2['n_misses']}")
    assert s2["n_hits"] == 0 and s2["n_misses"] == 0


def test_sp_rejection():
    print("\ntest_sp_rejection")
    tok = AutoTokenizer.from_pretrained(
        "metagene-ai/METAGENE-1", trust_remote_code=True)
    try:
        CachedLMMBPE(tok)
        assert False, "should have rejected SP tokenizer"
    except ValueError as e:
        print(f"  [OK] SP tokenizer correctly rejected: {e}")


def test_n_run_handling():
    print("\ntest_n_run_handling")
    tok = AutoTokenizer.from_pretrained(
        "AIRI-Institute/gena-lm-bert-base-t2t", trust_remote_code=True)
    enc = CachedLMMBPE(tok)
    test = "ACGT" + "N" * 100 + "ACGT"  # signal | N-run | signal
    hf_ids = tok(test, add_special_tokens=False)["input_ids"]
    if hasattr(hf_ids, "tolist"):
        hf_ids = hf_ids.tolist()
    my_ids = enc.encode_one(test)
    ok = list(hf_ids) == my_ids
    print(f"  [{'OK' if ok else 'FAIL'}] N-run + signal: hf_len={len(hf_ids)} my_len={len(my_ids)}")
    assert ok


def main():
    test_is_supported()
    test_bit_identity_dnabert2()
    test_persistent_round_trip()
    test_stats_and_reset()
    test_sp_rejection()
    test_n_run_handling()
    print("\nAll tests passed ✓")


if __name__ == "__main__":
    main()
