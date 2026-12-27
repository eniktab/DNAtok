"""End-to-end test for CachedLMM BPE integration in DNATok.

Verifies:
  1. DNATok with a BPE tokenizer auto-enables lmm_bpe
  2. encode_batch_to_ids routes through lmm_bpe and returns torch tensor
  3. The tensor matches what direct HF tokenization would produce
  4. SP tokenizer (METAGENE-1) does NOT enable lmm_bpe (uses GPU BPE or HF instead)
  5. Pre-warmed cache file is honored via DNATOK_LMM_CACHE_PATH
"""
import os
import sys
import time
from pathlib import Path

THIS = Path(__file__).resolve()
ROOT = THIS.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "bpe_acceleration" / "src"))

os.environ["RAYON_NUM_THREADS"] = "8"
os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ.pop("DNATOK_LMM_CACHE_PATH", None)  # ensure clean state

import dnatok_compat  # noqa: F401
import torch
from transformers import AutoTokenizer
from dna_tokenizer import DNATok


class HFEmbedderShim:
    """Wraps an HF tokenizer to look like DNATok's expected embedder."""
    def __init__(self, hf_tok):
        self.tokenizer = hf_tok
        self._dummy_embed = torch.nn.Embedding(
            hf_tok.vocab_size or len(hf_tok.get_vocab()), 4)

    def embed_tokens(self, ids):
        return self._dummy_embed(ids.long())


def test_lmm_auto_enabled():
    print("\n=== test: lmm_bpe auto-enables for DNABERT-2 ===")
    tok = AutoTokenizer.from_pretrained(
        "zhihan1996/DNABERT-2-117M", trust_remote_code=True)
    emb = HFEmbedderShim(tok)
    dnatok = DNATok(emb, normalize_case=False, handle_invalid_chars=False)
    dnatok.discover()
    assert dnatok.lmm_bpe is not None, "lmm_bpe should be enabled"
    print(f"  lmm_bpe: {dnatok.lmm_bpe.K=}, {dnatok.lmm_bpe.safety=}, "
          f"cache_size={len(dnatok.lmm_bpe.cache)}")
    return dnatok, tok


def test_encode_batch_matches_hf(dnatok, tok):
    print("\n=== test: encode_batch_to_ids matches HF ===")
    test_seqs = [
        "ACGTACGTACGT",
        "ATCGATCGATCGAT",
        "AGTC" * 200,    # 800 bp
        "AGTC" * 1500,   # 6 kbp
    ]
    # Get DNATok output
    dnatok_out = dnatok.encode_batch_to_ids(test_seqs)
    print(f"  dnatok output shape: {tuple(dnatok_out.shape)}")
    # Get HF reference
    hf_per_seq = []
    for s in test_seqs:
        ids = tok(s, add_special_tokens=False)["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        hf_per_seq.append(list(ids))
    # Compare row-by-row, stripping pad
    pad_id = int(dnatok.id_pad)
    for i, hf_row in enumerate(hf_per_seq):
        dnatok_row = dnatok_out[i].tolist()
        # Strip pad
        if dnatok.padding_side == "left":
            j = 0
            while j < len(dnatok_row) and dnatok_row[j] == pad_id:
                j += 1
            valid = dnatok_row[j:]
        else:
            j = len(dnatok_row)
            while j > 0 and dnatok_row[j - 1] == pad_id:
                j -= 1
            valid = dnatok_row[:j]
        if valid != hf_row:
            print(f"  [FAIL] seq {i}: hf_len={len(hf_row)} dnatok_valid_len={len(valid)}")
            print(f"    hf head: {hf_row[:10]}")
            print(f"    dnatok head: {valid[:10]}")
            raise AssertionError(f"seq {i} mismatch")
    print(f"  [OK] {len(test_seqs)} sequences all bit-identical to HF")


def test_sp_falls_back():
    print("\n=== test: METAGENE-1 (SP) does NOT enable lmm_bpe ===")
    tok = AutoTokenizer.from_pretrained(
        "metagene-ai/METAGENE-1", trust_remote_code=True)
    emb = HFEmbedderShim(tok)
    dnatok = DNATok(emb, normalize_case=False, handle_invalid_chars=False)
    dnatok.discover()
    if dnatok.lmm_bpe is not None:
        print(f"  [FAIL] lmm_bpe incorrectly enabled for SP tokenizer")
        raise AssertionError("SP should be rejected")
    print(f"  [OK] lmm_bpe correctly None for METAGENE-1")


def test_cache_path_env():
    print("\n=== test: DNATOK_LMM_CACHE_PATH loads pre-warmed cache ===")
    tok = AutoTokenizer.from_pretrained(
        "zhihan1996/DNABERT-2-117M", trust_remote_code=True)
    # First, build + save a small cache
    from dnatok_lmm_bpe import CachedLMMBPE
    enc = CachedLMMBPE(tok)
    enc.warm_up(["ACGTACGTACGT" * 50])
    print(f"  pre-warm cache size: {len(enc.cache)}")
    import uuid
    scratch_base = Path(os.environ.get("DNATOK_TEST_SCRATCH") or os.environ.get("TMPDIR") or "/tmp")
    scratch_base.mkdir(parents=True, exist_ok=True)
    cache_path = str(scratch_base / f"test_dnatok_lmm_cache_{os.getpid()}_{uuid.uuid4().hex[:8]}.bin")
    enc.save(cache_path)

    # Now load via DNATok env var
    os.environ["DNATOK_LMM_CACHE_PATH"] = cache_path
    emb = HFEmbedderShim(tok)
    dnatok = DNATok(emb, normalize_case=False, handle_invalid_chars=False)
    dnatok.discover()
    assert dnatok.lmm_bpe is not None
    assert len(dnatok.lmm_bpe.cache) >= len(enc.cache), \
        f"cache wasn't loaded: {len(dnatok.lmm_bpe.cache)} vs {len(enc.cache)}"
    print(f"  [OK] cache loaded via env var: {len(dnatok.lmm_bpe.cache):,} entries")

    del os.environ["DNATOK_LMM_CACHE_PATH"]


def test_timing_vs_hf():
    print("\n=== test: encoding speed sanity (warmup → speedup) ===")
    tok = AutoTokenizer.from_pretrained(
        "zhihan1996/DNABERT-2-117M", trust_remote_code=True)
    emb = HFEmbedderShim(tok)
    dnatok = DNATok(emb, normalize_case=False, handle_invalid_chars=False)
    dnatok.discover()
    assert dnatok.lmm_bpe is not None

    # Warm up the cache with some training data
    from bench_harness import load_chr21_corpus
    train = load_chr21_corpus(n_sequences=500, window_bp=10000, seed=99)
    dnatok.lmm_bpe.warm_up(train)
    print(f"  cache after warm-up: {len(dnatok.lmm_bpe.cache):,}")

    # Validate on held-out
    held = load_chr21_corpus(n_sequences=50, window_bp=10000, seed=42)
    # Bit-identity through DNATok dispatch path
    dnatok_out = dnatok.encode_batch_to_ids(held)
    pad_id = int(dnatok.id_pad)
    pass_count = 0
    for i, s in enumerate(held):
        hf_ids = tok(s, add_special_tokens=False)["input_ids"]
        if hasattr(hf_ids, "tolist"):
            hf_ids = hf_ids.tolist()
        d_row = dnatok_out[i].tolist()
        # Strip pad according to dnatok.padding_side (default is "left")
        if dnatok.padding_side == "left":
            j = 0
            while j < len(d_row) and d_row[j] == pad_id:
                j += 1
            valid = d_row[j:]
        else:
            j = len(d_row)
            while j > 0 and d_row[j - 1] == pad_id:
                j -= 1
            valid = d_row[:j]
        if valid == list(hf_ids):
            pass_count += 1
    print(f"  bit-identity through DNATok dispatch: {pass_count}/{len(held)}")
    assert pass_count == len(held), f"only {pass_count} match"

    # Speed
    t0 = time.perf_counter()
    _ = dnatok.encode_batch_to_ids(held)
    t_dnatok = time.perf_counter() - t0
    t0 = time.perf_counter()
    _ = tok(held, add_special_tokens=False)
    t_hf = time.perf_counter() - t0
    print(f"  10kbp×50: dnatok={t_dnatok*1000:.1f}ms HF={t_hf*1000:.1f}ms "
          f"speedup={t_hf/t_dnatok:.2f}×")


def main():
    dnatok, tok = test_lmm_auto_enabled()
    test_encode_batch_matches_hf(dnatok, tok)
    test_sp_falls_back()
    test_cache_path_env()
    test_timing_vs_hf()
    print("\nAll integration tests passed ✓")


if __name__ == "__main__":
    main()
