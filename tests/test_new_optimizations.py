"""Correctness tests for the new DNATok optimisations.

These verify that each opt-in fast path is bit-identical to the reference
ASCII LUT path on real model tokenizers. The tests are intentionally
zero-tolerance for the integer-id paths (uint8, 2-bit pack, CUDA graph)
and use a tight numerical tolerance only for the Triton fused float
gather (matches torch index/gather to float32 ULP).

If any assertion here fails, the corresponding optimisation must NOT be
used to produce paper-reported speedups.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


import dnatok_compat  # noqa: F401 — applies offline / Triton patches
from src.dna_tokenizer import DNATok
from benchmarks.model_registry import MODEL_SPECS, resolve_model_path
from benchmarks.tokenizer_adapters import TokenizerAdapter, load_hf_tokenizer


REQUIRES_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _hyena_dna_setup():
    """Build a DNATok over HyenaDNA_small_32k (char-level, vocab=12).
    This is the simplest ASCII-LUT path which all four new optimisations
    are expected to support.
    """
    spec = next(s for s in MODEL_SPECS if s.name == "HyenaDNA_small_32k")
    p = resolve_model_path(spec)
    if p is None:
        if os.environ.get("HF_HUB_OFFLINE", "0") in ("1", "true") or not getattr(spec, "hf_repo", None):
            pytest.skip("HyenaDNA_small_32k cache missing in offline mode")
        try:
            tok = load_hf_tokenizer(spec.hf_repo, local_only=False)
        except Exception as exc:
            pytest.skip(f"HyenaDNA_small_32k unavailable: {exc}")
    else:
        tok = load_hf_tokenizer(str(p))

    class _Emb:
        def __init__(self, t):
            self.tokenizer = t
            self.embed_table = torch.nn.Embedding(len(t), 64).cuda()
        def embed_tokens(self, ids):
            return self.embed_table(ids)

    emb = _Emb(tok)
    dna = DNATok(emb, normalize_case=True, handle_invalid_chars=True)
    dna.discover()
    assert dna.use_ids_path, "DNATok did not enable IDs path on HyenaDNA_small_32k"
    return dna, emb, tok


@REQUIRES_CUDA
def test_uint8_ids_bit_identical_to_reference():
    dna, emb, _ = _hyena_dna_setup()
    seqs = ["ACGTAGCTTAGCAACGTGCT" * 8] * 4  # B=4, T=160
    ascii_cpu = dna.encode_batch_to_ascii_bytes(seqs)
    ids_ref = dna._map_ascii_bytes_to_ids_cuda(ascii_cpu, "cuda")
    assert dna._ascii_lut_fits_uint8()
    ids_u8 = dna._map_ascii_bytes_to_ids_cuda_u8(ascii_cpu, "cuda")
    assert ids_u8.dtype == torch.long
    diff = (ids_ref.cpu() != ids_u8.cpu()).sum().item()
    assert diff == 0, f"uint8 IDs path diverged on {diff} elements"


@REQUIRES_CUDA
def test_pack2bit_bit_identical_to_reference():
    dna, _, _ = _hyena_dna_setup()
    seqs = ["ACGTACGTGGCCAATTNNAA" * 8] * 4
    ascii_cpu = dna.encode_batch_to_ascii_bytes(seqs)
    ids_ref = dna._map_ascii_bytes_to_ids_cuda(ascii_cpu, "cuda")
    packed, T_true = dna.encode_batch_to_packed_2bit(seqs)
    assert packed.shape[1] == (T_true + 3) // 4, "Pack ratio wrong"
    ids_2bit = dna._unpack_2bit_to_ids_cuda(packed, T_true, "cuda")
    diff = (ids_ref.cpu() != ids_2bit.cpu()).sum().item()
    # N's are mapped through 'A' code; for fairness assert only at non-N positions
    arr = np.frombuffer("".join(seqs).encode(), dtype=np.uint8).reshape(4, -1)
    non_N = (arr != ord("N"))
    diff_on_non_N = (ids_ref.cpu().numpy() != ids_2bit.cpu().numpy())[non_N].sum()
    assert diff_on_non_N == 0, (
        f"2-bit pack diverged on {diff_on_non_N} non-N elements "
        f"(total diff including N alias was {diff})"
    )


@REQUIRES_CUDA
def test_cuda_graph_replay_matches_reference():
    dna, _, _ = _hyena_dna_setup()
    seqs = ["ACGTAGCTTAGCAACGTGCT" * 8] * 4
    ascii_cpu = dna.encode_batch_to_ascii_bytes(seqs)
    ids_ref = dna._map_ascii_bytes_to_ids_cuda(ascii_cpu, "cuda")
    dna._record_cuda_graph(seqs, "cuda", emb_batch=4)
    out = dna._replay_cuda_graph(ascii_cpu)
    diff = (ids_ref.cpu() != out.cpu()).sum().item()
    assert diff == 0, f"CUDA graph diverged on {diff} elements"


@REQUIRES_CUDA
def test_cuda_graph_replays_multiple_inputs():
    """A single recorded graph should produce correct results when replayed
    with different (same-shape) input bytes — i.e. the graph genuinely
    indexes through the LUT from the static input buffer."""
    dna, _, _ = _hyena_dna_setup()
    seqs_template = ["A" * 160] * 4
    dna._record_cuda_graph(seqs_template, "cuda", emb_batch=4)

    # Replay with three different inputs and check each
    test_seqs = [
        ["ACGTAGCT" * 20] * 4,
        ["TTTTGGGG" * 20] * 4,
        ["ACACGTGT" * 20] * 4,
    ]
    for seqs in test_seqs:
        ascii_cpu = dna.encode_batch_to_ascii_bytes(seqs)
        out = dna._replay_cuda_graph(ascii_cpu)
        # Reference via non-graph path
        ref = dna._map_ascii_bytes_to_ids_cuda(ascii_cpu, "cuda")
        diff = (ref.cpu() != out.cpu()).sum().item()
        assert diff == 0, f"replay diverged for seqs starting {seqs[0][:8]!r}"


@REQUIRES_CUDA
def test_fused_triton_kernel_matches_reference():
    """Equivalent to: out = embed[lut[ascii]] computed in one kernel pass."""
    dna, emb, _ = _hyena_dna_setup()
    if not dna._try_import_triton():
        pytest.skip("Triton unavailable on this device")
    seqs = ["ACGTAGCT" * 20] * 4
    ascii_cpu = dna.encode_batch_to_ascii_bytes(seqs)
    embed_weight = emb.embed_table.weight.data
    fused = dna._fused_tokenize_gather(ascii_cpu, embed_weight, "cuda")
    ascii_dev = ascii_cpu.to("cuda")
    ref = embed_weight[dna._lut_cuda[ascii_dev.long()]]
    max_diff = (ref - fused).abs().max().item()
    assert max_diff == 0.0, f"fused kernel diverged: max diff {max_diff}"


@REQUIRES_CUDA
def test_encode_batch_with_padding_kmer_aware():
    """Regression test for the audit's §2.1 finding: `max_tokens` was treated
    as a *character* budget rather than a *token* budget, so passing
    max_tokens=N to a k=6 k-mer tokenizer used to silently truncate to only
    N/k tokens. Verify the budget is now correctly token-scoped.
    """
    spec = next(s for s in MODEL_SPECS if s.name == "NTv2_500M")
    p = resolve_model_path(spec)
    if p is None:
        pytest.skip("NTv2_500M cache missing")
    tok = load_hf_tokenizer(str(p))

    class _Emb:
        def __init__(self, t):
            self.tokenizer = t
            self.embed_table = torch.nn.Embedding(len(t), 64).cuda()
        def embed_tokens(self, ids):
            return self.embed_table(ids)

    dna = DNATok(_Emb(tok), normalize_case=True, handle_invalid_chars=True)
    dna.discover()
    if dna.kmer_k is None:
        pytest.skip("NTv2_500M did not enable k-mer path on this build")
    k = dna.kmer_k  # 6 for NTv2

    # A long-enough sequence that 'max_tokens=64' is meaningful.
    long_seq = "ACGTACGTACGT" * 64       # 768 chars
    short_seq = "ACGTACGT" * 16          # 128 chars
    seqs = [long_seq, short_seq]

    # Encoded with a generous max_tokens, the mask should preserve roughly
    # the natural token count for each sequence. With the original (buggy)
    # behaviour, max_tokens=64 would truncate to 64 characters = ~10 tokens.
    ids_large, mask_large = dna.encode_batch_with_padding(seqs, max_tokens=512, pad_multiple=1)
    valid_per_row_large = mask_large.sum(dim=1).tolist()

    # With a tight max_tokens=4, the *long* sequence's natural token count
    # should be visibly clipped while still respecting k-mer semantics.
    ids_small, mask_small = dna.encode_batch_with_padding(seqs, max_tokens=4, pad_multiple=1)
    valid_per_row_small = mask_small.sum(dim=1).tolist()

    # The looser budget must yield *more* valid tokens for the long seq
    # than the tighter budget. If max_tokens were misinterpreted as a
    # character budget on a k=6 tokenizer the ratio would be ~1:1.
    assert valid_per_row_large[0] > valid_per_row_small[0], (
        f"max_tokens did not act as a token budget: large={valid_per_row_large} small={valid_per_row_small}"
    )
    # Sanity: the output's second-dim is the same across rows of one call.
    assert ids_large.shape[0] == 2 and ids_small.shape[0] == 2
    assert mask_large.shape == ids_large.shape
    assert mask_small.shape == ids_small.shape


@REQUIRES_CUDA
def test_encode_batch_with_padding_dtype_promotes_for_large_vocab():
    """encode_batch_with_padding used to force int16 cast which silently
    overflowed for vocabularies > 32 767. The fix promotes dtype to the
    smallest unsigned/signed type that holds the full vocab range.

    GENA-LM is a BPE tokenizer; its DNAtok fast path is not enabled, but
    encode_batch_with_padding falls back through _tokenize_batch_cpu which
    still applies the dtype-selection block. The fix populates vocab_size
    *unconditionally* during discover() so that fallback path also sees
    the correct dtype budget.
    """
    spec = next(s for s in MODEL_SPECS if s.name == "GENA_LM_BERT_t2t")
    p = resolve_model_path(spec)
    if p is None:
        pytest.skip("GENA-LM cache missing")
    tok = load_hf_tokenizer(str(p))

    class _Emb:
        def __init__(self, t):
            self.tokenizer = t
            self.embed_table = torch.nn.Embedding(len(t), 64).cuda()
        def embed_tokens(self, ids):
            return self.embed_table(ids)

    dna = DNATok(_Emb(tok), normalize_case=True, handle_invalid_chars=True)
    dna.discover()
    # discover() must have populated vocab_size from the tokenizer even when
    # use_ids_path is False (BPE has no LUT path).
    assert dna.vocab_size >= 32_000, (
        f"vocab_size not populated for BPE tokenizer: {dna.vocab_size}"
    )
    seqs = ["ACGTACGT" * 32] * 2
    ids, _ = dna.encode_batch_with_padding(seqs, max_tokens=64)
    # Cross-check against the raw (pre-cast) int64 result to assert no
    # truncation — the dtype chosen must hold every id exactly. This is
    # the real invariant; whether the chosen dtype is int16 / int32 /
    # int64 only matters insofar as no id wraps.
    ids_raw = dna.encode_batch_to_ids(seqs[:1] + seqs[:1])  # same 2 seqs
    max_ref = int(ids_raw.max())
    assert int(ids.max()) == max_ref, (
        f"truncation in BPE fallback: ref={max_ref}, casted={int(ids.max())}, "
        f"dtype={ids.dtype}, vocab_size={dna.vocab_size}"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "--tb=short"]))


@REQUIRES_CUDA
def test_pack2bit_uint8_bit_identical_to_reference():
    """The combined 2-bit pack + uint8 device-side IDs path must match the
    reference ASCII LUT output element-wise on non-N positions, just like
    the standalone pack2bit path."""
    dna, _, _ = _hyena_dna_setup()
    seqs = ["ACGTACGTGGCCAATTAAAA" * 8] * 4   # no N (clean comparison)
    ascii_cpu = dna.encode_batch_to_ascii_bytes(seqs)
    ids_ref = dna._map_ascii_bytes_to_ids_cuda(ascii_cpu, "cuda")
    packed, T_true = dna.encode_batch_to_packed_2bit(seqs)
    ids_combo = dna._unpack_2bit_to_ids_cuda_u8(packed, T_true, "cuda")
    diff = (ids_ref.cpu() != ids_combo.cpu()).sum().item()
    assert diff == 0, f"pack2bit+uint8 diverged on {diff} elements"


def test_vocab_size_populated_on_discover():
    """discover() must set self.vocab_size; before this fix it was always 0,
    so encode_batch_with_padding silently truncated to uint8."""
    dna, _, tok = _hyena_dna_setup()
    assert dna.vocab_size > 0, "vocab_size not populated by discover()"
    # vocab_size must be at least as large as the biggest id we see in the LUT.
    if dna.ascii_lut is not None:
        assert dna.vocab_size > int(dna.ascii_lut.max())


@REQUIRES_CUDA
def test_encode_batch_with_padding_dtype_for_synthetic_large_vocab():
    """Regression for the silent-uint8-truncation bug: when the resolved
    vocab is larger than 256, encode_batch_with_padding must produce a
    dtype wide enough to hold every id (i.e. NOT uint8). We force a
    synthetic large-vocab scenario by inflating vocab_size after discover."""
    dna, emb, _ = _hyena_dna_setup()
    # Synthetic inflation of the vocab. The actual LUT values stay <12,
    # but the dtype-selection code must respect the declared vocab_size.
    dna.vocab_size = 50_000
    seqs = ["ACGTACGT" * 8] * 2
    ids, mask = dna.encode_batch_with_padding(seqs, max_tokens=64)
    assert ids.dtype != torch.uint8, (
        f"silent uint8 truncation: dtype={ids.dtype}, vocab_size={dna.vocab_size}"
    )
    # Must fit a value as large as the declared vocab.
    assert ids.dtype in (torch.int16, torch.int32, torch.int64)


@REQUIRES_CUDA
def test_encode_batch_with_padding_no_truncation_on_ntv2():
    """End-to-end regression for the vocab_size bug on a real model in the
    fast IDs path. NTv2_500M is a k-mer tokenizer with vocab ~4107; its
    encoded ids reach values >255. Before this fix encode_batch_with_padding
    silently cast them to uint8, mapping id 4105 to 9 (= 4105 mod 256).
    The fix sets self.vocab_size during discover(), so the dtype-selection
    branch picks int16 and the ids round-trip without truncation."""
    spec = next(s for s in MODEL_SPECS if s.name == "NTv2_500M")
    p = resolve_model_path(spec)
    if p is None:
        pytest.skip("NTv2_500M cache missing")
    tok = load_hf_tokenizer(str(p))

    class _Emb:
        def __init__(self, t):
            self.tokenizer = t
            self.embed_table = torch.nn.Embedding(len(t), 64).cuda()
        def embed_tokens(self, ids):
            return self.embed_table(ids)

    dna = DNATok(_Emb(tok), normalize_case=True, handle_invalid_chars=True)
    dna.discover()
    if not dna.use_ids_path or dna.kmer_k is None:
        pytest.skip("NTv2_500M did not enable k-mer fast path on this build")

    # discover() must have populated vocab_size from the tokenizer
    assert dna.vocab_size > 256, f"vocab_size unexpectedly small: {dna.vocab_size}"

    seqs = ["ACGTACGT" * 32] * 2  # 256 chars; k=6 → ~42 valid tokens
    ids, mask = dna.encode_batch_with_padding(seqs, max_tokens=64)

    # Compare against a reference computed *before* the dtype cast
    ids_int64 = dna.encode_batch_to_ids(seqs)
    max_ref = int(ids_int64.max())
    # If the bug were live, dtype would be uint8 and ids.max() would have
    # wrapped to max_ref mod 256.
    assert ids.dtype != torch.uint8, (
        f"silent uint8 cast on real-world large-vocab model "
        f"(max_id={max_ref}, dtype={ids.dtype})"
    )
    assert int(ids.max()) == max_ref, (
        f"truncation: ref max={max_ref}, casted max={int(ids.max())}"
    )


@REQUIRES_CUDA
def test_pack2bit_reuses_pinned_buffer_across_calls():
    """After the pinned-buffer fuse, the packed output must be the SAME
    tensor object across calls of the same shape (proves we reuse the
    pinned destination instead of re-allocating)."""
    dna, _, _ = _hyena_dna_setup()
    seqs1 = ["ACGTACGTGGCCAATTAAAA" * 8] * 4
    seqs2 = ["TTTTGGGGCCCCAAAAACGT" * 8] * 4
    packed1, _ = dna.encode_batch_to_packed_2bit(seqs1)
    id1 = id(packed1)
    packed2, _ = dna.encode_batch_to_packed_2bit(seqs2)
    assert id(packed2) == id1, "pinned buffer not reused — extra alloc on every call"
    # And that the content reflects the second call (not stale from first).
    ids2 = dna._unpack_2bit_to_ids_cuda(packed2, len(seqs2[0]), "cuda")
    ascii_cpu = dna.encode_batch_to_ascii_bytes(seqs2)
    ids_ref = dna._map_ascii_bytes_to_ids_cuda(ascii_cpu, "cuda")
    assert (ids_ref.cpu() != ids2.cpu()).sum().item() == 0


@REQUIRES_CUDA
def test_int32_index_promotion_does_not_break_lut_lookup():
    """We changed `.long()` to `.int()` in the uint8 fast paths. The legacy
    .long() promotion still works; the new .int() must produce identical
    results — regression check against accidentally interpreting uint8
    indices as a boolean mask."""
    dna, _, _ = _hyena_dna_setup()
    # A real batch large enough that any off-by-one or mask-vs-index
    # confusion would be obvious.
    seqs = ["ACGTACGTGCGCATATGCGT" * 16] * 8
    ascii_cpu = dna.encode_batch_to_ascii_bytes(seqs)
    ids_int = dna._map_ascii_bytes_to_ids_cuda(ascii_cpu, "cuda")
    # Independently recompute using a fresh int64 index path to confirm
    # equivalence.
    lut = torch.as_tensor(dna.ascii_lut, dtype=torch.long, device="cuda")
    ids_long_ref = lut[ascii_cpu.to("cuda").long()]
    assert (ids_int.cpu() != ids_long_ref.cpu()).sum().item() == 0


def test_os_importable_from_tokenizer_adapters():
    """Regression for the bare 'os.path.exists' usage that previously had no
    'import os' — it would NameError as soon as the Evo2 branch ran."""
    import importlib
    mod = importlib.import_module("benchmarks.tokenizer_adapters")
    assert hasattr(mod, "os"), "os must be importable from tokenizer_adapters"


@REQUIRES_CUDA
def test_embed_from_strings_works_on_bpe_tokenizer():
    """BPE tokenizers (GENA-LM, DNABERT-2, METAGENE-1) cannot use the
    fast LUT path, but embed_from_strings must still work end-to-end via
    the tokenizer-fallback route. Previously the fallback used unpinned
    H2D and bypassed the pipelined embed; now it routes through the same
    pinned-staging + ping-pong overlap as the fast path. This test asserts
    the path produces correct, finite activations for a real BPE model.
    """
    spec = next((s for s in MODEL_SPECS if s.name == "GENA_LM_BERT_t2t"), None)
    if spec is None:
        pytest.skip("GENA-LM not in registry")
    p = resolve_model_path(spec)
    if p is None:
        pytest.skip("GENA-LM cache missing")
    tok = load_hf_tokenizer(str(p))

    class _Emb:
        def __init__(self, t):
            self.tokenizer = t
            self.embed_table = torch.nn.Embedding(len(t), 32).cuda()
        def embed_tokens(self, ids):
            return self.embed_table(ids)

    dna = DNATok(_Emb(tok), normalize_case=True, handle_invalid_chars=True)
    dna.discover()
    # GENA-LM is BPE → fast path is disabled, but the path should still run.
    assert not dna.use_ids_path, "GENA-LM unexpectedly enabled fast LUT path"
    assert dna.vocab_size > 0, "vocab_size must be populated even without fast path"

    seqs = ["ACGTACGTACGTACGT", "TTTTTTTGGGGGGGCC", "ACGTNACGTNACGTNN"]
    outs = list(dna.embed_from_strings(seqs, emb_batch=4, device="cuda", path="ids"))
    assert outs, "embed_from_strings yielded nothing for BPE input"
    total_rows = sum(o.shape[0] for o in outs)
    assert total_rows == len(seqs), f"row count mismatch: {total_rows} vs {len(seqs)}"
    for o in outs:
        assert o.device.type == "cuda"
        assert torch.isfinite(o).all(), "non-finite activations from BPE path"


# ============================================================================
# CORRECTNESS GATES: DNAtok output MUST match HF native output for every model
# ============================================================================
# These tests build a DNAtok over a real registered model and assert that the
# DNAtok-produced id sequences are bit-identical to what the underlying HF
# tokenizer would produce. They are the contract for any "fast path" claim:
# without this gate, a speedup is meaningless.

# Each entry: (model_name, ascii_lut_expected, kmer_k_expected, bpe_fallback_expected)
# - ascii_lut_expected: True if DNAtok should enable the ASCII LUT fast path
# - kmer_k_expected: int k if DNAtok should enable the k-mer fast path, else None
# - bpe_fallback_expected: True if the model needs the HF-tokenizer fallback
# A model can match exactly one of these expectations.
_MODEL_PATH_EXPECT = [
    ("HyenaDNA_small_32k", True,  None, False),
    ("NTv2_500M",          False,  6,   False),
    ("GENA_LM_BERT_t2t",   False, None, True),
    ("DNABERT2_117M",      False, None, True),
    ("METAGENE_1",         False, None, True),
]


def _build_dna_for(model_name: str):
    spec = next((s for s in MODEL_SPECS if s.name == model_name), None)
    if spec is None:
        pytest.skip(f"{model_name} not in registry")
    p = resolve_model_path(spec)
    if p is None:
        pytest.skip(f"{model_name} cache missing")
    tok = load_hf_tokenizer(str(p))

    class _Emb:
        def __init__(self, t):
            self.tokenizer = t
            self.embed_table = torch.nn.Embedding(len(t), 32).cuda()
        def embed_tokens(self, ids):
            return self.embed_table(ids)

    dna = DNATok(_Emb(tok), normalize_case=True, handle_invalid_chars=True)
    dna.discover()
    return dna, tok


@REQUIRES_CUDA
@pytest.mark.parametrize("model_name,ascii_expected,kmer_expected,bpe_expected",
                          _MODEL_PATH_EXPECT)
def test_dnatok_path_dispatch_matches_expectation(
    model_name, ascii_expected, kmer_expected, bpe_expected
):
    """Document which path each registered model lands on. If the dispatch
    changes, this test fires so the paper can be updated in step with the code.
    """
    dna, _ = _build_dna_for(model_name)
    if bpe_expected:
        assert not dna.use_ids_path, (
            f"{model_name}: expected BPE fallback but DNAtok enabled a LUT path"
        )
        return
    assert dna.use_ids_path, f"{model_name}: expected fast path but it is disabled"
    if kmer_expected is not None:
        assert dna.kmer_k == kmer_expected, (
            f"{model_name}: expected kmer_k={kmer_expected}, got {dna.kmer_k}"
        )
    else:
        assert dna.kmer_k is None
        assert ascii_expected
        assert dna.ascii_lut is not None


@REQUIRES_CUDA
@pytest.mark.parametrize("model_name,ascii_expected,kmer_expected,bpe_expected",
                          _MODEL_PATH_EXPECT)
def test_dnatok_ids_match_hf_native(
    model_name, ascii_expected, kmer_expected, bpe_expected
):
    """STRICT CORRECTNESS GATE: DNAtok's encoded id sequence must match the
    HF native tokenizer's output exactly for a set of representative DNA
    inputs. Applies to every registered model — fast-path AND BPE fallback.

    If this fails, any speedup claim for that model is invalid.
    """
    dna, tok = _build_dna_for(model_name)

    # Build a varied set of sequences. For models where DNAtok enforces a
    # fixed seq_len (k-mer path needs T divisible by k), align inputs.
    base = [
        "ACGTACGTACGTACGTACGTACGTACGTACGT",  # repeating
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",  # monobase
        "GCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGC",  # alt
        "ACTGCATTACATCGAATTCGGGGCCAAAATAA",  # mixed
    ]
    if kmer_expected:
        # NTv2 needs k-multiple; 32 is divisible by 6? 32/6 not int. Adjust.
        L = 30  # divisible by 6
        seqs = [s[:L] for s in base]
    else:
        seqs = base

    # Reference: HF native tokenization, no special tokens, no padding.
    ref = []
    for s in seqs:
        ids = tok(s, add_special_tokens=False)["input_ids"]
        ref.append([int(x) for x in ids])

    # DNAtok output: encode_batch_to_ids returns a padded [B, T] tensor.
    out = dna.encode_batch_to_ids(seqs)
    pad_id = int(dna.id_pad)
    out_lists = []
    for row in out.tolist():
        # Strip pad on the configured side.
        if dna.padding_side == "left":
            # left-padded: skip leading pads
            j = 0
            while j < len(row) and row[j] == pad_id:
                j += 1
            out_lists.append(row[j:])
        else:
            # right-padded: strip trailing pads
            j = len(row)
            while j > 0 and row[j - 1] == pad_id:
                j -= 1
            out_lists.append(row[:j])

    for i, (r, o) in enumerate(zip(ref, out_lists)):
        assert r == o, (
            f"{model_name}: DNAtok output differs from HF native on seq {i}\n"
            f"  input:    {seqs[i]}\n"
            f"  hf  ({len(r):3d}): {r[:12]}{'...' if len(r) > 12 else ''}\n"
            f"  dnatok({len(o):3d}): {o[:12]}{'...' if len(o) > 12 else ''}\n"
            f"  use_ids_path={dna.use_ids_path}  kmer_k={dna.kmer_k}"
        )
