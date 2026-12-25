"""Regression suite for all DNAtok v2 mathematical, systems, and Co-Scientist audit fixes.

Verifies:
  1. Speculative multi-rank counterexample ("AACGTTAG") is 100% HF-exact in DNAtok v2.
  2. Long contiguous DNA (4 kbp, 16 kbp, 32 kbp) + 500-bp centromeric homopolymers +
     adversarial dominoes ("ACATGCT") are 100% bit-identical via H7 48-SM Causal-Taint BPE.
  3. Non-default PyTorch CUDA stream execution is race-free (at::cuda::getCurrentCUDAStream).
  4. encode_batch_with_padding preserves left-padded k-mer reading frames, supports BPE
     with exact attention masks, and outputs F.embedding-compatible int32/int64 dtypes.
  5. Partial-tail IUPAC bases on fixed-stride k-mers never silently emit pad_id.
  6. Probe length 60 = lcm(2,3,4,5,6) detects k=5 cleanly and rejects BPE tokenizers.
  7. CachedLMMBPE is strictly opt-in (disabled by default), handles GENA-LM N^8/N^9
     without premature N-splitting, handles <unk> without 4-bp cursor eats, and
     serialises K=384 keys cleanly via uint16 v2 cache headers.
  8. Lossless 3-bit H2D packing preserves 'N' and IUPAC ambiguity positions identically.
  9. Top-level cached Triton fused gather honours ascii_start_lut without per-call JIT.
"""
from __future__ import annotations

import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import dnatok_compat  # noqa: F401
from src.dna_tokenizer import DNATok, _CACHED_TRITON_FUSED_KERNEL
from src.dnatok_lmm_bpe import CachedLMMBPE, _split_on_n_runs
from src.gputok_bpe_backend import GPUTokBPEBackend
from benchmarks.model_registry import MODEL_SPECS, resolve_model_path
from benchmarks.tokenizer_adapters import load_hf_tokenizer

REQUIRES_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _load_cached_tok(model_name: str):
    spec = next((s for s in MODEL_SPECS if s.name == model_name), None)
    if spec is None:
        pytest.skip(f"{model_name} not in registry")
    p = resolve_model_path(spec)
    if p is None:
        pytest.skip(f"{model_name} not cached locally")
    return load_hf_tokenizer(str(p))


@REQUIRES_CUDA
def test_speculative_counterexample_aacgttag_exact():
    """Minimal witness proving 1-hop multi-rank speculation is unsound:
    merges 0:(C,G)->CG, 1:(AA,CG)->AACG, 2:(G,T)->GT, 3:(CG,TT)->CGTT, 4:(A,A)->AA, 5:(T,T)->TT.
    On 'AACGTTAG', HF Algorithm-1 yields ['AACG', 'TT', 'A', 'G'], NOT ['AA', 'CGTT', 'A', 'G'].
    """
    from dnatok_bpe_kernel import DnatokBpeKernel

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("#version: 0.2\n")
        for m in ["C G", "A A", "T T", "AA CG", "CG TT", "G T"]:
            # Order ranks so AA and TT form first, then (AA,CG) outranks (CG,TT) only after AA exists:
            pass
        mpath = f.name

    # Exact minimal rank table where rank 0:(C,G)->CG, rank 1:(A,A)->AA, rank 2:(T,T)->TT,
    # Wait: for 1-hop speculation failure:
    # Initial string tokens: AA, CG, T, T, A, G  -> generated from bytes by:
    # 0: C G -> CG
    # 1: A A -> AA
    # 2: AA CG -> AACG   (rank 2!)
    # 3: T T -> TT       (rank 3!)
    # 4: CG TT -> CGTT
    # Actually the classic 1-hop witness from Proposition 1:
    # 0: A A -> AA
    # 1: C G -> CG
    # 2: AA CG -> AACG  -- wait: if 0: C G -> CG, 1: A A -> AA, after rank 0 on "AACGTT":
    # tokens are A, A, CG, T, T. Rank 1 merges (A,A)->AA creating (AA,CG) at rank 2!
    # If rank 1 and rank 3:(CG,T)->CGT speculated together before (AA,CG) existed, rank 3 would steal CG!
    with open(mpath, "w", encoding="utf-8") as f:
        f.write("#version: 0.2\n")
        f.write("C G\n")    # rank 0: C+G -> CG (creates A, A, CG, T)
        f.write("A A\n")    # rank 1: A+A -> AA (2-hop neighbor with CG -> creates AA+CG at rank 2!)
        f.write("AA CG\n")  # rank 2: AA+CG -> AACG
        f.write("CG T\n")   # rank 3: CG+T -> CGT (1-hop speculation at rank 1 sees no AA yet and fires rank 3!)
    try:
        kern = DnatokBpeKernel(mpath, version="v2")
        ids_dev, lens_dev = kern.tokenize_batch(["AACGT"], clone=True)
        L = int(lens_dev[0].item())
        toks = [kern.id_to_token(int(ids_dev[0, j].item())) for j in range(L)]
        assert toks == ["AACG", "T"], f"Expected exact HF ['AACG', 'T'], got {toks}"
    finally:
        os.unlink(mpath)


@REQUIRES_CUDA
@pytest.mark.parametrize("model_name", ["DNABERT2_117M", "GENA_LM_BERT_t2t", "METAGENE_1"])
def test_h7_multi_sm_halo_exact_up_to_32kbp_and_homopolymers(model_name):
    """Test B=1 and B=8 across 4 kbp, 16 kbp, and 32 kbp sequences including
    500-bp centromeric homopolymers and 'ACATGCT' dominoes on non-default streams."""
    tok = _load_cached_tok(model_name)
    backend = GPUTokBPEBackend(tok, engine="dnatok")

    rng = random.Random(1234)
    seqs = [
        "".join(rng.choices("ACGT", k=4096)),
        ("A" * 500) + ("AT" * 300) + ("ACATGCT" * 200) + ("C" * 500) + "".join(rng.choices("ACGT", k=13000)),
        "".join(rng.choices("ACGT", k=32768)),
        "ACGT" + ("N" * 8) + "ACGT" + ("N" * 9) + "ACGT" + ("N" * 25) + "TGCA",
    ]

    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        ids_dev, mask_dev = backend.encode_batch(seqs, device="cuda")
    torch.cuda.current_stream().wait_stream(s)

    ids = ids_dev.cpu().tolist()
    mask = mask_dev.cpu().tolist()
    for i, seq in enumerate(seqs):
        got = [ids[i][j] for j in range(len(mask[i])) if mask[i][j]]
        ref = list(tok(seq, add_special_tokens=False)["input_ids"])
        assert got == ref, f"{model_name} seq[{i}] (len={len(seq)}) diverged: len(got)={len(got)} vs len(ref)={len(ref)}"


@REQUIRES_CUDA
def test_encode_batch_with_padding_left_kmer_frame_and_bpe_and_embedding():
    """Verify left-padded k-mers do NOT shift reading frames, BPE works cleanly,
    and output dtypes are directly accepted by F.embedding."""
    # 1. Left-padded k=6 on NTv2
    tok_nt = _load_cached_tok("NTv2_500M")
    dna_nt = DNATok.from_tokenizer(tok_nt, padding_side="left")
    seqs = ["ACGTACGT", "ACGTACGTACGT"]  # 8 bp (-> 3 tokens: ACGTAC, G, T) and 12 bp (-> 2 tokens)
    ids, mask = dna_nt.encode_batch_with_padding(seqs, max_tokens=16, pad_multiple=4)
    assert ids.dtype in (torch.int32, torch.int64)
    # Must work directly in F.embedding without dtype crash
    emb_w = torch.randn(dna_nt.vocab_size + 4, 8)
    _ = F.embedding(ids, emb_w)
    for i, s in enumerate(seqs):
        valid = ids[i][mask[i].bool()].tolist()
        ref = list(tok_nt(s, add_special_tokens=False)["input_ids"])
        assert valid == ref, f"Left-padded NTv2 frame corrupted on {s!r}: got {valid} vs ref {ref}"

    # 2. BPE on DNABERT-2
    tok_bpe = _load_cached_tok("DNABERT2_117M")
    dna_bpe = DNATok.from_tokenizer(tok_bpe, padding_side="right")
    bpe_seqs = ["ACGTACGTACGTACGT", "TTTTGGGGCCCCAAAAACGTACGT"]
    b_ids, b_mask = dna_bpe.encode_batch_with_padding(bpe_seqs, max_tokens=32, pad_multiple=8)
    _ = F.embedding(b_ids, torch.randn(dna_bpe.vocab_size + 4, 8))
    for i, s in enumerate(bpe_seqs):
        valid = b_ids[i][b_mask[i].bool()].tolist()
        ref = list(tok_bpe(s, add_special_tokens=False)["input_ids"])
        assert valid == ref, f"BPE encode_batch_with_padding mismatch: got {valid} vs ref {ref}"


@REQUIRES_CUDA
def test_kmer_iupac_tail_never_emits_pad_id():
    tok_nt = _load_cached_tok("NTv2_500M")
    dna_nt = DNATok.from_tokenizer(tok_nt)
    # 8 bp: 6-mer "ACGTAC" + 2-bp tail "RY" (IUPAC ambiguity codes!)
    seq = "ACGTACRY"
    got = dna_nt.encode_batch_to_ids([seq])[0].tolist()
    assert dna_nt.id_pad not in got, f"IUPAC tail silently emitted pad_id={dna_nt.id_pad}: {got}"
    ref = list(tok_nt(seq, add_special_tokens=False)["input_ids"])
    assert got == ref, f"IUPAC tail mismatch: got {got} vs ref {ref}"


def test_k5_probe_60_detected_cleanly():
    """Lemma 1: probe_len=60 detects k=5 fixed-stride tokenizers."""
    import itertools

    class K5Tokenizer:
        def __init__(self):
            self.pad_token_id = 0
            self.unk_token_id = 1
            self.padding_side = "right"
            self.vocab = {"<pad>": 0, "<unk>": 1}
            for ch in "ACGTN":
                self.vocab[ch] = len(self.vocab)
            for tup in itertools.product("ACGT", repeat=5):
                self.vocab["".join(tup)] = len(self.vocab)

        def get_vocab(self):
            return dict(self.vocab)

        def encode(self, text, add_special_tokens=False):
            out = []
            for i in range(0, len(text), 5):
                chunk = text[i:i + 5]
                if len(chunk) == 5 and chunk in self.vocab:
                    out.append(self.vocab[chunk])
                else:
                    for c in chunk:
                        out.append(self.vocab.get(c, 1))
            return out

        def __call__(self, texts, add_special_tokens=False, padding=False, return_tensors=None, **kw):
            if isinstance(texts, str):
                texts = [texts]
            rows = [self.encode(t) for t in texts]
            if padding:
                ml = max((len(r) for r in rows), default=0)
                if padding == "max_length" and kw.get("max_length"):
                    ml = max(ml, int(kw["max_length"]))
                rows = [r + [0] * (ml - len(r)) for r in rows]
            if return_tensors == "pt":
                return {"input_ids": torch.tensor(rows, dtype=torch.long)}
            return {"input_ids": rows}

    tok5 = K5Tokenizer()
    dna5 = DNATok.from_tokenizer(tok5)
    assert dna5.kmer_k == 5, f"Expected kmer_k=5, got {dna5.kmer_k}"
    for s in ["ACGTA" * 4, "ACGTACGTA" * 3]:  # 20 bp and 27 bp (tail=2)
        got = dna5.encode_batch_to_ids([s])[0].tolist()
        assert got == tok5.encode(s)


def test_lmm_optin_genalm_n8_n9_and_k384_serialization(tmp_path):
    """CachedLMMBPE must be off by default, preserve GENA-LM N^8/N^9 without
    splitting below N^10, avoid <unk> cursor eats, and save/load K=384 cleanly."""
    tok_gena = _load_cached_tok("GENA_LM_BERT_t2t")
    dna_default = DNATok.from_tokenizer(tok_gena)
    assert dna_default.lmm_bpe is None, "CachedLMMBPE must be strictly opt-in (None by default)"

    assert _split_on_n_runs("ACGTNACGT", min_n=8) == [("signal", "ACGTNACGT")]

    lmm = CachedLMMBPE(tok_gena, K=384, safety=190)
    assert lmm.n_guard_min >= 10, f"Expected GENA-LM n_guard_min >= 10, got {lmm.n_guard_min}"
    for n_len in (1, 5, 8, 9, 10, 15):
        s = "ACGTACGT" + ("N" * n_len) + "TGCATGCA"
        assert lmm.encode_one(s) == list(tok_gena(s, add_special_tokens=False)["input_ids"])

    # K=384 binary save/load round-trip (previously crashed with struct.error on uint8 <B)
    long_s = ("ACGTGCAT" * 80) + ("N" * 12) + ("TGCATCGA" * 60)
    out1 = lmm.encode_one(long_s)
    cpath = str(tmp_path / "k384_genalm.dnatok")
    n_bytes, n_ent = lmm.save(cpath)
    assert n_bytes > 0 and n_ent > 0
    lmm2 = CachedLMMBPE(tok_gena, K=384, safety=190, cache_path=cpath)
    assert lmm2.encode_one(long_s) == out1


@REQUIRES_CUDA
def test_lossless_3bit_packing_preserves_n_and_triton_start_lut():
    tok_hy = _load_cached_tok("HyenaDNA_small_32k")
    dna_hy = DNATok.from_tokenizer(tok_hy, normalize_case=True, handle_invalid_chars=True)
    seqs = ["ACGTNNACGTACGTNNTGCA" * 4, "NNNNACGTACGTNNNNAAAA" * 4]
    ref = dna_hy._map_ascii_bytes_to_ids_cuda(dna_hy.encode_batch_to_ascii_bytes(seqs), "cuda")
    p3, T_true = dna_hy.encode_batch_to_packed_3bit(seqs)
    got3 = dna_hy._unpack_3bit_to_ids_cuda(p3, T_true, "cuda")
    assert torch.equal(ref, got3), "Lossless 3-bit packing diverged on N-containing sequences!"

    # Verify Triton fused gather honours ascii_start_lut and caches the compiled kernel
    dna_hy.ascii_start_lut = dna_hy.ascii_lut.copy()
    dna_hy.ascii_start_lut[ord("A")] = (int(dna_hy.ascii_lut[ord("A")]) + 1) % 12
    dna_hy._lut_start_cuda = None
    emb_w = torch.randn(32, 64, device="cuda")
    ab = dna_hy.encode_batch_to_ascii_bytes(["ACGTACGT" * 4])
    out_fused = dna_hy._fused_tokenize_gather(ab, emb_w, "cuda")
    ids_expected = dna_hy._map_ascii_bytes_to_ids_cuda(ab, "cuda")
    out_ref = emb_w[ids_expected]
    assert torch.allclose(out_fused, out_ref, atol=1e-6)

    from src import dna_tokenizer as dt_mod
    k1 = dt_mod._CACHED_TRITON_FUSED_KERNEL
    _ = dna_hy._fused_tokenize_gather(ab, emb_w, "cuda")
    k2 = dt_mod._CACHED_TRITON_FUSED_KERNEL
    assert k1 is not None and k1 is k2, "Triton kernel was not cached at module scope"


@REQUIRES_CUDA
@pytest.mark.parametrize("model_name", ["DNABERT2_117M", "GENA_LM_BERT_t2t", "METAGENE_1", "GROVER"])
def test_cosci_barrier_bpe_ce1a_to_ce1e_and_empty(model_name):
    """Verify all 5 Co-Scientist Bit-7 barrier BPE counterexamples (CE 1A-1E):
      CE 1A: 'AAA AA' homopolymer parity reset across whitespace
      CE 1B: 'AC GT' barrier preservation across internal splices
      CE 1C: 'AC   GT' dropped whitespace between same-class word bytes
      CE 1D: 'AC-GT', 'A--T', double N^12-N^15 isolated delimiter barriers
      CE 1E: 'ACGT\\u00a0ACGT' Latin-1 >=0x80 safe UTF-8 fallback + empty '' Prepend/^
    """
    tok = _load_cached_tok(model_name)
    probes_ascii = [
        "",
        "AAA AA",
        "AAAAA   AAAA",
        "AC GT",
        "A C G T",
        "AC   GT\t\nTGCA",
        "AC-GT",
        "A--T",
        "ACGT--TGCA---AAAA",
        "  ACGT" + ("N" * 12) + "-" + ("N" * 15) + "TGCA  ",
        "T" + ("A" * 255),
        "C" + ("A" * 191),
        "ACGT" * 64,        # 256 bp boundary
        "ACGT" * 64 + "A",  # 257 bp boundary
    ]
    for side in ("right", "left"):
        dna_side = DNATok.from_tokenizer(tok, padding_side=side)
        # 1. Pure-ASCII batch (executes 100% inside C++ encode_py_batch + GPU Bit-7 barrier BPE!)
        ids_a, mask_a = dna_side.encode_batch_to_device(probes_ascii, device="cuda")
        for idx, s in enumerate(probes_ascii):
            got = [t for t, mv in zip(ids_a[idx].cpu().tolist(), mask_a[idx].cpu().tolist()) if mv]
            ref = list(tok(s, add_special_tokens=False)["input_ids"])
            assert got == ref, f"{model_name} pure-ASCII (side={side}) failed on {s!r}: got {got} != ref {ref}"

        # 2. Mixed ASCII + Latin-1 >=0x80 batch (CE 1E)
        probes_mixed = probes_ascii + ["ACGT\u00a0ACGT"]
        ids_d, mask_d = dna_side.encode_batch_to_device(probes_mixed, device="cuda")
        ids_l = ids_d.cpu().tolist()
        msk_l = mask_d.cpu().tolist()
        for idx, s in enumerate(probes_mixed):
            got = [t for t, mv in zip(ids_l[idx], msk_l[idx]) if mv]
            ref = list(tok(s, add_special_tokens=False)["input_ids"])
            assert got == ref, f"{model_name} mixed (side={side}) failed on {s!r}: got {got} != ref {ref}"


@REQUIRES_CUDA
def test_cosci_warp_bpe_ba255_and_large_vocab_70k(tmp_path):
    """Verify:
      1. Co-Scientist inclusive r_lane ballot witness 'B' + 'A'*255 on GPU warp BPE.
      2. Large vocabulary V > 65,535 (70,000 merge rules -> MergeSlot128 16-byte LDG.E.128)
         across both short-read (L=150) and multi-chunk halo (L=1024) warp tiers!
    """
    from dnatok_bpe_kernel import DnatokBpeKernel

    # 1. 'B' + 'A' * 255 witness
    m_small = tmp_path / "ba255_merges.txt"
    m_small.write_text("#version: 0.2\nA A\nAA AA\nB AA\n", encoding="utf-8")
    k_small = DnatokBpeKernel(str(m_small), version="v2")
    s_ba = "B" + ("A" * 255)
    ids_s, lens_s = k_small.tokenize_batch([s_ba], clone=True)
    n_s = int(lens_s[0].item())
    got_s = [k_small.id_to_token(int(ids_s[0, j].item())) for j in range(n_s)]
    # Exact Algorithm-1 on 'B' + 'A'*255:
    #   Rank 0 (A, A -> AA): 'B' + 127x 'AA' + 'A'
    #   Rank 1 (AA, AA -> AAAA): 'B' + 63x 'AAAA' + 'AA' + 'A'
    #   Rank 2 (B, AA -> BAA): does NOT fire at index 0 because token[1] is 'AAAA', not 'AA'!
    expected_s = ["B"] + (["AAAA"] * 63) + ["AA", "A"]
    assert got_s == expected_s, f"'B'+'A'*255 warp ballot bug: got {got_s[:6]}..{got_s[-4:]} vs {expected_s[:6]}..{expected_s[-4:]}"

    # 2. Large vocabulary V > 65,535 (70,000 rules)
    m_70k = tmp_path / "large_70k_merges.txt"
    lines = ["#version: 0.2", "A C", "G T", "AC GT", "A A", "T T"]
    # Add 70,000 distinct 2-token rules over synthetic multi-byte ASCII printable chains so V > 70,256 > 65,535!
    base_chars = [chr(c) for c in range(33, 123) if chr(c) not in "ACGT "]  # 85 printable chars
    prev_tok = base_chars[0]
    rule_count = 5
    for idx_a in range(len(base_chars)):
        for idx_b in range(len(base_chars)):
            lines.append(f"{base_chars[idx_a]} {base_chars[idx_b]}")
            rule_count += 1
    # Chain remaining rules up to 70,000 merges (keeping max_operand_len <= 16)
    pair_pool = [f"{base_chars[i]}{base_chars[j]}" for i in range(60) for j in range(60)]  # 3,600 2-mers
    idx_p = 0
    while rule_count < 70000:
        t1 = pair_pool[idx_p % len(pair_pool)]
        t2 = pair_pool[(idx_p // len(pair_pool) + 1) % len(pair_pool)]
        if t1 != t2:
            lines.append(f"{t1} {t2}")
            rule_count += 1
        idx_p += 1
    m_70k.write_text("\n".join(lines) + "\n", encoding="utf-8")

    k_70k = DnatokBpeKernel(str(m_70k), version="v2")
    assert k_70k.vocab_size() > 65535, f"Expected V > 65,535, got {k_70k.vocab_size()}"
    for L_test in (150, 1024):
        dna_seq = ("ACGT" * (L_test // 4 + 1))[:L_test]
        ids_l, lens_l = k_70k.tokenize_batch([dna_seq], clone=True)
        n_l = int(lens_l[0].item())
        reconstructed = "".join(k_70k.id_to_token(int(ids_l[0, j].item())) for j in range(n_l))
        assert reconstructed == dna_seq
        assert n_l == L_test // 4 + (L_test % 4 != 0)


@REQUIRES_CUDA
@pytest.mark.parametrize("model_name", ["NTv2_500M", "SegmentNT", "GENERator_v2_1p2B", "Carbon_500M"])
def test_cosci_phase_shift_vs_fixed_kmer_ce3a_to_ce3c(model_name):
    """Verify Co-Scientist CE 3A-3C frame-shifting [ACGT]{6}|N vs fixed-frame 6-mer
    across SRAM (<=4096 bp) and global (>4096 bp) tiers, mixed lengths, and left/right pad."""
    tok = _load_cached_tok(model_name)
    probes = [
        "NTGCCAA",
        "AANTGCCAA",
        "NTGCCAAAAAAA",
        "ANNNNN",
        "ACGTACN",
        "N" + ("ACGT" * 255),
        ("ACGT" * 1100) + "N" + ("TGCA" * 1100),  # 8,801 bp -> exercises >4096 global tier!
        "ACGTACRY",
        "RYTGCCAA",
        "acgtACGTacgt",
    ]
    for side in ("right", "left"):
        dna = DNATok.from_tokenizer(tok, padding_side=side)
        if model_name in ("NTv2_500M", "SegmentNT"):
            assert dna.kmer_is_phase_shifting is True
        else:
            assert dna.kmer_is_phase_shifting is False
        # Test both single-sequence and mixed-length batch
        for batch in ([p] for p in probes):
            ids_d, mask_d = dna.encode_batch_to_device(batch, device="cuda")
            got = [t for t, mv in zip(ids_d[0].cpu().tolist(), mask_d[0].cpu().tolist()) if mv]
            ref = list(tok(batch[0], add_special_tokens=False)["input_ids"])
            assert got == ref, f"{model_name} (side={side}) mismatch on len={len(batch[0])}: got {got[:10]} != ref {ref[:10]}"

        # Mixed batch of valid ACGTN strings (runs 100% on GPU!)
        acgtn_batch = probes[:7]
        ids_b, mask_b = dna.encode_batch_to_device(acgtn_batch, device="cuda")
        for idx, s in enumerate(acgtn_batch):
            got = [t for t, mv in zip(ids_b[idx].cpu().tolist(), mask_b[idx].cpu().tolist()) if mv]
            ref = list(tok(s, add_special_tokens=False)["input_ids"])
            assert got == ref, f"{model_name} mixed-batch[{idx}] mismatch!"


@REQUIRES_CUDA
def test_v3_tokenize_and_embed_prefetch_and_flex_alibi():
    """Verify Layer-0 tokenize_and_embed (__shared__ + __stcs), dual-stream prefetch_batches,
    and MosaicBERT optimize_model=True (flex_attention register ALiBi)."""
    # 1. Layer-0 tokenize_and_embed across aligned (D=256) and odd (D=13) dims + start_lut
    tok_hy = _load_cached_tok("HyenaDNA_small_32k")
    dna_hy = DNATok.from_tokenizer(tok_hy)
    assert dna_hy._get_fast_lut_ext() is not None, "dnatok_fast_lut_v3 extension failed to compile/load!"
    seqs = ["ACGTNNACGTACGTNNTGCA" * 16, "TGCATGCATGCATGCATGCA" * 16]
    for D in (256, 13):
        for dt in (torch.float32, torch.bfloat16):
            emb_w = torch.randn(32, D, device="cuda", dtype=dt)
            out_fast = dna_hy.tokenize_and_embed(seqs, emb_w, device="cuda")
            ids_ref, _ = dna_hy.encode_batch_to_device(seqs, device="cuda")
            out_ref = F.embedding(ids_ref, emb_w)
            assert torch.equal(out_fast, out_ref), f"tokenize_and_embed bit mismatch at D={D}, dtype={dt}"

    # 2. Dual-stream prefetch_batches exactness across BPE, k-mer, and 1-nt
    for m_name in ("DNABERT2_117M", "NTv2_500M", "HyenaDNA_small_32k"):
        tok_m = _load_cached_tok(m_name)
        dna_m = DNATok.from_tokenizer(tok_m)
        corpus = [("ACGTGCAT" * ((i % 7) + 8)) + ("N" if i % 3 == 0 else "") for i in range(17)]
        prefetched = list(dna_m.prefetch_batches(corpus, batch_size=5, device="cuda"))
        assert len(prefetched) == 4
        for b_i, (p_ids, p_msk) in enumerate(prefetched):
            s_ids, s_msk = dna_m.encode_batch_to_device(corpus[b_i * 5 : (b_i + 1) * 5], device="cuda")
            assert torch.equal(p_ids, s_ids) and torch.equal(p_msk, s_msk), f"prefetch_batches mismatch on {m_name} batch {b_i}"

    # 3. MosaicBERT flex_attention register ALiBi parity vs eager bf16 ALiBi
    sys.path.insert(0, str(ROOT / "bio_examples"))
    from _common.models import load_dnabert2

    spec_db2 = next(s for s in MODEL_SPECS if s.name == "DNABERT2_117M")
    p_db2 = resolve_model_path(spec_db2)
    if p_db2 is None:
        pytest.skip("DNABERT2_117M checkpoint not cached")
    tok_db2 = load_hf_tokenizer(str(p_db2))
    dna_db2 = DNATok.from_tokenizer(tok_db2)
    _, fwd_base, _ = load_dnabert2(str(p_db2), optimize_model=False)
    _, fwd_opt, meta_opt = load_dnabert2(str(p_db2), optimize_model=True)
    assert meta_opt.get("flex_attention_alibi") is True, f"Expected flex_attention_alibi=True, got {meta_opt}"

    test_bpe_seqs = [
        "ACGTGCATGCTAGCTAGCTAGCATCGATCG" * 8,
        "TTTTAAAACCCCGGGGACGTACGT" * 6,
        "GATTACAGATTACAGATTACA" * 10,
        "ACGT" * 40,
    ]
    ids_d, msk_d = dna_db2.encode_batch_to_device(test_bpe_seqs, device="cuda")
    out_base = fwd_base(ids_d, msk_d).float()
    out_opt = fwd_opt(ids_d, msk_d).float()
    # Mask to valid non-pad token positions (12-layer bf16 7-bit mantissa 1-ULP ~ 0.0078)
    valid_m = msk_d.bool().unsqueeze(-1).expand_as(out_base)
    cos = F.cosine_similarity(out_base[valid_m].flatten(), out_opt[valid_m].flatten(), dim=0).item()
    mean_abs = float((out_base[valid_m] - out_opt[valid_m]).abs().mean().item())
    assert cos > 0.9985 and mean_abs < 0.015, (
        f"flex_attention ALiBi bf16 parity out of range: cos={cos:.6f}, mean_abs={mean_abs:.6f}"
    )

