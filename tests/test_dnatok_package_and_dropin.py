"""Comprehensive test suite for the `dnatok` Python package:
  1. 1-line zero-call-site-change Hugging Face drop-in (`dnatok.accelerate`):
     - `isinstance(accel, type(tok))` & `BatchEncoding` output identity
     - Live mutable attributes (`padding_side='left'`, `truncation_side='left'`,
       `pad_token_id`, `model_max_length`)
     - `pickle.dumps`/`loads` serialization (required by `datasets.Dataset.map`
       and multiprocess `DataLoader`)
     - `return_tensors=None` (1D single str vs 2D List[List[int]]), `'np'`, `'pt'`
     - `add_special_tokens=True` vs `False` (CLS/SEP/BOS/EOS/<dna>)
     - Post-tokenization `truncation=True` + `max_length` (left & right, never
       pre-truncating raw BPE characters!)
     - `padding=True/'longest'/'max_length'/False` + `pad_to_multiple_of` +
       `ValueError` on unequal unpadded tensor requests
     - Added-token substring preservation (`[MASK]`, `<+>`)
     - Auxiliary fields (`token_type_ids`, `special_tokens_mask`, `length`)
     - Anytime-valid Clopper-Pearson online parity auditor (`audit_rate`)
  2. Self-certifying SHA-256 structural & empirical parity certificates
     (`dnatok.certify` & CLI `dnatok certify`)
  3. Zero-dependency `mmap` FASTA & VCF Ref/Alt variant-window streamers
     (`dnatok.io.FastaWindowStream` & `VcfRefAltStream`, including multi-line
     `.fa` + `.fai`, `-` strand case-preserving IUPAC reverse-complement, and
     centered SNV + insertion + deletion splicing).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent, _HERE.parent / "src"):
    if (_p / "dna_tokenizer.py").is_file() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import dnatok
from dnatok.io import FastaWindowStream, IndexedFastaMmap, VcfRefAltStream, reverse_complement_ascii


def _build_synthetic_hf_bpe_tokenizer():
    """Build a real in-memory Hugging Face `PreTrainedTokenizerFast` DNA BPE
    tokenizer with `[CLS]..[SEP]` post-processing and `[MASK]` added token so
    all package tests run offline on both CPU laptops and GPU servers."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast

    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "[MASK]": 4,
        "A": 5,
        "C": 6,
        "G": 7,
        "T": 8,
        "N": 9,
        "AC": 10,
        "GT": 11,
        "AA": 12,
        "ACGT": 13,
        "AAAA": 14,
        "TG": 15,
        "CA": 16,
        "TGCA": 17,
    }
    merges = [
        ("A", "C"),
        ("G", "T"),
        ("A", "A"),
        ("AC", "GT"),
        ("AA", "AA"),
        ("T", "G"),
        ("C", "A"),
        ("TG", "CA"),
    ]
    tok_obj = Tokenizer(BPE(vocab=vocab, merges=merges, unk_token="[UNK]"))
    tok_obj.pre_tokenizer = Whitespace()
    tok_obj.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_max_length=512,
    )


def _build_synthetic_kmer_tokenizer():
    """Build an in-memory fixed-frame 3-mer `PreTrainedTokenizerFast`."""
    import itertools
    from tokenizers import Regex, Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Split
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<unk>": 1, "<cls>": 2}
    for r in (3, 2, 1):
        for tup in itertools.product("ACGTN", repeat=r):
            w = "".join(tup)
            if w not in vocab:
                vocab[w] = len(vocab)
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Split(Regex("[ACGTN]{1,3}"), behavior="isolated")
    return PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        unk_token="<unk>",
        pad_token="<pad>",
        cls_token="<cls>",
    )


def test_hf_dropin_isinstance_pickle_and_mutability():
    base_tok = _build_synthetic_hf_bpe_tokenizer()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    accel = dnatok.accelerate(base_tok, device=dev, audit_rate=1.0)

    # 1. Exact isinstance & auxiliary methods
    assert isinstance(accel, type(base_tok))
    assert accel.vocab_size == base_tok.vocab_size
    assert len(accel) == len(base_tok)

    # 2. Pickle round-trip (required by datasets.Dataset.map / DataLoader spawn)
    blob = pickle.dumps(accel)
    restored = pickle.loads(blob)
    assert isinstance(restored, type(base_tok))

    seqs = ["ACGTAAAATGCA", "ACGTTGCA", "AAAAACGTACGTAAAATGCA", "AAA AA AC GT"]

    # 3. Exact parity across add_special_tokens={True, False}, padding modes, and live left-padding mutation!
    for sp_flag in (True, False):
        for pad_side in ("right", "left"):
            base_tok.padding_side = pad_side
            accel.padding_side = pad_side
            for pad_mode in (True, "max_length"):
                kw = dict(add_special_tokens=sp_flag, padding=pad_mode, max_length=16 if pad_mode == "max_length" else None, pad_to_multiple_of=8)
                got_pt = accel(seqs, return_tensors="pt", return_special_tokens_mask=True, **kw)
                ref_pt = base_tok(seqs, return_tensors="pt", return_special_tokens_mask=True, **kw)
                assert set(got_pt.keys()) == set(ref_pt.keys())
                for k in ref_pt.keys():
                    assert torch.equal(got_pt[k].cpu().long(), ref_pt[k].cpu().long()), f"Mismatch on {k} ({sp_flag}, {pad_side}, {pad_mode})"

                got_np = accel(seqs, return_tensors="np", **kw)
                ref_np = base_tok(seqs, return_tensors="np", **kw)
                assert np.array_equal(got_np["input_ids"], ref_np["input_ids"])
                assert np.array_equal(got_np["attention_mask"], ref_np["attention_mask"])

    # 4. Post-tokenization truncation (right and left truncation_side!)
    for trunc_side in ("right", "left"):
        base_tok.truncation_side = trunc_side
        accel.truncation_side = trunc_side
        got_tr = accel(seqs, add_special_tokens=True, padding=True, truncation=True, max_length=6, return_tensors="pt")
        ref_tr = base_tok(seqs, add_special_tokens=True, padding=True, truncation=True, max_length=6, return_tensors="pt")
        assert torch.equal(got_tr["input_ids"].cpu(), ref_tr["input_ids"].cpu())
        assert torch.equal(got_tr["attention_mask"].cpu().long(), ref_tr["attention_mask"].cpu().long())

    # 5. Single string vs List[str], return_tensors=None, and [MASK] added-token substring preservation!
    for sample in ("ACGTAAAATGCA", "ACGT[MASK]TGCA", ""):
        assert accel(sample, return_tensors=None)["input_ids"] == base_tok(sample, return_tensors=None)["input_ids"]
        got_1 = accel(sample, return_tensors="pt")
        ref_1 = base_tok(sample, return_tensors="pt")
        assert got_1["input_ids"].shape == ref_1["input_ids"].shape
        assert torch.equal(got_1["input_ids"].cpu(), ref_1["input_ids"].cpu())

    # 6. padding=False + unequal lengths + return_tensors="pt" must raise ValueError
    with pytest.raises(ValueError):
        _ = accel(["ACGT", "ACGTAAAATGCA"], padding=False, return_tensors="pt")

    # 7. Online Clopper-Pearson audit report verified >0 sequences with 0 mismatches
    rep = accel.audit_report(alpha=0.01)
    assert rep["n_audited"] >= 10
    assert rep["n_mismatches"] == 0
    assert 0.0 < rep["clopper_pearson_upper_mismatch_bound"] < 0.5


def test_parity_certificate_bpe_and_kmer():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for tok in (_build_synthetic_hf_bpe_tokenizer(), _build_synthetic_kmer_tokenizer()):
        cert = dnatok.certify(tok, device=dev, n_random=32, window_bp=128)
        assert cert.verified_exact is True
        assert cert.mismatches_raw_body == 0
        assert cert.mismatches_with_special_tokens == 0
        assert len(cert.upstream_sha256) == 64
        d = json.loads(cert.to_json())
        assert d["verified_exact"] is True


def test_mmap_fasta_and_vcf_ref_alt_splicer():
    # Multi-line FASTA (10 bases/line, 11 bytes/line) + exact .fai index
    chrom_seq = "ACGTacgtNNRYSWKMBDHV" + ("TGCAATGCCGTA" * 5)  # 80 bp
    lines = [chrom_seq[i : i + 10] for i in range(0, len(chrom_seq), 10)]
    fa_bytes = (">chrTest\n" + "\n".join(lines) + "\n").encode("ascii")
    offset = len(b">chrTest\n")

    scratch_base = Path(os.environ.get("DNATOK_TEST_SCRATCH") or os.environ.get("TMPDIR") or "/tmp")
    td = scratch_base / f"dnatok_mmap_test_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    td.mkdir(parents=True, exist_ok=False)
    if True:
        fa_path = td / "ref.fa"
        fai_path = td / "ref.fa.fai"
        fa_path.write_bytes(fa_bytes)
        fai_path.write_text(f"chrTest\t{len(chrom_seq)}\t{offset}\t10\t11\n", encoding="utf-8")

        with IndexedFastaMmap(fa_path, uppercase=False) as fa:
            # Cross-line slice parity
            assert fa.fetch("chrTest", 3, 27, strand="+") == chrom_seq[3:27]
            # 'chr' prefix resolution + '-' strand case-preserving IUPAC reverse complement
            assert fa.fetch("Test", 0, 20, strand="-") == reverse_complement_ascii(chrom_seq[0:20])
            # Out-of-bounds 'N'-padding
            oob = fa.fetch("chrTest", -4, 6, strand="+")
            assert oob == ("NNNN" + chrom_seq[:6])

        # FastaWindowStream -> GPU/CPU device batches
        tok = _build_synthetic_hf_bpe_tokenizer()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        stream = FastaWindowStream(fa_path, [("chrTest", 0, 24, "+"), ("chrTest", 8, 32, "-")], batch_size=2, uppercase=True)
        dev_batches = list(stream.iter_device_batches(tok, device=dev))
        assert len(dev_batches) == 1
        assert dev_batches[0][0].shape[0] == 2

        # VcfRefAltStream: SNV + 3-bp insertion + 3-bp deletion, all centered at exact window_bp=20!
        pos_1b = 31  # 0-based index 30
        ref_1 = chrom_seq[30].upper()
        ref_3 = chrom_seq[30:33].upper()
        variants = [
            ("chrTest", pos_1b, ref_1, "A" if ref_1 != "A" else "G"),  # SNV
            ("chrTest", pos_1b, ref_1, ref_1 + "GGG"),                 # Insertion (+3 bp)
            ("chrTest", pos_1b, ref_3, ref_3[0]),                      # Deletion (-2 bp)
        ]
        vcf_stream = VcfRefAltStream(fa_path, variants, window_bp=20, variants_per_batch=2, uppercase=True)
        all_pairs = [s for b in vcf_stream.iter_ref_alt_string_batches() for s in b]
        assert len(all_pairs) == 6
        assert all(len(w) == 20 for w in all_pairs)
        # Check SNV differs at center index 10 (= window_bp // 2)
        assert all_pairs[0][:10] == all_pairs[1][:10]
        assert all_pairs[0][10] != all_pairs[1][10]
        assert all_pairs[0][11:] == all_pairs[1][11:]
        # Check insertion places inserted bases right at index 10..14
        assert all_pairs[3][10:14] == ref_1 + "GGG"


def test_cli_help_and_list_models(capsys):
    import dnatok_cli

    # Every subcommand's --help must expand cleanly without argparse %-format errors
    for sub_args in (["--help"], ["info", "--help"], ["encode", "--help"], ["certify", "--help"], ["validate", "--help"], ["bench", "--help"], ["demo", "--help"], ["list-models", "--help"]):
        with pytest.raises(SystemExit) as exc:
            dnatok_cli.main(sub_args)
        assert exc.value.code == 0
    _ = capsys.readouterr()

    rc = dnatok_cli.main(["list-models", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    rows = json.loads(out)
    assert len(rows) == 19


def test_finite_margin_counterexample_acgtagcat():
    """Mechanically verify the 9-bp periodic cascade counterexample `ACGTAGCAT`
    (Supplementary Methods Section 1.4): under the 7-rule 2-base merge table
    (L_max=2, K=6, sigma=2), finite-margin CachedLMMBPE diverges on `ACGTAGCAT`
    while `dnatok.accelerate()` (CUDA BPE / upstream fallback) remains 100% exact."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast
    from dnatok_lmm_bpe import CachedLMMBPE

    vocab = {
        "[UNK]": 0, "A": 1, "C": 2, "G": 3, "T": 4, "N": 5,
        "AT": 6, "CA": 7, "GC": 8, "AG": 9, "TA": 10, "GT": 11, "AC": 12,
    }
    for i in range(13, 112):
        vocab[f"[SP{i}]"] = i
    merges = [("A", "T"), ("C", "A"), ("G", "C"), ("A", "G"), ("T", "A"), ("G", "T"), ("A", "C")]
    tok_obj = Tokenizer(BPE(vocab=vocab, merges=merges, unk_token="[UNK]"))
    hf = PreTrainedTokenizerFast(tokenizer_object=tok_obj, unk_token="[UNK]", pad_token="[SP13]")

    s9 = "ACGTAGCAT"
    ref_toks = [hf.convert_ids_to_tokens(i) for i in hf.encode(s9, add_special_tokens=False)]
    assert ref_toks == ["AC", "G", "TA", "GC", "AT"]
    w6_toks = [hf.convert_ids_to_tokens(i) for i in hf.encode(s9[:6], add_special_tokens=False)]
    assert w6_toks == ["AC", "GT", "AG"]

    lmm = CachedLMMBPE(hf)
    assert (lmm.K, lmm.safety) == (6, 2)
    lmm_toks = [hf.convert_ids_to_tokens(i) for i in lmm.encode_one(s9)]
    assert lmm_toks == ["AC", "GT", "A", "GC", "AT"]
    assert lmm_toks != ref_toks

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    accel = dnatok.accelerate(hf, device=dev)
    long_cascade = s9 * 40
    got = accel([long_cascade, "GTAGCAT" * 40], add_special_tokens=False, padding=True, return_tensors="pt")
    ref = hf([long_cascade, "GTAGCAT" * 40], add_special_tokens=False, padding=True, return_tensors="pt")
    assert torch.equal(got["input_ids"].cpu(), ref["input_ids"].cpu())


def test_cosci_duplicate_output_wavefront_acgtt():
    """Mechanically verify Co-Scientist Section 1.1 adversarial duplicate-output
    token counterexample (`ACGTT` under R0:A+C->AC, R1:C+G->CG, R2:A+CG->ACG,
    R3:ACG+T->ACGT, R4:AC+G->ACG, R5:T+T->TT, where R2 and R4 both mint `ACG`
    and R3 uses `ACG` at rank 3 < 4). Must produce `['ACGT', 'T']` rather than
    `['ACG', 'TT']` across forced-GPU direct, SRAM, and multi-SM halo tiers."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast
    from dna_tokenizer import DNATok

    vocab = {
        "[UNK]": 0, "[PAD]": 1, "A": 2, "C": 3, "G": 4, "T": 5, "N": 6,
        "AC": 7, "CG": 8, "ACG": 9, "ACGT": 10, "TT": 11,
    }
    for i in range(12, 112):
        vocab[f"[SP{i}]"] = i
    merges = [
        ("A", "C"),
        ("C", "G"),
        ("A", "CG"),
        ("ACG", "T"),
        ("AC", "G"),
        ("T", "T"),
    ]
    tok_obj = Tokenizer(BPE(vocab=vocab, merges=merges, unk_token="[UNK]"))
    hf = PreTrainedTokenizerFast(tokenizer_object=tok_obj, unk_token="[UNK]", pad_token="[PAD]")

    ref_5 = [hf.convert_ids_to_tokens(i) for i in hf.encode("ACGTT", add_special_tokens=False)]
    assert ref_5 == ["ACGT", "T"]

    dna = DNATok.from_tokenizer(hf, normalize_case=False, handle_invalid_chars=False)
    if dna.bpe_backend is not None:
        dna.bpe_backend.set_force_gpu(True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    test_batches = [
        ["ACGTT"],
        ["ACGTT", "ACGTTTT", "AACGTT", "ACGTT" * 60],
        ["ACGTT"] * 3200,               # exercises launch_warp_direct IPT=8 (B >= 64*num_sms)
        ["ACGTT" * 95] * 64,            # exercises launch_sram_tier IPT=2 (L=475)
        ["ACGTT" * 195] * 64,           # exercises launch_sram_tier IPT=4 (L=975)
        ["ACGTT" * 200, "T" * 999, "ACGTT" * 900],  # exercises IPT=8 multi-SM halo (L=4500 > 4160)
        ["ACGTT" * 900] * 16,           # exercises IPT=16 wide-chunk halo (W=448, L=4500)
    ]
    for batch in test_batches:
        ids_g, msk_g = dna.encode_batch_to_device(batch, device=dev)
        ref_enc = hf(batch, add_special_tokens=False, padding=True, return_tensors="pt")
        assert torch.equal(ids_g.cpu(), ref_enc["input_ids"].cpu())
        assert torch.equal(msk_g.cpu().long(), ref_enc["attention_mask"].cpu().long())


def test_left_padding_side_unpadded_list_return():
    """Verify that when `padding_side == 'left'` (as in HyenaDNA / Caduceus) and
    caller requests `return_tensors=None, padding=False` on unequal-length strings
    exceeding the list crossover threshold, `dnatok.accelerate` emits exact
    unpadded token lists with zero leading pad tokens."""
    tok_ref = _build_synthetic_hf_bpe_tokenizer()
    tok_ref.padding_side = "left"
    tok_acc = dnatok.accelerate(_build_synthetic_hf_bpe_tokenizer(), device="cuda" if torch.cuda.is_available() else "cpu")
    tok_acc.padding_side = "left"

    seqs = ["ACGT" * 60, "TGCA" * 180, "AACCGGTT" * 45] * 8  # >32 kbp, 24 unequal-length sequences
    ref_ids = tok_ref(seqs, return_tensors=None, padding=False)["input_ids"]
    got_ids = tok_acc(seqs, return_tensors=None, padding=False)["input_ids"]
    assert got_ids == ref_ids




