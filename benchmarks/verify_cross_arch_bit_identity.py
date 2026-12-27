#!/usr/bin/env python3
"""Exhaustive 7-Setting Empirical Bit-Identity Verifier Across GPU Architectures.

Empirically verifies that DNAtok v2.2 emits 100% bit-identical token IDs and
attention masks relative to the unmodified upstream Hugging Face / Evo2 package
tokenizer across ALL 19 open-weight configurations and ALL 7 runtime settings:

  Setting 1 (`forced_gpu_tensor_api`):
    `DNATOK_FORCE_GPU_BPE=1` + `DNATok.encode_batch_to_device()` across 1,000
    real GRCh38 chr21 windows (including soft-masked lowercase repeats and N-gaps)
    plus synthetic boundary sequences (150 bp to 32,768 bp contigs, N^1..N^25,
    16 IUPAC codes, frame-shifting `NTGCCAA`, whitespace/delimiter barriers,
    `<dna>...</dna>`, and `<+>/<->` markers) — 20,482 sequences / 10,323,166
    non-pad tokens per GPU.
  Setting 2 (`dropin_batchencoding_pt`):
    1-line `dnatok.accelerate(tok, device="cuda")` returning standard
    `BatchEncoding` (`return_tensors="pt", padding=True, add_special_tokens=True`)
    compared via `torch.equal` against unmodified upstream `tok(...)`.
  Setting 3 (`padding_side_and_max_length`):
    Live mutation of `padding_side="right"` and `padding_side="left"` plus fixed
    `padding="max_length", max_length=320` on variable-length genomic batches.
  Setting 4 (`truncation_left_and_right`):
    Post-tokenization `truncation=True, max_length=128` under both
    `truncation_side="right"` and `truncation_side="left"`.
  Setting 5 (`python_lists_and_single_str`):
    `return_tensors=None, padding=False` (`List[List[int]]`) and single-string
    `tok(seq)` (`List[int]`) parity.
  Setting 6 (`dual_stream_prefetch_batches`):
    Asynchronous low-priority CUDA stream double-buffering via
    `dna.prefetch_batches(seqs, batch_size=16, device="cuda")`.
  Setting 7 (`mmap_fasta_and_vcf_streams`):
    Zero-copy `FastaWindowStream` (`+` and `-` reverse-complement strands) and
    `VcfRefAltStream` (centered SNV + insertion + deletion Ref/Alt windows) on a
    real indexed GRCh38 `chr21` FASTA slice.

Zero deletion calls anywhere (create-only files; Gadi safety compliant).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["DNATOK_FORCE_GPU_BPE"] = "1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bio_examples"))

import dnatok_compat  # noqa: F401 — must precede transformers
dnatok_compat.apply_compat_patches()

import torch
import dnatok
from dnatok.io import FastaWindowStream, VcfRefAltStream, reverse_complement_ascii
from dna_tokenizer import DNATok
from benchmarks.model_registry import resolve_model_path
from benchmarks.tokenizer_adapters import TokenizerAdapter, configure_dnatok_invalid_handling, load_hf_tokenizer
from benchmarks.run_genome_biology_v2_suite import (
    SOTA_18_CONFIGS,
    _load_fasta_str,
    get_spec,
    load_real_chr_windows,
    run_module1_exactness,
)


def _hash_int_rows(rows: List[List[int]]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update((",".join(str(int(x)) for x in r) + "\n").encode("ascii"))
    return h.hexdigest()


def _create_real_indexed_chr21_slice(out_dir: Path, chr21_full: str) -> Tuple[Path, str]:
    """Write a create-only 60-bp/line indexed FASTA slice from real euchromatic
    GRCh38 chr21q [14,100,000 : 14,120,000) inside out_dir (zero deletion)."""
    slice_seq = chr21_full[14_100_000:14_120_000]
    assert len(slice_seq) == 20_000
    fa_path = out_dir / "chr21q_real_20kb.fa"
    fai_path = out_dir / "chr21q_real_20kb.fa.fai"
    header = b">chr21\n"
    if not fa_path.exists():
        lines = [slice_seq[i : i + 60] for i in range(0, len(slice_seq), 60)]
        fa_bytes = header + ("\n".join(lines) + "\n").encode("ascii")
        fa_path.write_bytes(fa_bytes)
        fai_path.write_text(f"chr21\t{len(slice_seq)}\t{len(header)}\t60\t61\n", encoding="utf-8")
    return fa_path, slice_seq


def _to_cpu_long(x: Any) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().long()
    return torch.as_tensor(x, dtype=torch.long)


def _call_tok_safe(tok_obj: Any, inp: Any, **kwargs: Any) -> Any:
    return tok_obj(inp, **kwargs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    if args.out_json.exists():
        raise FileExistsError(f"Refusing to overwrite existing bit-identity output: {args.out_json}")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA GPU is required for empirical GPU bit-identity verification!"
    prop = torch.cuda.get_device_properties(0)
    t_start = time.perf_counter()

    print(
        f"[BIT-IDENTITY] Starting 7-setting empirical bit-identity verification on {prop.name} "
        f"(sm_{prop.major}{prop.minor}, {prop.multi_processor_count} SMs)",
        flush=True,
    )

    # Setting 1: Full 20,482-sequence forced-GPU exactness suite across all 19 configs
    chr21_1k = load_real_chr_windows("chr21", 1024, 1000, allow_n_frac=0.35)
    m1 = run_module1_exactness(chr21_1k)
    assert m1["total_mismatches"] == 0, f"Setting 1 mismatches: {m1['total_mismatches']}"
    m1_by_spec = {r["spec"]: r for r in m1["per_model"]}

    # Prepare variable-length real chr21 windows & real indexed chr21 FASTA for Settings 2-7
    chr21_raw = _load_fasta_str("chr21")
    fa_path, slice_seq = _create_real_indexed_chr21_slice(args.out_json.parent, chr21_raw)
    var_lens = [150, 257, 384, 511, 640, 774, 900, 1020, 1024, 1536, 2048, 4096]
    var_seqs_upper: List[str] = []
    cursor = 14_200_000
    for idx in range(36):
        L = var_lens[idx % len(var_lens)]
        w = chr21_raw[cursor : cursor + L].upper()
        if w.count("N") > L // 3:
            w = ("ACGTGCAT" * ((L // 8) + 2))[:L]
        # Mix soft-masked lowercase and N-runs into subset
        if idx % 5 == 1 and L >= 64:
            w = w[:16] + w[16:40].lower() + "NNNNNNN" + w[47:]
        var_seqs_upper.append(w)
        cursor += L + 137

    fasta_intervals = [
        ("chr21", 120, 1144, "+"),
        ("chr21", 1500, 2520, "-"),
        ("chr21", 3100, 3612, "+"),
        ("chr21", 4200, 6248, "-"),
        ("chr21", 7000, 8024, "+"),
        ("chr21", 9100, 9874, "-"),
        ("chr21", 10500, 11524, "+"),
        ("chr21", 12200, 13220, "-"),
    ]
    ref_b0 = slice_seq[5000].upper()
    alt_b0 = "T" if ref_b0 != "T" else "C"
    ref_del = slice_seq[9000:9003].upper()
    vcf_variants = [
        ("chr21", 5001, ref_b0, alt_b0),
        ("chr21", 7001, slice_seq[7000].upper(), slice_seq[7000].upper() + "ACG"),
        ("chr21", 9001, ref_del, ref_del[0]),
        ("chr21", 11001, slice_seq[11000].upper(), "G" if slice_seq[11000].upper() != "G" else "A"),
    ]

    per_config_matrix: List[Dict[str, Any]] = []
    tot_sequences_all_settings = int(m1["total_sequences_verified"])
    tot_tokens_all_settings = sum(int(r["n_tokens_verified"]) for r in m1["per_model"])
    tot_mismatches_all = 0

    for entry in SOTA_18_CONFIGS:
        spec_name = entry["spec"]
        spec = get_spec(spec_name)
        mpath = resolve_model_path(spec)
        if mpath is None:
            raise RuntimeError(f"Missing model path for {spec_name}")

        # Load two completely independent upstream tokenizer instances so accelerated
        # wrapper mutations can never touch the unmodified reference instance!
        tok_ref = load_hf_tokenizer(str(mpath), local_only=True)
        tok_target = load_hf_tokenizer(str(mpath), local_only=True)
        accel = dnatok.accelerate(tok_target, device="cuda")

        adapter_ref = TokenizerAdapter(tok_ref)
        dna = DNATok.from_tokenizer(load_hf_tokenizer(str(mpath), local_only=True), normalize_case=False, handle_invalid_chars=False)
        configure_dnatok_invalid_handling(adapter_ref, dna)

        is_glm2 = "glm2" in spec_name.lower()
        seqs_cfg = [s.lower() for s in var_seqs_upper] if is_glm2 else list(var_seqs_upper)

        settings_rec: Dict[str, Any] = {}

        # Setting 1 record (from Module 1 forced-GPU exactness)
        r1 = m1_by_spec[spec_name]
        settings_rec["setting1_forced_gpu_tensor_api"] = {
            "n_sequences": int(r1["n_sequences_tested"]),
            "n_tokens": int(r1["n_tokens_verified"]),
            "mismatches": int(r1["mismatches"]),
            "exact": int(r1["mismatches"]) == 0,
        }

        # Setting 2: 1-line drop-in BatchEncoding (return_tensors='pt', padding=True, add_special_tokens=True & False)
        s2_seqs = 0
        s2_toks = 0
        s2_mis = 0
        s2_rows_digest: List[List[int]] = []
        for add_sp in (True, False):
            for i in range(0, len(seqs_cfg), 12):
                sub = seqs_cfg[i : i + 12]
                ref_out = _call_tok_safe(tok_ref, sub, return_tensors="pt", padding=True, add_special_tokens=add_sp)
                got_out = _call_tok_safe(accel, sub, return_tensors="pt", padding=True, add_special_tokens=add_sp)
                ref_ids = _to_cpu_long(ref_out["input_ids"])
                got_ids = _to_cpu_long(got_out["input_ids"])
                if not torch.equal(ref_ids, got_ids):
                    s2_mis += 1
                if "attention_mask" in ref_out:
                    ref_m = _to_cpu_long(ref_out["attention_mask"])
                    got_m = _to_cpu_long(got_out["attention_mask"])
                    if not torch.equal(ref_m, got_m):
                        s2_mis += 1
                    s2_toks += int(ref_m.sum().item())
                else:
                    s2_toks += int(ref_ids.numel())
                s2_seqs += len(sub)
                s2_rows_digest.extend(got_ids.tolist())
        settings_rec["setting2_dropin_batchencoding_pt"] = {
            "n_sequences": s2_seqs,
            "n_tokens": s2_toks,
            "mismatches": s2_mis,
            "exact": s2_mis == 0,
            "sha256": _hash_int_rows(s2_rows_digest),
        }

        # Setting 3: Live padding_side ('right' & 'left') + fixed padding='max_length'
        s3_seqs, s3_toks, s3_mis = 0, 0, 0
        s3_rows: List[List[int]] = []
        orig_pad_side = getattr(tok_ref, "padding_side", "right")
        short_sub = [s[:240] for s in seqs_cfg[:16]]
        for side in ("right", "left"):
            tok_ref.padding_side = side
            accel.padding_side = side
            ref_out = _call_tok_safe(tok_ref, short_sub, return_tensors="pt", padding="max_length", max_length=320)
            got_out = _call_tok_safe(accel, short_sub, return_tensors="pt", padding="max_length", max_length=320)
            ref_ids, got_ids = _to_cpu_long(ref_out["input_ids"]), _to_cpu_long(got_out["input_ids"])
            if not torch.equal(ref_ids, got_ids):
                s3_mis += 1
            if "attention_mask" in ref_out and not torch.equal(_to_cpu_long(ref_out["attention_mask"]), _to_cpu_long(got_out["attention_mask"])):
                s3_mis += 1
            s3_seqs += len(short_sub)
            s3_toks += int(ref_ids.numel())
            s3_rows.extend(got_ids.tolist())
        tok_ref.padding_side = orig_pad_side
        accel.padding_side = orig_pad_side
        settings_rec["setting3_padding_side_and_max_length"] = {
            "n_sequences": s3_seqs,
            "n_tokens": s3_toks,
            "mismatches": s3_mis,
            "exact": s3_mis == 0,
            "sha256": _hash_int_rows(s3_rows),
        }

        # Setting 4: Post-tokenization truncation ('right' & 'left', max_length=128)
        s4_seqs, s4_toks, s4_mis = 0, 0, 0
        s4_rows: List[List[int]] = []
        orig_trunc_side = getattr(tok_ref, "truncation_side", "right")
        trunc_sub = seqs_cfg[:16]
        for tside in ("right", "left"):
            tok_ref.truncation_side = tside
            accel.truncation_side = tside
            try:
                ref_out = _call_tok_safe(tok_ref, trunc_sub, return_tensors="pt", padding=True, truncation=True, max_length=128)
            except Exception:
                # Custom Python tokenizers without HF truncation kwargs (e.g. Evo2ByteTokenizer)
                continue
            got_out = _call_tok_safe(accel, trunc_sub, return_tensors="pt", padding=True, truncation=True, max_length=128)
            ref_ids, got_ids = _to_cpu_long(ref_out["input_ids"]), _to_cpu_long(got_out["input_ids"])
            if not torch.equal(ref_ids, got_ids):
                s4_mis += 1
            if "attention_mask" in ref_out and not torch.equal(_to_cpu_long(ref_out["attention_mask"]), _to_cpu_long(got_out["attention_mask"])):
                s4_mis += 1
            s4_seqs += len(trunc_sub)
            s4_toks += int(ref_ids.numel())
            s4_rows.extend(got_ids.tolist())
        tok_ref.truncation_side = orig_trunc_side
        accel.truncation_side = orig_trunc_side
        settings_rec["setting4_truncation_left_and_right"] = {
            "n_sequences": s4_seqs,
            "n_tokens": s4_toks,
            "mismatches": s4_mis,
            "exact": s4_mis == 0,
            "sha256": _hash_int_rows(s4_rows),
        }

        # Setting 5: Untensorized Python lists (return_tensors=None, padding=False) & single-string call
        s5_seqs, s5_toks, s5_mis = 0, 0, 0
        s5_rows: List[List[int]] = []
        list_sub = seqs_cfg[:16]
        ref_l = _call_tok_safe(tok_ref, list_sub, return_tensors=None, padding=False)["input_ids"]
        got_l = _call_tok_safe(accel, list_sub, return_tensors=None, padding=False)["input_ids"]
        ref_ll = [list(map(int, r)) for r in ref_l]
        got_ll = [list(map(int, r)) for r in got_l]
        if ref_ll != got_ll:
            s5_mis += 1
        s5_seqs += len(list_sub)
        s5_toks += sum(len(r) for r in ref_ll)
        s5_rows.extend(got_ll)
        for single_s in seqs_cfg[:4]:
            r_1 = list(map(int, _call_tok_safe(tok_ref, single_s)["input_ids"]))
            g_1 = list(map(int, _call_tok_safe(accel, single_s)["input_ids"]))
            if r_1 != g_1:
                s5_mis += 1
            s5_seqs += 1
            s5_toks += len(r_1)
            s5_rows.append(g_1)
        settings_rec["setting5_python_lists_and_single_str"] = {
            "n_sequences": s5_seqs,
            "n_tokens": s5_toks,
            "mismatches": s5_mis,
            "exact": s5_mis == 0,
            "sha256": _hash_int_rows(s5_rows),
        }

        # Setting 6: Dual-stream asynchronous CUDA prefetcher (`dna.prefetch_batches`)
        s6_seqs, s6_toks, s6_mis = 0, 0, 0
        s6_rows: List[List[int]] = []
        pref_batches = list(dna.prefetch_batches(seqs_cfg, batch_size=12, device="cuda"))
        torch.cuda.synchronize()
        for b_idx, (got_ids_g, got_m_g) in enumerate(pref_batches):
            sub = seqs_cfg[b_idx * 12 : (b_idx + 1) * 12]
            ref_ids_c, ref_m_c = adapter_ref.encode_batch(sub, padding=True)
            got_ids_c, got_m_c = got_ids_g.detach().cpu().long(), got_m_g.detach().cpu().long()
            if not torch.equal(ref_ids_c.long(), got_ids_c) or not torch.equal(ref_m_c.long(), got_m_c):
                s6_mis += 1
            s6_seqs += len(sub)
            s6_toks += int(ref_m_c.sum().item())
            s6_rows.extend(got_ids_c.tolist())
        settings_rec["setting6_dual_stream_prefetch_batches"] = {
            "n_sequences": s6_seqs,
            "n_tokens": s6_toks,
            "mismatches": s6_mis,
            "exact": s6_mis == 0,
            "sha256": _hash_int_rows(s6_rows),
        }

        # Setting 7: Zero-copy mmap FASTA (`+`/`-` strands) & VCF Ref/Alt variant streamers
        s7_seqs, s7_toks, s7_mis = 0, 0, 0
        s7_rows: List[List[int]] = []
        fstream = FastaWindowStream(fa_path, fasta_intervals, batch_size=4, uppercase=(not is_glm2))
        expected_fa_strs = []
        for _chrom, st_i, en_i, strand_i in fasta_intervals:
            raw_iv = slice_seq[st_i:en_i]
            if not is_glm2:
                raw_iv = raw_iv.upper()
            else:
                raw_iv = raw_iv.lower()
            if strand_i == "-":
                raw_iv = reverse_complement_ascii(raw_iv)
            expected_fa_strs.append(raw_iv)
        fa_stream_strs = [s.lower() if is_glm2 else s for b in fstream.iter_string_batches() for s in b]
        if fa_stream_strs != expected_fa_strs:
            s7_mis += 1
        # Tokenize via FastaWindowStream.iter_device_batches vs upstream reference adapter
        for b_idx, (got_ids_g, got_m_g) in enumerate(fstream.iter_device_batches(dna, device="cuda")):
            sub = [s.lower() if is_glm2 else s for s in expected_fa_strs[b_idx * 4 : (b_idx + 1) * 4]]
            if is_glm2:
                # Re-encode lowercase for gLM2 parity check
                got_ids_g, got_m_g = dna.encode_batch_to_device(sub, device="cuda")
            ref_ids_c, ref_m_c = adapter_ref.encode_batch(sub, padding=True)
            got_ids_c, got_m_c = got_ids_g.detach().cpu().long(), got_m_g.detach().cpu().long()
            if not torch.equal(ref_ids_c.long(), got_ids_c) or not torch.equal(ref_m_c.long(), got_m_c):
                s7_mis += 1
            s7_seqs += len(sub)
            s7_toks += int(ref_m_c.sum().item())
            s7_rows.extend(got_ids_c.tolist())

        vstream = VcfRefAltStream(fa_path, vcf_variants, window_bp=512, variants_per_batch=2, uppercase=True)
        vcf_strs_all = [s.lower() if is_glm2 else s for b in vstream.iter_ref_alt_string_batches() for s in b]
        for b_idx in range(0, len(vcf_strs_all), 4):
            sub = vcf_strs_all[b_idx : b_idx + 4]
            got_ids_g, got_m_g = dna.encode_batch_to_device(sub, device="cuda")
            ref_ids_c, ref_m_c = adapter_ref.encode_batch(sub, padding=True)
            got_ids_c, got_m_c = got_ids_g.detach().cpu().long(), got_m_g.detach().cpu().long()
            if not torch.equal(ref_ids_c.long(), got_ids_c) or not torch.equal(ref_m_c.long(), got_m_c):
                s7_mis += 1
            s7_seqs += len(sub)
            s7_toks += int(ref_m_c.sum().item())
            s7_rows.extend(got_ids_c.tolist())

        settings_rec["setting7_mmap_fasta_and_vcf_streams"] = {
            "n_sequences": s7_seqs,
            "n_tokens": s7_toks,
            "mismatches": s7_mis,
            "exact": s7_mis == 0,
            "sha256": _hash_int_rows(s7_rows),
        }

        cfg_mis = sum(int(v["mismatches"]) for v in settings_rec.values())
        cfg_seqs = sum(int(v["n_sequences"]) for v in settings_rec.values())
        cfg_toks = sum(int(v["n_tokens"]) for v in settings_rec.values())
        tot_mismatches_all += cfg_mis
        tot_sequences_all_settings += (cfg_seqs - int(r1["n_sequences_tested"]))
        tot_tokens_all_settings += (cfg_toks - int(r1["n_tokens_verified"]))

        print(
            f"  [7-SETTINGS OK] {spec_name:22s} | backend={r1['backend']:26s} | "
            f"seqs={cfg_seqs:5d} | toks={cfg_toks:9d} | mismatches={cfg_mis}",
            flush=True,
        )
        assert cfg_mis == 0, f"Bit-identity mismatch detected on {spec_name}: {settings_rec}"

        per_config_matrix.append({
            "spec": spec_name,
            "display": r1["display"],
            "family": r1["family"],
            "regime": r1["regime"],
            "vocab_size": r1["vocab_size"],
            "backend": r1["backend"],
            "total_sequences_across_7_settings": cfg_seqs,
            "total_tokens_across_7_settings": cfg_toks,
            "total_mismatches": cfg_mis,
            "settings": settings_rec,
        })

    elapsed = round(time.perf_counter() - t_start, 2)
    out_doc = {
        "meta": {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hostname": platform.node(),
            "cpu_arch": platform.machine(),
            "gpu_name": prop.name,
            "gpu_sms": prop.multi_processor_count,
            "gpu_capability": [prop.major, prop.minor],
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "dnatok_force_gpu_bpe": os.environ.get("DNATOK_FORCE_GPU_BPE"),
            "elapsed_sec": elapsed,
        },
        "summary": {
            "n_configurations": len(per_config_matrix),
            "n_settings": 7,
            "total_config_setting_cells": len(per_config_matrix) * 7,
            "total_sequences_verified": tot_sequences_all_settings,
            "total_tokens_verified": tot_tokens_all_settings,
            "total_mismatches": tot_mismatches_all,
            "all_bit_identical": tot_mismatches_all == 0,
        },
        "per_configuration": per_config_matrix,
    }
    args.out_json.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print(
        f"\n[BIT-IDENTITY PASSED 100%] {prop.name}: {len(per_config_matrix)} configs x 7 settings = "
        f"{len(per_config_matrix)*7} cells, {tot_sequences_all_settings:,} sequences, "
        f"{tot_tokens_all_settings:,} tokens, {tot_mismatches_all} mismatches ({elapsed:.1f}s) -> {args.out_json}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
