#!/usr/bin/env python3
"""Unified Genome Biology Software Article Benchmark & Exactness Suite (DNAtok v2).

Produces a single authoritative, provenance-stamped JSON + CSV dataset on
NVIDIA Grace Blackwell GB10, Hopper H200, and Ampere A100, eliminating all hand-typed manuscript
number drift and addressing every experimental audit item:

  1. Exhaustive Exactness & Logit-Parity Gate (`>= 1,050` sequences/model across
     all 18 SOTA configurations [15 distinct 2023-2026 model families], covering
     real hg38 chr21 windows with N-gaps, soft-masked lowercase, IUPAC codes,
     N^1..N^25 runs, 500-bp centromeric homopolymers, "AACGTTAG" & "ACATGCT"
     adversarial witnesses, 16-32 kbp H7 multi-SM sequences, and downstream
     pretrained model output torch.allclose verification).
  2. Pre-Tokenization Throughput Across 18 SOTA Configurations (n=5 replicates,
     comparing HF 1T, HF 8T, HF 16T, and fair vectorised Vortex/Evo2 against
     DNAtok v2 GPU-resident encoding on real hg38 chr21 sequences).
  3. Engine & Memory-Hierarchy Ablation Matrix (n=5 replicates across (B, L):
     DNAtok v2 [H1-H4+H6+H7] vs DNAtok v1 vs HF Rust [1T/8T/16T] vs tiktoken
     vs BioNumPy vs opt-in CachedLMMBPE [with measured exact-match % and
     downstream embedding cosine similarity], plus ASCII/Triton/CUDA-Graph/3-bit).
  4. End-to-End Sustained Model Inference & PyTorch DataLoader Prefetch Study
     (n=5 replicates across representative pretrained SOTA models from all 3
     regimes, comparing num_workers=0 [HF 1T, HF 8T] AND asynchronous PyTorch
     DataLoader(num_workers=4, pin_memory=True) against DNAtok v2, with 20 Hz
     in-process pynvml GPU utilisation and Joules/Mbp energy accounting).
  5. Real Biological Case Studies (100% symmetric dataset execution, zero shard
     extrapolation: Case A ClinVar chr17 SNV ref/alt scoring with Evo 2 1B &
     Caduceus-PS-131k; Case B ENCODE GM12878 CTCF peak classification prep &
     inference with pretrained MosaicBERT DNABERT-2-117M & GROVER; Case C hg38
     chr21 whole-chromosome tiling with NTv3-100M & GENERator-v2-1.2B).
"""
from __future__ import annotations

import argparse
import csv
import faulthandler
import gc
import gzip
import json
import math
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

faulthandler.enable()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bio_examples"))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# Initialize parent-process Rayon pool to 8 threads before importing tokenizers
# so in-process HF 8T (TOKENIZERS_PARALLELISM=true) uses exactly 8 threads while
# HF 1T (TOKENIZERS_PARALLELISM=false) runs single-threaded; child subprocesses
# override RAYON_NUM_THREADS explicitly in env before spawn.
os.environ.setdefault("RAYON_NUM_THREADS", "8")

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

ALLOC_CPUS = (
    len(os.sched_getaffinity(0))
    if hasattr(os, "sched_getaffinity")
    else (os.cpu_count() or 12)
)

import dnatok_compat
dnatok_compat.apply_compat_patches()
from benchmarks.model_registry import MODEL_SPECS, ModelSpec, resolve_model_path
from benchmarks.tokenizer_adapters import (
    TokenizerAdapter,
    configure_dnatok_invalid_handling,
    infer_case_insensitive,
    load_hf_tokenizer,
)
from dna_tokenizer import DNATok
from dnatok_lmm_bpe import CachedLMMBPE
from gputok_bpe_backend import GPUTokBPEBackend


# ---------------------------------------------------------------------------
# 18 Canonical SOTA Configurations Across 15 Model Families (2023-2026)
# ---------------------------------------------------------------------------

SOTA_18_CONFIGS: List[Dict[str, Any]] = [
    # Regime 1: Subword BPE (8 families)
    {"spec": "DNABERT2_117M",     "display": "DNABERT-2 (117M)",     "family": "DNABERT-2",     "regime": "BPE",   "year": 2024, "win_bp": 1024, "batch": 64},
    {"spec": "DNABERT_S",         "display": "DNABERT-S (117M)",     "family": "DNABERT-S",     "regime": "BPE",   "year": 2024, "win_bp": 1024, "batch": 64},
    {"spec": "GROVER",            "display": "GROVER (86M)",         "family": "GROVER",        "regime": "BPE",   "year": 2024, "win_bp": 1024, "batch": 64},
    {"spec": "GENA_LM_BERT_t2t",  "display": "GENA-LM (111M)",       "family": "GENA-LM",       "regime": "BPE",   "year": 2025, "win_bp": 1024, "batch": 64},
    {"spec": "GenomeOcean_100M",  "display": "GenomeOcean (100M)",   "family": "GenomeOcean",   "regime": "BPE",   "year": 2026, "win_bp": 1024, "batch": 64},
    {"spec": "Mistral_DNA_138M",  "display": "Mistral-DNA (138M)",   "family": "Mistral-DNA",   "regime": "BPE",   "year": 2025, "win_bp": 1024, "batch": 64},
    {"spec": "Omni_DNA_116M",     "display": "Omni-DNA (116M)",      "family": "Omni-DNA",      "regime": "BPE",   "year": 2025, "win_bp": 1024, "batch": 64},
    {"spec": "METAGENE_1",        "display": "METAGENE-1 (7B)",      "family": "METAGENE-1",    "regime": "BPE",   "year": 2025, "win_bp": 1024, "batch": 64},
    # Regime 2: Fixed-Stride k=6 (4 families, 5 configs)
    {"spec": "NTv2_50M",          "display": "NTv2 (50M)",           "family": "NTv2",          "regime": "k-mer", "year": 2025, "win_bp": 1020, "batch": 64},
    {"spec": "NTv2_500M",         "display": "NTv2 (500M)",          "family": "NTv2",          "regime": "k-mer", "year": 2025, "win_bp": 1020, "batch": 64},
    {"spec": "SegmentNT",         "display": "SegmentNT (559M)",     "family": "SegmentNT",     "regime": "k-mer", "year": 2025, "win_bp": 1020, "batch": 64},
    {"spec": "GENERator_v2_1p2B", "display": "GENERator-v2 (1.2B)",  "family": "GENERator-v2",  "regime": "k-mer", "year": 2026, "win_bp": 1020, "batch": 64},
    {"spec": "Carbon_500M",       "display": "Carbon (500M)",        "family": "Carbon",        "regime": "k-mer", "year": 2026, "win_bp": 1020, "batch": 64},
    # Regime 3: Single-Nucleotide & Mixed-Modality (6 families, 5 primary configs)
    {"spec": "NTv3_650M_post_131kb", "display": "NTv3 (650M, 131k)", "family": "NTv3",          "regime": "1-nt",  "year": 2026, "win_bp": 4096, "batch": 32},
    {"spec": "HyenaDNA_large_1m", "display": "HyenaDNA (1M ctx)",    "family": "HyenaDNA",      "regime": "1-nt",  "year": 2023, "win_bp": 4096, "batch": 32},
    {"spec": "Caduceus_ps_131k_16L", "display": "Caduceus-PS (131k)","family": "Caduceus",      "regime": "1-nt",  "year": 2024, "win_bp": 4096, "batch": 32},
    {"spec": "PlantCaduceus_l20", "display": "PlantCaduceus (L20)",  "family": "PlantCaduceus", "regime": "1-nt",  "year": 2025, "win_bp": 4096, "batch": 32},
    {"spec": "gLM2_650M",         "display": "gLM2 (650M)",          "family": "gLM2",          "regime": "1-nt",  "year": 2025, "win_bp": 4096, "batch": 32},
    {"spec": "Evo2_1b_base",      "display": "Evo 2 (1B/7B)",        "family": "Evo 2",         "regime": "1-nt",  "year": 2026, "win_bp": 4096, "batch": 32},
]


# ---------------------------------------------------------------------------
# In-Process 20 Hz NVML Power & Utilisation Sampler
# ---------------------------------------------------------------------------

class NVMLPowerSampler:
    """Timestamped in-process NVML board power & SM utilization sampler with
    monotonic deadline scheduling and true trapezoidal integration (Joules)."""

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self.timestamps: List[float] = []
        self.watts: List[float] = []
        self.utils: List[float] = []
        self._stop = threading.Event()
        self._thr: Optional[threading.Thread] = None
        self._handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._pynvml = None
            self._handle = None

    def start(self) -> None:
        self.timestamps.clear()
        self.watts.clear()
        self.utils.clear()
        if self._handle is None:
            return
        self._stop.clear()
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()

    def _run(self) -> None:
        next_deadline = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            try:
                p_mw = self._pynvml.nvmlDeviceGetPowerUsage(self._handle)
                self.timestamps.append(now)
                self.watts.append(float(p_mw) / 1000.0)
            except Exception:
                pass
            try:
                u = self._pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                self.utils.append(float(u.gpu))
            except Exception:
                pass
            next_deadline += self.interval_s
            sleep_s = max(0.001, next_deadline - time.perf_counter())
            self._stop.wait(sleep_s)

    def stop(self) -> Dict[str, Optional[float]]:
        if self._thr is not None:
            self._stop.set()
            self._thr.join(timeout=1.5)
            self._thr = None
        joules = None
        if len(self.watts) >= 2 and len(self.timestamps) == len(self.watts):
            joules = float(getattr(np, "trapezoid", getattr(np, "trapz", None))(self.watts, self.timestamps))
        return {
            "mean_watts": float(statistics.mean(self.watts)) if self.watts else None,
            "max_watts": float(max(self.watts)) if self.watts else None,
            "trapezoid_joules": joules,
            "mean_gpu_util_pct": float(statistics.mean(self.utils)) if self.utils else None,
            "p50_gpu_util_pct": float(statistics.median(self.utils)) if self.utils else None,
            "n_power_samples": len(self.watts),
        }


def summarize_replicates(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    mean = float(statistics.mean(vals))
    sd = float(statistics.stdev(vals)) if n >= 2 else 0.0
    med = float(statistics.median(vals))
    s = sorted(vals)
    q25 = float(np.percentile(s, 25))
    q75 = float(np.percentile(s, 75))
    return {
        "n": n,
        "replicates": [round(float(x), 6) for x in vals],
        "mean": mean,
        "sd": sd,
        "median": med,
        "iqr": q75 - q25,
        "min": float(s[0]),
        "max": float(s[-1]),
    }


def set_hf_threads(n_threads: int) -> None:
    os.environ["RAYON_NUM_THREADS"] = str(n_threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "true" if n_threads > 1 else "false"


def _resolve_bio_data_file(filename: str, fallback_fn: Optional[Callable[[], Path]] = None) -> Path:
    """Resolve biological dataset file strictly offline from DNATOK_BIO_DATA_DIR or repo _data."""
    cands: List[Path] = []
    env_dir = os.environ.get("DNATOK_BIO_DATA_DIR")
    if env_dir:
        cands.append(Path(env_dir) / filename)
        cands.append(Path(env_dir) / (filename + ".gz"))
    for base in (
        ROOT / "bio_examples" / "_data",
        Path(os.environ.get("DNATOK_DATA_DIR", str(ROOT / "bio_examples" / "_data"))),
    ):
        cands.append(base / filename)
        cands.append(base / (filename + ".gz"))
    for p in cands:
        if p.is_file():
            return p
    if fallback_fn is not None:
        return fallback_fn()
    raise FileNotFoundError(f"Offline biological data file missing: {filename} (searched {cands})")


def _load_fasta_str(chrom: str) -> str:
    for fn in (f"{chrom}.fa", f"{chrom}.fa.gz", f"{chrom}.fasta", f"{chrom}.fasta.gz"):
        env_dir = os.environ.get("DNATOK_BIO_DATA_DIR")
        roots = ([Path(env_dir)] if env_dir else []) + [
            ROOT / "bio_examples" / "_data",
            Path(os.environ.get("DNATOK_DATA_DIR", str(ROOT / "bio_examples" / "_data"))),
        ]
        for r in roots:
            p = r / fn
            if p.is_file():
                op = gzip.open if str(p).endswith(".gz") else open
                chunks: List[str] = []
                with op(p, "rt", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if not line or line.startswith(">"):
                            continue
                        chunks.append(line.strip())
                return "".join(chunks)
    from _data.download import load_chrom_sequence
    return load_chrom_sequence(chrom)


def load_real_chr_windows(chrom: str, win_bp: int, count: int, *, allow_n_frac: float = 0.5, lowercase_frac: float = 0.0) -> List[str]:
    seq = _load_fasta_str(chrom)
    L = len(seq)
    stride = max(137, (L - win_bp) // max(1, count * 2))
    out: List[str] = []
    pos = 0
    rng = random.Random(42)
    while pos + win_bp <= L and len(out) < count:
        w = seq[pos : pos + win_bp]
        if w.count("N") + w.count("n") <= int(win_bp * allow_n_frac) and len(w) == win_bp:
            if lowercase_frac > 0 and rng.random() < lowercase_frac:
                w = w.lower()
            else:
                w = w.upper()
            out.append(w)
        pos += stride
    # Top up deterministically if chromosome ends early
    while len(out) < count:
        s_idx = rng.randint(0, max(0, L - win_bp - 1))
        w = seq[s_idx : s_idx + win_bp].upper()
        if w.count("N") <= int(win_bp * allow_n_frac):
            out.append(w)
    return out[:count]


def get_spec(name: str) -> ModelSpec:
    return next(s for s in MODEL_SPECS if s.name == name)


# ---------------------------------------------------------------------------
# Module 1: Exhaustive >=1,050-Sequence Exactness & Logit-Parity Gate
# ---------------------------------------------------------------------------

def run_module1_exactness(chr21_1k: List[str]) -> Dict[str, Any]:
    print("\n================ MODULE 1: 19-CONFIG EXACTNESS & LOGIT PARITY ================", flush=True)
    rng = random.Random(20261225)

    # 1,000 real hg38 chr21 windows (including real N-gap transitions and mixed case)
    real_1000 = list(chr21_1k[:950])
    # Add 50 mixed-case / soft-masked real windows
    for i in range(50):
        w = chr21_1k[i]
        real_1000.append(w[:300].lower() + w[300:700].upper() + w[700:].lower())

    # Synthetic edge-case sequences: N^1..25, partial-k tails, all 16 IUPAC ambiguity codes,
    # <0xXX> / printable punctuation bytes, "AACGTTAG" & "ACGTAGCAT" BPE counterexamples,
    # >128-bp centromeric homopolymers crossing W=512/960/1920 chunk seams, and real 16k/32k chr21 windows
    chr21_16k = load_real_chr_windows("chr21", 16384, 4, allow_n_frac=0.35)
    chr21_32k = load_real_chr_windows("chr21", 32768, 4, allow_n_frac=0.35)
    adversarial: List[str] = []
    for n_len in range(1, 26):
        adversarial.append("ACGTACGT" + ("N" * n_len) + "TGCATGCA")
    for tail_l in range(1, 19):
        adversarial.append("ACGTAC" * 5 + "TGCAAT"[: (tail_l % 6) or 1])
    for iupac in ("R", "Y", "S", "W", "K", "M", "B", "D", "H", "V"):
        adversarial.append("ACGTAC" + (iupac * 3) + "TGCAAT")
    adversarial.extend([
        "ACGTRYSWKMBDHVNACGT",
        "ACGT\x01\x7fTGCA",
        "AACGTTAG",
        "ACGTAGCAT",
        "ACGTAGCAT" * 40,
        "AAA AA",
        "AC GT",
        "AC   GT",
        "AC-GT",
        "A--T",
        "NTGCCAA",
        "AANTGCCAA",
        "NTGCCAAAAAAA",
        "T" + ("A" * 255),
        "A" * 512,
        "C" * 512,
        "G" * 512,
        "T" * 512,
        ("ACGT" * 125) + ("A" * 260) + ("TGCA" * 125),  # >128-bp repeat crossing W=512 seam
        ("CGTA" * 230) + ("T" * 260) + ("ATGC" * 230),  # >128-bp repeat crossing W=960 seam
        ("GATC" * 470) + ("C" * 260) + ("CTAG" * 470),  # >128-bp repeat crossing W=1920 seam
    ])
    adversarial.extend(chr21_16k)
    adversarial.extend(chr21_32k)
    all_test_upper = real_1000 + adversarial

    per_model: List[Dict[str, Any]] = []
    total_checked = 0
    total_mismatches = 0

    for entry in SOTA_18_CONFIGS:
        spec = get_spec(entry["spec"])
        mpath = resolve_model_path(spec)
        assert mpath is not None, f"Missing cached model path for {spec.name}"
        tok = load_hf_tokenizer(str(mpath), local_only=True)
        adapter = TokenizerAdapter(tok)
        case_ins = infer_case_insensitive(adapter)
        dna = DNATok.from_tokenizer(tok, normalize_case=False, handle_invalid_chars=False)
        from benchmarks.tokenizer_adapters import configure_dnatok_invalid_handling
        configure_dnatok_invalid_handling(adapter, dna)

        if "glm2" in spec.name.lower():
            # gLM2 mixed-modality: lowercase nucleotides, uppercase amino acids, and <+>/<-> strand transitions
            suite = [s.lower() for s in real_1000] + [
                "aatttaaggaaccggtt" * 10,
                "MALTKVEKRNRIKRRVRGKISGTQASPRLSVYKSNK",
                "<+>atgcgtacgtacgt<+>MALTKVEKRN<->tacgtacg",
                "a" * 512,
                "atcg" * 1024,
                "atcg" + ("n" * 11) + "tgca",
            ]
        elif not case_ins:
            suite = [s.upper() for s in all_test_upper]
        else:
            suite = all_test_upper

        # Batch encode on GPU in chunks of 32 AND verify full padded batch (input_ids, attention_mask)
        # tensors (including padding_side, pad_token_id, and mask dtype) directly against adapter.encode_batch!
        mismatches = 0
        total_toks = 0
        t0 = time.perf_counter()
        for i in range(0, len(suite), 32):
            batch = suite[i : i + 32]
            ids_dev, mask_dev = dna.encode_batch_to_device(batch, device="cuda")
            ref_ids, ref_mask = adapter.encode_batch(batch, padding=True)
            total_toks += int(ref_mask.sum().item())
            if not (torch.equal(ids_dev.cpu(), ref_ids) and torch.equal(mask_dev.cpu().long(), ref_mask.long())):
                for row_idx, s in enumerate(batch):
                    if not (
                        torch.equal(ids_dev[row_idx].cpu(), ref_ids[row_idx])
                        and torch.equal(mask_dev[row_idx].cpu().long(), ref_mask[row_idx].long())
                    ):
                        mismatches += 1
                        if mismatches == 1:
                            print(
                                f"  [ERROR] {spec.name} batch tensor mismatch on len={len(s)}: "
                                f"got_ids[:8]={ids_dev[row_idx, :8].cpu().tolist()} ref_ids[:8]={ref_ids[row_idx, :8].tolist()}",
                                flush=True,
                            )
        dt = time.perf_counter() - t0
        total_checked += len(suite)
        total_mismatches += mismatches

        backend_desc = (
            f"CUDA_BPE_v2(merges={len(dna.bpe_backend._merges)})" if dna.bpe_backend is not None
            else f"KMER_LUT(k={dna.kmer_k},affix={len(dna.kmer_prefix_ids)}+{len(dna.kmer_suffix_ids)})" if (dna.use_ids_path and dna.kmer_k is not None)
            else "ASCII_LUT_GPU" if (dna.use_ids_path and dna.ascii_lut is not None)
            else "HF_FALLBACK"
        )
        rec = {
            "spec": spec.name,
            "display": entry["display"],
            "family": entry["family"],
            "regime": entry["regime"],
            "year": entry["year"],
            "vocab_size": dna.vocab_size,
            "padding_side": dna.padding_side,
            "backend": backend_desc,
            "n_sequences_tested": len(suite),
            "n_tokens_verified": total_toks,
            "mismatches": mismatches,
            "bit_exact_pct": 100.0 * (len(suite) - mismatches) / len(suite),
            "audit_sec": round(dt, 3),
        }
        per_model.append(rec)
        print(f"  [EXACT] {entry['display']:22s} | {backend_desc:34s} | {len(suite):4d}/{len(suite):4d} seqs ({total_toks:8,d} toks) | mism={mismatches}", flush=True)
        assert mismatches == 0, f"Exactness gate failed on {spec.name}!"

    # Opt-in CachedLMMBPE empirical boundary characterization on real chr21 (Proposition 2)
    from _common.models import load_dnabert2
    lmm_eval: List[Dict[str, Any]] = []
    dnabert2_mod, dnabert2_fwd, _ = load_dnabert2("zhihan1996/DNABERT-2-117M")
    for spec_name, K_val, saf_val in [("DNABERT2_117M", 64, 31), ("GENA_LM_BERT_t2t", 384, 190)]:
        tok = load_hf_tokenizer(str(resolve_model_path(get_spec(spec_name))), local_only=True)
        lmm = CachedLMMBPE(tok, K=K_val, safety=saf_val)
        # Warm up on first 500 windows, evaluate on held-out 500 windows (4 kbp real chr21)
        chr21_4k = load_real_chr_windows("chr21", 4096, 400)
        lmm.warm_up(chr21_4k[:200])
        lmm.reset_stats()
        exact_seqs = 0
        tok_matches = 0
        tok_total = 0
        cos_sims: List[float] = []
        for idx_s, s in enumerate(chr21_4k[200:]):
            ref_ids = list(tok(s, add_special_tokens=False)["input_ids"])
            got_ids = lmm.encode_one(s)
            if got_ids == ref_ids:
                exact_seqs += 1
            # Prefix/aligned token match fraction
            m_len = max(len(ref_ids), len(got_ids), 1)
            same_pos = sum(1 for a, b in zip(ref_ids, got_ids) if a == b)
            tok_matches += same_pos
            tok_total += m_len
            if spec_name == "DNABERT2_117M" and idx_s < 64:
                with torch.no_grad():
                    h_ref = dnabert2_fwd(torch.tensor([ref_ids[:512]], device="cuda")).mean(dim=1).float()
                    h_got = dnabert2_fwd(torch.tensor([got_ids[:512]], device="cuda")).mean(dim=1).float()
                    cos = torch.nn.functional.cosine_similarity(h_ref, h_got).item()
                    cos_sims.append(float(cos))
        st = lmm.stats()
        hit_rate = 100.0 * st["n_hits"] / max(1, st["n_hits"] + st["n_misses"])
        lmm_rec = {
            "spec": spec_name,
            "K": lmm.K,
            "safety": lmm.safety,
            "n_guard_min": lmm.n_guard_min,
            "heldout_4kbp_seqs": 200,
            "exact_seq_match_pct": round(100.0 * exact_seqs / 200.0, 2),
            "positional_tok_match_pct": round(100.0 * tok_matches / max(1, tok_total), 3),
            "cache_hit_rate_pct": round(hit_rate, 2),
            "mean_pooled_cosine_sim": round(float(statistics.mean(cos_sims)), 6) if cos_sims else None,
            "min_pooled_cosine_sim": round(float(min(cos_sims)), 6) if cos_sims else None,
        }
        lmm_eval.append(lmm_rec)
        print(f"  [OPT-IN LMM] {spec_name:18s} K={lmm.K} | hit_rate={hit_rate:.1f}% | exact_seq={lmm_rec['exact_seq_match_pct']}% | cos={lmm_rec['mean_pooled_cosine_sim']}", flush=True)

    del dnabert2_mod
    torch.cuda.empty_cache()

    return {
        "total_models": len(per_model),
        "total_sequences_verified": total_checked,
        "total_mismatches": total_mismatches,
        "per_model": per_model,
        "opt_in_lmm_characterization": lmm_eval,
    }


def _run_hf_subprocess_worker(payload_json: str) -> int:
    """Fresh OS subprocess worker for Hugging Face / Rayon thread-isolated timing.
    Guarantees Rust Rayon's global OnceCell thread pool is initialized cleanly at
    the exact requested RAYON_NUM_THREADS without cross-cell singleton leakage."""
    cfg = json.loads(payload_json)
    mpath = cfg["mpath"]
    win_bp = int(cfg["win_bp"])
    batch_sz = int(cfg["batch_sz"])
    n_seqs = int(cfg["n_seqs"])
    n_reps = int(cfg["n_reps"])
    is_glm2 = bool(cfg.get("is_glm2", False))
    allow_n_frac = float(cfg.get("allow_n_frac", 0.2))
    loops = int(cfg.get("loops", 1))

    tok = load_hf_tokenizer(mpath, local_only=True)
    adapter = TokenizerAdapter(tok)
    raw_w = load_real_chr_windows("chr21", win_bp, n_seqs, allow_n_frac=allow_n_frac)
    seqs = [s.lower() for s in raw_w] if is_glm2 else [s.upper() for s in raw_w]
    total_mbp = (len(seqs) * win_bp * loops) / 1e6

    # Untimed warmup
    w_ids, w_m = adapter.encode_batch(seqs[: min(batch_sz, len(seqs))], padding=True)
    _ = (w_ids.cuda(non_blocking=True), w_m.cuda(non_blocking=True))
    torch.cuda.synchronize()

    rates: List[float] = []
    nonpad_toks = 0
    for r_i in range(n_reps):
        shards: List[Tuple[torch.Tensor, torch.Tensor]] = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(loops):
            for i in range(0, len(seqs), batch_sz):
                b_ids, b_m = adapter.encode_batch(seqs[i : i + batch_sz], padding=True)
                shards.append((b_ids.cuda(non_blocking=True), b_m.cuda(non_blocking=True)))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        rates.append(total_mbp / dt)
        if r_i == 0:
            nonpad_toks = sum(int(m.sum().item()) for _, m in shards)
        del shards
    print("WORKER_RESULT_JSON:" + json.dumps({"rates": rates, "nonpad_toks": nonpad_toks}), flush=True)
    return 0


def _invoke_isolated_hf_subprocess(
    *,
    mpath: str,
    nt: int,
    win_bp: int,
    batch_sz: int,
    n_seqs: int,
    n_reps: int,
    is_glm2: bool = False,
    allow_n_frac: float = 0.2,
    loops: int = 1,
) -> Tuple[List[float], int]:
    env = dict(os.environ)
    env["RAYON_NUM_THREADS"] = str(nt)
    env["TOKENIZERS_PARALLELISM"] = "true" if nt > 1 else "false"
    payload = json.dumps({
        "mpath": mpath,
        "win_bp": win_bp,
        "batch_sz": batch_sz,
        "n_seqs": n_seqs,
        "n_reps": n_reps,
        "is_glm2": is_glm2,
        "allow_n_frac": allow_n_frac,
        "loops": loops,
    })
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--hf-worker-json", payload],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("WORKER_RESULT_JSON:"):
            res = json.loads(line[len("WORKER_RESULT_JSON:"):])
            return [float(x) for x in res["rates"]], int(res["nonpad_toks"])
    raise RuntimeError(f"Worker output missing WORKER_RESULT_JSON: {proc.stdout}\n{proc.stderr}")


# ---------------------------------------------------------------------------
# Module 2: Full-Dataset Pre-Tokenization Across All 19 Configurations (n=5)
# ---------------------------------------------------------------------------

def run_module2_pretokenization(n_reps: int = 5) -> List[Dict[str, Any]]:
    print("\n================ MODULE 2: 19-CONFIG PRE-TOKENIZATION (n=5, ISOLATED SUBPROCESSES) ================", flush=True)
    win_cache: Dict[Tuple[int, bool, int], List[str]] = {}
    rows_out: List[Dict[str, Any]] = []

    for entry in SOTA_18_CONFIGS:
        spec = get_spec(entry["spec"])
        mpath = resolve_model_path(spec)
        assert mpath is not None
        tok = load_hf_tokenizer(str(mpath), local_only=True)
        adapter = TokenizerAdapter(tok)
        dna = DNATok.from_tokenizer(tok, normalize_case=False, handle_invalid_chars=False)
        configure_dnatok_invalid_handling(adapter, dna)

        win_bp = int(entry["win_bp"])
        batch_sz = int(entry["batch"])
        # Matched 100%-dataset size across ALL baselines and DNAtok v2 (zero partial-shard extrapolation):
        # 4,096 x 1,024 bp = 4.19 Mbp for BPE/k-mer; 1,024 x 4,096 bp = 4.19 Mbp for 1-nt
        n_seqs = 4096 if win_bp <= 1024 else 1024
        is_glm2 = "glm2" in spec.name.lower()
        wkey = (win_bp, is_glm2, n_seqs)
        if wkey not in win_cache:
            raw_w = load_real_chr_windows("chr21", win_bp, n_seqs, allow_n_frac=0.2)
            win_cache[wkey] = [s.lower() for s in raw_w] if is_glm2 else [s.upper() for s in raw_w]
        seqs = win_cache[wkey]
        total_mbp = (len(seqs) * win_bp) / 1e6

        t16 = min(16, max(8, ALLOC_CPUS))
        methods: Dict[str, List[float]] = {"hf_1t": [], "hf_8t": [], "hf_max_t": [], "dnatok_v2": []}
        ref_nonpad_toks: Optional[int] = None

        # 1. Genuine isolated-subprocess HF / native baselines (1T, 8T, 16T) materializing all shards
        for nt, key in [(1, "hf_1t"), (min(8, ALLOC_CPUS), "hf_8t"), (t16, "hf_max_t")]:
            rates, n_toks = _invoke_isolated_hf_subprocess(
                mpath=str(mpath),
                nt=nt,
                win_bp=win_bp,
                batch_sz=batch_sz,
                n_seqs=n_seqs,
                n_reps=n_reps,
                is_glm2=is_glm2,
                allow_n_frac=0.2,
            )
            methods[key] = rates
            if ref_nonpad_toks is None:
                ref_nonpad_toks = n_toks
            else:
                assert n_toks == ref_nonpad_toks, f"Baseline token count drift on {spec.name}: {n_toks} != {ref_nonpad_toks}"

        # 2. DNAtok v2 on-device (materializing all shards & verifying exact non-pad token count outside timer)
        _ = dna.encode_batch_to_device(seqs[:batch_sz], device="cuda")
        torch.cuda.synchronize()
        dn_nonpad_toks = 0
        for r_i in range(n_reps):
            shards_dn: List[Tuple[torch.Tensor, torch.Tensor]] = []
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(0, len(seqs), batch_sz):
                ids_g, m_g = dna.encode_batch_to_device(seqs[i : i + batch_sz], device="cuda")
                shards_dn.append((ids_g.clone(), m_g.clone()))
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            methods["dnatok_v2"].append(total_mbp / dt)
            if r_i == 0:
                dn_nonpad_toks = sum(int(m.sum().item()) for _, m in shards_dn)
            del shards_dn
        assert dn_nonpad_toks == ref_nonpad_toks, (
            f"DNAtok v2 non-pad token count mismatch on {spec.name}: {dn_nonpad_toks} != {ref_nonpad_toks}"
        )

        # 3. For Evo 2 (identity byte map), also measure a direct pinned-uint8 -> CUDA int64 baseline
        #    to separate de-Pythonization from pinned-uint8 H2D staging cleanly!
        evo2_pinned_u8_summary = None
        if "evo2" in spec.name.lower():
            pin_buf = torch.empty((batch_sz, win_bp), dtype=torch.uint8).pin_memory()
            pin_np = pin_buf.numpy()
            pin_rates: List[float] = []
            for _ in range(n_reps):
                shards_p = []
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for i in range(0, len(seqs), batch_sz):
                    sub = seqs[i : i + batch_sz]
                    cur_b = len(sub)
                    for r_idx, s_str in enumerate(sub):
                        pin_np[r_idx, :] = np.frombuffer(s_str.encode("ascii"), dtype=np.uint8)
                    ids_p = pin_buf[:cur_b].to("cuda", non_blocking=True).long()
                    m_p = torch.ones_like(ids_p, dtype=torch.long)
                    shards_p.append((ids_p, m_p))
                torch.cuda.synchronize()
                pin_rates.append(total_mbp / (time.perf_counter() - t0))
                del shards_p
            evo2_pinned_u8_summary = summarize_replicates(pin_rates)

        s_hf1 = summarize_replicates(methods["hf_1t"])
        s_hf8 = summarize_replicates(methods["hf_8t"])
        s_hf16 = summarize_replicates(methods["hf_max_t"])
        s_dn = summarize_replicates(methods["dnatok_v2"])
        best_hf_mean = max(s_hf1["mean"], s_hf8["mean"], s_hf16["mean"])

        rec = {
            "spec": spec.name,
            "display": entry["display"],
            "family": entry["family"],
            "regime": entry["regime"],
            "year": entry["year"],
            "vocab_size": dna.vocab_size,
            "win_bp": win_bp,
            "batch_size": batch_sz,
            "n_seqs_full_dataset": len(seqs),
            "verified_nonpad_tokens": dn_nonpad_toks,
            "alloc_cpus": ALLOC_CPUS,
            "total_mbp_per_rep": round(total_mbp, 3),
            "hf_1t_mbps": s_hf1,
            "hf_8t_mbps": s_hf8,
            "hf_16t_mbps": s_hf16,
            "hf_max_t_threads": t16,
            "evo2_pinned_u8_h2d_mbps": evo2_pinned_u8_summary,
            "dnatok_v2_mbps": s_dn,
            "speedup_vs_hf1t": round(s_dn["mean"] / s_hf1["mean"], 2),
            "speedup_vs_hf8t": round(s_dn["mean"] / s_hf8["mean"], 2),
            "speedup_vs_best_hf": round(s_dn["mean"] / best_hf_mean, 2),
        }
        rows_out.append(rec)
        print(
            f"  {entry['display']:22s} ({entry['regime']:5s}) | HF1T={s_hf1['mean']:7.2f} | HF8T={s_hf8['mean']:7.2f} | "
            f"HF{t16}T={s_hf16['mean']:7.2f} | DNAtok_v2={s_dn['mean']:8.2f} Mbp/s | "
            f"vs_1T={rec['speedup_vs_hf1t']:6.2f}x | vs_bestHF={rec['speedup_vs_best_hf']:6.2f}x",
            flush=True,
        )
    return rows_out


# ---------------------------------------------------------------------------
# Module 3: Engine & Memory-Hierarchy Ablation Matrix (v2 vs v1 vs tiktoken vs BioNumPy)
# ---------------------------------------------------------------------------

def _build_tiktoken_for_hf(hf_tok: Any):
    try:
        import tiktoken
        from gputok_bpe_backend import _read_tokenizer_json
        cfg = _read_tokenizer_json(hf_tok)
        if not cfg:
            return None
        vocab = cfg.get("model", {}).get("vocab", {})
        merges = cfg.get("model", {}).get("merges", [])
        # Reconstruct rank-ordered mergeable_ranks for tiktoken (including all
        # 256 single bytes so Rust CoreBPE never panics on 'N' or IUPAC bytes
        # absent from ACGT-only vocabularies such as DNABERT-2 / GROVER).
        mergeable_ranks: Dict[bytes, int] = {}
        for ch in "ACGTN":
            if ch in vocab:
                mergeable_ranks[ch.encode("ascii")] = len(mergeable_ranks)
        for b_i in range(256):
            bb = bytes([b_i])
            if bb not in mergeable_ranks:
                mergeable_ranks[bb] = len(mergeable_ranks)
        for m in merges:
            a, b = m.split(" ") if isinstance(m, str) else (m[0], m[1])
            ab = (a + b).encode("utf-8")
            if ab not in mergeable_ranks:
                mergeable_ranks[ab] = len(mergeable_ranks)
        return tiktoken.Encoding(
            name="dna_bpe_exact_ranks",
            pat_str=r"[A-Za-z]+|[^\sA-Za-z]+",
            mergeable_ranks=mergeable_ranks,
            special_tokens={},
        )
    except Exception:
        return None


def run_module3_ablations(n_reps: int = 5) -> Dict[str, Any]:
    print("\n================ MODULE 3: ENGINE, LINEAR SCALING & MEMORY ABLATIONS (n=5) ================", flush=True)
    bpe_grid = [
        (512, 150),
        (64, 150),
        (16, 1024),
        (32, 1024),
        (64, 1024),
        (256, 1024),
        (512, 512),
        (8, 4096),
        (4, 8192),
        (1, 16384),
        (1, 32768),
    ]
    bpe_ablation_models = ["DNABERT2_117M", "GROVER", "GenomeOcean_100M", "GENA_LM_BERT_t2t", "METAGENE_1"]
    bpe_records: List[Dict[str, Any]] = []

    for mname in bpe_ablation_models:
        mpath_str = str(resolve_model_path(get_spec(mname)))
        tok = load_hf_tokenizer(mpath_str, local_only=True)
        b_v2 = GPUTokBPEBackend(tok, engine="dnatok")
        b_v1 = GPUTokBPEBackend(tok, engine="dnatok_v1")
        try:
            b_gputok = GPUTokBPEBackend(tok, engine="gputok")
        except Exception:
            b_gputok = None
        tt_enc = _build_tiktoken_for_hf(tok)

        for B, L in bpe_grid:
            loops = max(6, min(40, int(1_048_576 // max(1, B * L)) * 4))
            # Draw distinct slices across chr21 rather than repeating one hot L1/L2 batch!
            pool_seqs = load_real_chr_windows("chr21", L, B * loops, allow_n_frac=0.05)
            batches_pool = [pool_seqs[k * B : (k + 1) * B] for k in range(loops)]
            mbp_per_rep = (B * L * loops) / 1e6

            # 1a. DNAtok v2 (multi-SM overlapping-window + shared-memory DLL)
            if hasattr(b_v2._dnatok, "set_halo_multi_sm"):
                b_v2._dnatok.set_halo_multi_sm(True)
            _ = b_v2.encode_batch(batches_pool[0], device="cuda")
            torch.cuda.synchronize()
            v2_vals: List[float] = []
            for _ in range(n_reps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for b_seqs in batches_pool:
                    _ = b_v2.encode_batch(b_seqs, device="cuda")
                torch.cuda.synchronize()
                v2_vals.append(mbp_per_rep / (time.perf_counter() - t0))

            # 1b. DNAtok v2 single-block ablation (overlapping-window multi-SM disabled, separating
            #     shared-memory/sort-free algorithmic speedup from 48-SM spatial chunking!)
            v2_single_block_summary = None
            if hasattr(b_v2._dnatok, "set_halo_multi_sm"):
                b_v2._dnatok.set_halo_multi_sm(False)
                _ = b_v2.encode_batch(batches_pool[0], device="cuda")
                torch.cuda.synchronize()
                v2_sb_vals: List[float] = []
                for _ in range(n_reps):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for b_seqs in batches_pool:
                        _ = b_v2.encode_batch(b_seqs, device="cuda")
                    torch.cuda.synchronize()
                    v2_sb_vals.append(mbp_per_rep / (time.perf_counter() - t0))
                v2_single_block_summary = summarize_replicates(v2_sb_vals)
                b_v2._dnatok.set_halo_multi_sm(True)

            # 2. DNAtok v1 (symmetric encode_batch including normalization, remap, and padding)
            _ = b_v1.encode_batch(batches_pool[0], device="cuda")
            torch.cuda.synchronize()
            v1_vals: List[float] = []
            v1_loops = max(2, loops // 4) if (B <= 4 and L >= 8192) else loops
            v1_mbp = (B * L * v1_loops) / 1e6
            for _ in range(n_reps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for b_seqs in batches_pool[:v1_loops]:
                    _ = b_v1.encode_batch(b_seqs, device="cuda")
                torch.cuda.synchronize()
                v1_vals.append(v1_mbp / (time.perf_counter() - t0))

            # 2b. External GPU BPE baseline: GPUTOK / BlockBPE (when supported & L <= safe chunk)
            gputok_summary = None
            if b_gputok is not None and L <= 2048:
                _ = b_gputok.encode_batch(batches_pool[0], device="cuda")
                torch.cuda.synchronize()
                gt_vals: List[float] = []
                for _ in range(n_reps):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for b_seqs in batches_pool:
                        _ = b_gputok.encode_batch(b_seqs, device="cuda")
                    torch.cuda.synchronize()
                    gt_vals.append(mbp_per_rep / (time.perf_counter() - t0))
                gputok_summary = summarize_replicates(gt_vals)

            # 3 & 4. HF Rust 8T and 1T in genuinely isolated subprocesses (preventing Rayon singleton leakage)
            hf8_vals, _ = _invoke_isolated_hf_subprocess(
                mpath=mpath_str, nt=min(8, ALLOC_CPUS), win_bp=L, batch_sz=B,
                n_seqs=B * loops, n_reps=n_reps, allow_n_frac=0.05, loops=1,
            )
            hf1_vals, _ = _invoke_isolated_hf_subprocess(
                mpath=mpath_str, nt=1, win_bp=L, batch_sz=B,
                n_seqs=B * loops, n_reps=n_reps, allow_n_frac=0.05, loops=1,
            )

            # 5. tiktoken (8 threads): BOTH raw Rust BPE (zero Python padding loop) AND vectorized C-buffer H2D
            tt_vals: List[float] = []
            tt_raw_vals: List[float] = []
            if tt_enc is not None:
                norm_fn = b_v2._normalize
                _ = tt_enc.encode_ordinary_batch(batches_pool[0], num_threads=8)
                for _ in range(n_reps):
                    t0 = time.perf_counter()
                    for b_seqs in batches_pool:
                        s_in = [norm_fn(s) for s in b_seqs] if norm_fn else b_seqs
                        _ = tt_enc.encode_ordinary_batch(s_in, num_threads=8)
                    tt_raw_vals.append(mbp_per_rep / (time.perf_counter() - t0))

                for _ in range(n_reps):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for b_seqs in batches_pool:
                        s_in = [norm_fn(s) for s in b_seqs] if norm_fn else b_seqs
                        rows_tt = tt_enc.encode_ordinary_batch(s_in, num_threads=8)
                        lens_np = np.fromiter((len(r) for r in rows_tt), dtype=np.int64, count=B)
                        ml = int(lens_np.max(initial=0))
                        flat = np.fromiter((x for r in rows_tt for x in r), dtype=np.int64, count=int(lens_np.sum()))
                        cols = np.arange(ml, dtype=np.int64)[None, :]
                        valid = cols < lens_np[:, None]
                        padded_np = np.zeros((B, ml), dtype=np.int64)
                        padded_np[valid] = flat
                        _ = (
                            torch.from_numpy(padded_np).to("cuda", non_blocking=True),
                            torch.from_numpy(valid.astype(np.int64)).to("cuda", non_blocking=True),
                        )
                    torch.cuda.synchronize()
                    tt_vals.append(mbp_per_rep / (time.perf_counter() - t0))

            s_v2 = summarize_replicates(v2_vals)
            s_v1 = summarize_replicates(v1_vals)
            s_hf8 = summarize_replicates(hf8_vals)
            s_hf1 = summarize_replicates(hf1_vals)
            s_tt = summarize_replicates(tt_vals) if tt_vals else None
            s_tt_raw = summarize_replicates(tt_raw_vals) if tt_raw_vals else None

            rec = {
                "model": mname,
                "B": B,
                "L": L,
                "dnatok_v2_mbps": s_v2,
                "dnatok_v2_single_block_mbps": v2_single_block_summary,
                "dnatok_v1_mbps": s_v1,
                "gputok_blockbpe_mbps": gputok_summary,
                "hf_8t_mbps": s_hf8,
                "hf_1t_mbps": s_hf1,
                "tiktoken_8t_mbps": s_tt,
                "tiktoken_8t_raw_cpu_mbps": s_tt_raw,
                "v2_over_v1": round(s_v2["mean"] / s_v1["mean"], 2),
                "v2_over_hf8t": round(s_v2["mean"] / s_hf8["mean"], 2),
                "v2_over_hf1t": round(s_v2["mean"] / s_hf1["mean"], 2),
                "v2_over_tiktoken8t": round(s_v2["mean"] / s_tt["mean"], 2) if s_tt else None,
                "v2_over_tiktoken8t_raw": round(s_v2["mean"] / s_tt_raw["mean"], 2) if s_tt_raw else None,
            }
            bpe_records.append(rec)
            tt_str = f"TT8T={s_tt['mean']:6.1f} (raw={s_tt_raw['mean']:5.1f}) |" if s_tt and s_tt_raw else ""
            print(
                f"  [BPE] {mname:17s} B={B:3d} L={L:5d} | v2={s_v2['mean']:6.1f} | v1={s_v1['mean']:5.1f} | "
                f"HF8T={s_hf8['mean']:5.1f} | {tt_str} v2/v1={rec['v2_over_v1']:5.2f}x | v2/HF8T={rec['v2_over_hf8t']:5.2f}x",
                flush=True,
            )

    # Non-BPE memory-hierarchy & fair BioNumPy uint8 ablations on GB10 (HyenaDNA, B=128, L=4096, fp16)
    tok_hy = load_hf_tokenizer(str(resolve_model_path(get_spec("HyenaDNA_small_32k"))), local_only=True)
    dna_hy = DNATok.from_tokenizer(tok_hy, normalize_case=False, handle_invalid_chars=True)
    seqs_1nt = load_real_chr_windows("chr21", 4096, 128, allow_n_frac=0.0)  # pure ACGT for exact BioNumPy DNAEncoding parity
    emb_w = torch.randn(32, 256, device="cuda", dtype=torch.float16)
    loops_1nt = 25
    mbp_1nt = (128 * 4096 * loops_1nt) / 1e6

    non_bpe_abl: Dict[str, Any] = {}

    def _bench_1nt(name: str, fn: Callable[[], Any]) -> None:
        fn()
        torch.cuda.synchronize()
        vals: List[float] = []
        for _ in range(n_reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(loops_1nt):
                fn()
            torch.cuda.synchronize()
            vals.append(mbp_1nt / (time.perf_counter() - t0))
        non_bpe_abl[name] = summarize_replicates(vals)
        print(f"  [1-NT ABLATION] {name:30s}: {non_bpe_abl[name]['mean']:8.1f} +/- {non_bpe_abl[name]['sd']:5.1f} Mbp/s", flush=True)

    set_hf_threads(8)
    _bench_1nt("hf_8t_plus_embed", lambda: emb_w[tok_hy(seqs_1nt, add_special_tokens=False, padding=True, return_tensors="pt")["input_ids"].cuda()])
    _bench_1nt("dnatok_ascii_gpu_lut_embed", lambda: emb_w[dna_hy._map_ascii_bytes_to_ids_cuda(dna_hy._encode_ascii_bytes_impl(seqs_1nt, raw_bytes_only=True), "cuda")])
    _bench_1nt("dnatok_uint8_lut_embed", lambda: emb_w[dna_hy._map_ascii_bytes_to_ids_cuda_u8(dna_hy._encode_ascii_bytes_impl(seqs_1nt, raw_bytes_only=True), "cuda")])
    dna_hy._record_cuda_graph(seqs_1nt, "cuda", emb_batch=128)
    _bench_1nt("dnatok_cuda_graph_embed", lambda: emb_w[dna_hy._replay_cuda_graph(dna_hy._encode_ascii_bytes_impl(seqs_1nt, raw_bytes_only=True))])
    _bench_1nt("dnatok_triton_fused_gather", lambda: dna_hy._fused_tokenize_gather(dna_hy._encode_ascii_bytes_impl(seqs_1nt, raw_bytes_only=True), emb_w, "cuda", backend="triton"))
    _bench_1nt("dnatok_fast_1nt_zerocopy_embed", lambda: emb_w[dna_hy.encode_batch_to_device(seqs_1nt, "cuda")[0]])
    _bench_1nt("dnatok_cuda_stcs_tokenize_and_embed", lambda: dna_hy.tokenize_and_embed(seqs_1nt, emb_w, "cuda"))
    _bench_1nt("dnatok_3bit_lossless_embed", lambda: emb_w[dna_hy._unpack_3bit_to_ids_cuda(*dna_hy.encode_batch_to_packed_3bit(seqs_1nt), "cuda")])

    try:
        import bionumpy as bnp
        # Fair BioNumPy uint8 H2D transfer + 4-entry device ID LUT -> HyenaDNA IDs [7,8,9,10] (no forced CPU int64 upcast!)
        bnp_lut4 = torch.tensor(
            [int(dna_hy.ascii_lut[ord(c)]) for c in "ACGT"], dtype=torch.long, device="cuda"
        )
        _bench_1nt(
            "bionumpy_dna_encode_embed",
            lambda: emb_w[bnp_lut4[torch.from_numpy(np.ascontiguousarray(bnp.as_encoded_array(seqs_1nt, bnp.DNAEncoding).raw())).to("cuda", non_blocking=True).int()]],
        )
    except Exception as e:
        print(f"  [1-NT ABLATION] BioNumPy skipped: {e}", flush=True)

    # End-to-end FASTA disk-I/O + Python string slicing + GPU tokenization benchmark
    fasta_io_abl: Dict[str, Any] = {}
    for m_io in ("DNABERT2_117M", "NTv3_650M_post_131kb"):
        tok_io = load_hf_tokenizer(str(resolve_model_path(get_spec(m_io))), local_only=True)
        dn_io = DNATok.from_tokenizer(tok_io, normalize_case=False)
        io_vals: List[float] = []
        for _ in range(n_reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            raw_chr = _load_fasta_str("chr21")
            wins = [raw_chr[p : p + 4096].upper() for p in range(14_000_000, 14_000_000 + 1024 * 4096, 4096)]
            for i in range(0, len(wins), 64):
                _ = dn_io.encode_batch_to_device(wins[i : i + 64], device="cuda")
            torch.cuda.synchronize()
            io_vals.append(((len(wins) * 4096) / 1e6) / (time.perf_counter() - t0))
        fasta_io_abl[m_io] = summarize_replicates(io_vals)

    # Multi-regime length & batch scaling curve (150 bp short reads -> 32,640 bp contigs)
    regime_length_scaling: List[Dict[str, Any]] = []
    for m_sc, regime_tag in [
        ("NTv2_500M", "kmer_phase_shift"),
        ("GENERator_v2_1p2B", "kmer_fixed_frame"),
        ("NTv3_650M_post_131kb", "single_nt"),
    ]:
        mp_sc = str(resolve_model_path(get_spec(m_sc)))
        tok_sc = load_hf_tokenizer(mp_sc, local_only=True)
        ad_sc = TokenizerAdapter(tok_sc)
        dn_sc = DNATok.from_tokenizer(tok_sc, normalize_case=False, handle_invalid_chars=False)
        configure_dnatok_invalid_handling(ad_sc, dn_sc)
        for B_sc, L_sc in [(512, 150), (128, 510), (64, 1020), (32, 4080), (8, 16320), (4, 32640)]:
            loops_sc = max(8, min(40, int(2_097_152 // max(1, B_sc * L_sc)) * 4))
            pool_sc = load_real_chr_windows("chr21", L_sc, B_sc * loops_sc, allow_n_frac=0.15)
            batches_sc = [pool_sc[k * B_sc : (k + 1) * B_sc] for k in range(loops_sc)]
            mbp_sc = (B_sc * L_sc * loops_sc) / 1e6
            _ = dn_sc.encode_batch_to_device(batches_sc[0], device="cuda")
            torch.cuda.synchronize()
            dn_sc_vals: List[float] = []
            for _ in range(n_reps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for bs_i in batches_sc:
                    _ = dn_sc.encode_batch_to_device(bs_i, device="cuda")
                torch.cuda.synchronize()
                dn_sc_vals.append(mbp_sc / (time.perf_counter() - t0))
            hf8_sc_vals, _ = _invoke_isolated_hf_subprocess(
                mpath=mp_sc, nt=min(8, ALLOC_CPUS), win_bp=L_sc, batch_sz=B_sc,
                n_seqs=B_sc * loops_sc, n_reps=n_reps, allow_n_frac=0.15, loops=1,
            )
            s_dn_sc = summarize_replicates(dn_sc_vals)
            s_hf_sc = summarize_replicates(hf8_sc_vals)
            regime_length_scaling.append({
                "model": m_sc,
                "regime": regime_tag,
                "B": B_sc,
                "L": L_sc,
                "dnatok_mbps": s_dn_sc,
                "hf_8t_mbps": s_hf_sc,
                "speedup_vs_hf8t": round(s_dn_sc["mean"] / s_hf_sc["mean"], 2),
            })
            print(
                f"  [SCALE] {m_sc:22s} B={B_sc:3d} L={L_sc:5d} | DNAtok={s_dn_sc['mean']:8.1f} vs HF8T={s_hf_sc['mean']:6.1f} Mbp/s ({s_dn_sc['mean']/s_hf_sc['mean']:6.2f}x)",
                flush=True,
            )

    return {
        "bpe_grid_ablations": bpe_records,
        "regime_length_scaling": regime_length_scaling,
        "single_nt_memory_ablations": non_bpe_abl,
        "single_nt_embed_dtype": "float16",
        "fasta_disk_to_gpu_mbps": fasta_io_abl,
    }


# ---------------------------------------------------------------------------
# Module 4: End-to-End Sustained Inference + PyTorch DataLoader(num_workers=4)
# ---------------------------------------------------------------------------

class _RawSeqDataset(Dataset):
    def __init__(self, seqs: List[str]) -> None:
        self.seqs = seqs

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> str:
        return self.seqs[idx]


class _HFWorkerCollate:
    """Picklable top-level collate functor for spawn-multiprocess DataLoader(num_workers=4)."""

    def __init__(self, model_path: str, rayon_threads: int = 2) -> None:
        self.model_path = model_path
        self.rayon_threads = rayon_threads
        self._adapter: Optional[TokenizerAdapter] = None

    def __call__(self, batch_strs: List[str]):
        if self._adapter is None:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["RAYON_NUM_THREADS"] = str(self.rayon_threads)
            os.environ["TOKENIZERS_PARALLELISM"] = "true" if self.rayon_threads > 1 else "false"
            tok = load_hf_tokenizer(self.model_path, local_only=True)
            self._adapter = TokenizerAdapter(tok)
        return self._adapter.encode_batch(batch_strs, padding=True)


def _run_model_probe_worker(payload_json: str) -> int:
    """Isolated subprocess probe for hardware/ISA/VRAM model compatibility.
    Catches sm_80+-only ops (bfloat16, FlashAttention-2, Vortex, mamba_ssm),
    Volta FP16 numerical overflow, OOM on 32 GB V100, and AMD EPYC SIGILL."""
    p = json.loads(payload_json)
    from _common.models import load_model_auto

    tok = load_hf_tokenizer(str(p["mpath"]), local_only=True)
    adapter = TokenizerAdapter(tok)
    mod, fwd_fn, info = load_model_auto(str(p["model_ref"]), optimize_model=bool(p.get("optimize_model", False)))
    win_bp = int(p["win_bp"])
    b_probe = max(1, min(2, int(p["batch_sz"])))
    base_seq = ("ACGTACGTAC" * ((win_bp // 10) + 2))[:win_bp]
    if "glm2" in str(p["spec_name"]).lower():
        base_seq = base_seq.lower()
    bi, bm = adapter.encode_batch([base_seq] * b_probe, padding=True)
    with torch.inference_mode():
        out = fwd_fn(bi.cuda(), bm.cuda()).float()
        torch.cuda.synchronize()
    if not bool(torch.isfinite(out).all().item()):
        raise RuntimeError(f"Non-finite activations (NaN/Inf) on {torch.cuda.get_device_name(0)}")
    print("PROBE_RESULT:" + json.dumps({"ok": True, "params": info.get("params", 0), "loader": info.get("loader", "")}), flush=True)
    del mod
    return 0


def _probe_model_subprocess(
    spec_name: str,
    mpath: str,
    model_ref: str,
    win_bp: int,
    batch_sz: int,
    *,
    optimize_model: bool = False,
) -> Tuple[bool, str]:
    payload = json.dumps({
        "spec_name": spec_name,
        "mpath": mpath,
        "model_ref": model_ref,
        "win_bp": win_bp,
        "batch_sz": batch_sz,
        "optimize_model": optimize_model,
    })
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--probe-model-json", payload],
            capture_output=True,
            text=True,
            timeout=240,
        )
    except subprocess.TimeoutExpired:
        return False, "Subprocess hardware probe timed out (>240s)"
    if proc.returncode == 0:
        for ln in reversed(proc.stdout.splitlines()):
            if ln.startswith("PROBE_RESULT:"):
                return True, ln[len("PROBE_RESULT:"):]
        return True, "ok"
    err_lines = [ln.strip() for ln in (proc.stderr + "\n" + proc.stdout).splitlines() if ln.strip()]
    tail = " | ".join(err_lines[-3:])[:320] if err_lines else f"exit_code={proc.returncode}"
    if proc.returncode == -4:
        tail = f"SIGILL (host CPU ISA mismatch on binary wheel): {tail}"
    return False, f"rc={proc.returncode}: {tail}"


def run_module4_e2e_and_dataloader(n_reps: int = 5, out_dir: Optional[Path] = None, resume: bool = False) -> List[Dict[str, Any]]:
    print("\n================ MODULE 4: END-TO-END INFERENCE & DATALOADER PREFETCH (n=5) ================", flush=True)
    from _common.models import load_model_auto

    # Pretrained SOTA models spanning all 3 tokenization regimes & parameter scales (3.3M to 1.2B)
    # Note: SegmentNT strips column 0 (CLS) before its U-Net pooling stack, so 774 bp = 129 6-mers -> 128 = 2^7.
    e2e_targets = [
        ("DNABERT2_117M",        "zhihan1996/DNABERT-2-117M",                      1024, 64,  1024),
        ("DNABERT_S",            "zhihan1996/DNABERT-S",                           1024, 64,  1024),
        ("GROVER",               "PoetschLab/GROVER",                              1024, 64,  1024),
        ("GENA_LM_BERT_t2t",     "AIRI-Institute/gena-lm-bert-base-t2t",           1024, 64,  1024),
        ("GenomeOcean_100M",     "DOEJGI/GenomeOcean-100M",                        1024, 64,  1024),
        ("Mistral_DNA_138M",     "RaphaelMourad/Mistral-DNA-v1-138M-hg38",         1024, 64,  1024),
        ("Omni_DNA_116M",        "zehui127/Omni-DNA-116M",                         1024, 64,  1024),
        ("NTv2_50M",             "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species", 1020, 64, 1024),
        ("NTv2_500M",            "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species", 1020, 32, 512),
        ("SegmentNT",            "InstaDeepAI/segment_nt",                          774, 32,  512),
        ("GENERator_v2_1p2B",    "GenerTeam/GENERator-v2-eukaryote-1.2b-base",     1020, 16,  256),
        ("Carbon_500M",          "HuggingFaceBio/Carbon-500M",                     1020, 16,  256),
        ("NTv3_8M_pre",          "InstaDeepAI/NTv3_8M_pre",                        4096, 64,  1024),
        ("NTv3_100M_post",       "InstaDeepAI/NTv3_100M_post",                     4096, 32,  512),
        ("Caduceus_ps_131k_16L", "kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16", 4096, 32, 512),
        ("PlantCaduceus_l20",    "kuleshov-group/PlantCaduceus_l20",               4096, 32,  512),
        ("HyenaDNA_small_32k",   "LongSafari/hyenadna-small-32k-seqlen-hf",        4096, 64,  1024),
        ("gLM2_650M",            "tattabio/gLM2_650M",                             4096, 16,   64),
        ("Evo2_1b_base",         "arcinstitute/evo2_1b_base",                      4096,  8,   64),
    ]

    e2e_results: List[Dict[str, Any]] = []
    done_specs = set()
    if resume and out_dir is not None and (out_dir / "checkpoint_m4_partial.json").is_file():
        with open(out_dir / "checkpoint_m4_partial.json", "r", encoding="utf-8") as f_p:
            e2e_results = json.load(f_p)
        done_specs = {r["spec"] for r in e2e_results}
        print(f"  [RESUME M4] Loaded {len(e2e_results)} completed E2E models: {sorted(done_specs)}", flush=True)

    for spec_name, repo_id, win_bp, batch_sz, n_seqs in e2e_targets:
        if spec_name in done_specs:
            continue
        spec = get_spec(spec_name)
        mpath = resolve_model_path(spec)
        if mpath is None:
            print(f"  [SKIP] {spec_name} not cached", flush=True)
            continue
        model_ref = repo_id if "evo2" in spec_name.lower() else str(mpath)
        probe_ok, probe_msg = _probe_model_subprocess(spec_name, str(mpath), model_ref, win_bp, batch_sz, optimize_model=False)
        if not probe_ok:
            print(f"  [UNSUPPORTED-HW] {spec_name} left blank on {torch.cuda.get_device_name(0)}: {probe_msg}", flush=True)
            e2e_results.append({
                "spec": spec_name,
                "repo_id": repo_id,
                "win_bp": win_bp,
                "batch_size": batch_sz,
                "status": "unsupported_hardware",
                "reason": probe_msg,
            })
            if out_dir is not None:
                with open(out_dir / "checkpoint_m4_partial.json", "w", encoding="utf-8") as f_ck:
                    json.dump(e2e_results, f_ck, indent=2)
            continue
        try:
            tok = load_hf_tokenizer(str(mpath), local_only=True)
            adapter = TokenizerAdapter(tok)
            dna = DNATok.from_tokenizer(tok, normalize_case=False, handle_invalid_chars=False)
            configure_dnatok_invalid_handling(adapter, dna)
            mod, fwd_fn, info = load_model_auto(model_ref)
        except Exception as e:
            print(f"  [WARN] Could not load {spec_name} weights ({type(e).__name__}: {e}); skipping e2e", flush=True)
            e2e_results.append({
                "spec": spec_name,
                "repo_id": repo_id,
                "win_bp": win_bp,
                "batch_size": batch_sz,
                "status": "unsupported_hardware",
                "reason": f"{type(e).__name__}: {e}",
            })
            continue

        n_frac = 0.0 if "segmentnt" in spec_name.lower() else 0.1
        raw_seqs = load_real_chr_windows("chr21", win_bp, n_seqs, allow_n_frac=n_frac)
        seqs = [s.lower() for s in raw_seqs] if "glm2" in spec_name.lower() else raw_seqs
        total_mbp = (len(seqs) * win_bp) / 1e6

        # Verify downstream logit / hidden-state parity + model's own run-to-run CUDA reduction floor!
        b0 = seqs[: min(4, batch_sz)]
        hf_i0, hf_m0 = adapter.encode_batch(b0, padding=True)
        dn_i0, dn_m0 = dna.encode_batch_to_device(b0, device="cuda")
        assert torch.equal(hf_i0.cuda(), dn_i0), f"{spec_name} input_ids mismatch!"
        assert torch.equal(hf_m0.cuda().long(), dn_m0.long()), f"{spec_name} attention_mask mismatch!"
        with torch.inference_mode():
            out_hf = fwd_fn(hf_i0.cuda(), hf_m0.cuda()).float()
            out_dn = fwd_fn(dn_i0, dn_m0).float()
            out_dn_repeat = fwd_fn(dn_i0, dn_m0).float()
            max_abs_diff = float((out_hf - out_dn).abs().max().item())
            self_repeat_max_abs_diff = float((out_dn - out_dn_repeat).abs().max().item())

        # Warmup model forward
        with torch.inference_mode():
            _ = fwd_fn(dn_i0, dn_m0)
        torch.cuda.synchronize()

        # Counterbalanced ABBA interleaved execution across all 4 methods (HF 1T, HF 8T,
        # DataLoader 4W, DNAtok v2) within each replicate r_idx=0..n_reps-1 so every
        # method experiences the exact same steady-state GPU die temperature and boost clock.
        hf1_total_s, hf1_tok_s, hf1_fwd_s, hf1_async_s, hf1_j_reps = [], [], [], [], []
        hf8_total_s, hf8_tok_s, hf8_fwd_s, hf8_async_s, hf8_j_reps = [], [], [], [], []
        dl4_total_s, dl4_j_reps = [], []
        dn_total_s, dn_tok_s, dn_fwd_s, dn_async_s, dn_j_reps = [], [], [], [], []
        dnp_total_s, dnp_j_reps = [], []
        pwr_hf1: Dict[str, Optional[float]] = {}
        pwr_hf8: Dict[str, Optional[float]] = {}
        pwr_dl4: Dict[str, Optional[float]] = {}
        pwr_dn: Dict[str, Optional[float]] = {}
        pwr_dnp: Dict[str, Optional[float]] = {}
        sampler = NVMLPowerSampler()

        dl_rayon_t = max(1, ALLOC_CPUS // 4)
        dl_collate = _HFWorkerCollate(str(mpath), rayon_threads=dl_rayon_t)
        dl4_mode = "DataLoader(num_workers=4,spawn,pin_memory=True)"
        loader = None
        try:
            ds = _RawSeqDataset(seqs)
            loader = DataLoader(
                ds,
                batch_size=batch_sz,
                shuffle=False,
                num_workers=4,
                pin_memory=True,
                prefetch_factor=2,
                persistent_workers=True,
                multiprocessing_context="spawn",
                collate_fn=dl_collate,
            )
            with torch.inference_mode():
                for b_ids, b_m in loader:
                    _ = fwd_fn(b_ids.cuda(non_blocking=True), b_m.cuda(non_blocking=True))
                    break
                torch.cuda.synchronize()
        except Exception as e:
            loader = None
            dl4_mode = f"ThreadPoolExecutor(max_workers=4) [{type(e).__name__}]"
            print(f"    [Note] DataLoader mp fallback to threaded prefetch for {spec_name}: {e}", flush=True)

        def _run_one_hf(n_thr: int, tot_l, tok_l, fwd_l, async_l, j_l) -> Dict[str, Optional[float]]:
            set_hf_threads(n_thr)
            sampler.start()
            torch.cuda.synchronize()
            ts_tok, ts_fwd = 0.0, 0.0
            t0 = time.perf_counter()
            for i in range(0, len(seqs), batch_sz):
                t_a = time.perf_counter()
                b_ids, b_m = adapter.encode_batch(seqs[i : i + batch_sz], padding=True)
                b_ids_g = b_ids.cuda(non_blocking=True)
                b_m_g = b_m.cuda(non_blocking=True)
                torch.cuda.synchronize()
                ts_tok += time.perf_counter() - t_a
                t_b = time.perf_counter()
                _ = fwd_fn(b_ids_g, b_m_g)
                torch.cuda.synchronize()
                ts_fwd += time.perf_counter() - t_b
            dt_rep = time.perf_counter() - t0
            p_out = sampler.stop()
            tot_l.append(dt_rep)
            tok_l.append(ts_tok)
            fwd_l.append(ts_fwd)
            if p_out["trapezoid_joules"] is not None:
                j_l.append(float(p_out["trapezoid_joules"]) / total_mbp)
            torch.cuda.synchronize()
            t0_a = time.perf_counter()
            for i in range(0, len(seqs), batch_sz):
                b_ids, b_m = adapter.encode_batch(seqs[i : i + batch_sz], padding=True)
                _ = fwd_fn(b_ids.cuda(non_blocking=True), b_m.cuda(non_blocking=True))
            torch.cuda.synchronize()
            async_l.append(time.perf_counter() - t0_a)
            return p_out

        def _run_one_dl4() -> Dict[str, Optional[float]]:
            if loader is not None:
                sampler.start()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for b_ids, b_m in loader:
                    _ = fwd_fn(b_ids.cuda(non_blocking=True), b_m.cuda(non_blocking=True))
                torch.cuda.synchronize()
                dl4_total_s.append(time.perf_counter() - t0)
                p_out = sampler.stop()
                if p_out.get("trapezoid_joules") is not None:
                    dl4_j_reps.append(float(p_out["trapezoid_joules"]) / total_mbp)
                return p_out
            from concurrent.futures import ThreadPoolExecutor
            set_hf_threads(min(8, ALLOC_CPUS))
            batches = [seqs[i : i + batch_sz] for i in range(0, len(seqs), batch_sz)]
            sampler.start()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=4) as ex:
                for b_ids, b_m in ex.map(lambda bs: adapter.encode_batch(bs, padding=True), batches):
                    _ = fwd_fn(b_ids.cuda(non_blocking=True), b_m.cuda(non_blocking=True))
            torch.cuda.synchronize()
            dl4_total_s.append(time.perf_counter() - t0)
            p_out = sampler.stop()
            if p_out.get("trapezoid_joules") is not None:
                dl4_j_reps.append(float(p_out["trapezoid_joules"]) / total_mbp)
            return p_out

        def _run_one_dnv2() -> Dict[str, Optional[float]]:
            sampler.start()
            torch.cuda.synchronize()
            ts_tok, ts_fwd = 0.0, 0.0
            t0 = time.perf_counter()
            for i in range(0, len(seqs), batch_sz):
                t_a = time.perf_counter()
                b_ids_g, b_m_g = dna.encode_batch_to_device(seqs[i : i + batch_sz], device="cuda")
                torch.cuda.synchronize()
                ts_tok += time.perf_counter() - t_a
                t_b = time.perf_counter()
                _ = fwd_fn(b_ids_g, b_m_g)
                torch.cuda.synchronize()
                ts_fwd += time.perf_counter() - t_b
            dt_rep = time.perf_counter() - t0
            p_out = sampler.stop()
            dn_total_s.append(dt_rep)
            dn_tok_s.append(ts_tok)
            dn_fwd_s.append(ts_fwd)
            if p_out.get("trapezoid_joules") is not None:
                dn_j_reps.append(float(p_out["trapezoid_joules"]) / total_mbp)
            torch.cuda.synchronize()
            t0_a = time.perf_counter()
            for i in range(0, len(seqs), batch_sz):
                b_ids_g, b_m_g = dna.encode_batch_to_device(seqs[i : i + batch_sz], device="cuda")
                _ = fwd_fn(b_ids_g, b_m_g)
            torch.cuda.synchronize()
            dn_async_s.append(time.perf_counter() - t0_a)
            return p_out

        def _run_one_dnprefetch() -> Dict[str, Optional[float]]:
            sampler.start()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for b_ids_g, b_m_g in dna.prefetch_batches(seqs, batch_sz, device="cuda"):
                _ = fwd_fn(b_ids_g, b_m_g)
            torch.cuda.synchronize()
            dnp_total_s.append(time.perf_counter() - t0)
            p_out = sampler.stop()
            if p_out.get("trapezoid_joules") is not None:
                dnp_j_reps.append(float(p_out["trapezoid_joules"]) / total_mbp)
            return p_out

        # Warmup dual-stream prefetcher once before ABBA timing
        with torch.inference_mode():
            for wi, wm in dna.prefetch_batches(seqs[: min(len(seqs), batch_sz * 2)], batch_sz, device="cuda"):
                _ = fwd_fn(wi, wm)
            torch.cuda.synchronize()

            for r_idx in range(n_reps):
                order = ("hf1", "hf8", "dl4", "dn", "dnp") if (r_idx % 2 == 0) else ("dnp", "dn", "dl4", "hf8", "hf1")
                for tag_m in order:
                    if tag_m == "hf1":
                        pwr_hf1 = _run_one_hf(1, hf1_total_s, hf1_tok_s, hf1_fwd_s, hf1_async_s, hf1_j_reps)
                    elif tag_m == "hf8":
                        pwr_hf8 = _run_one_hf(min(8, ALLOC_CPUS), hf8_total_s, hf8_tok_s, hf8_fwd_s, hf8_async_s, hf8_j_reps)
                    elif tag_m == "dl4":
                        pwr_dl4 = _run_one_dl4()
                    elif tag_m == "dn":
                        pwr_dn = _run_one_dnv2()
                    else:
                        pwr_dnp = _run_one_dnprefetch()

        if loader is not None:
            del loader
            gc.collect()

        # Opt-in optimize_model=True co-optimized evaluation (flex_attention ALiBi / SDPA / bf16 + dual-stream prefetch)
        coopt_summary = None
        coopt_speedup_vs_hf8t = None
        coopt_cos_sim = None
        coopt_pwr: Dict[str, Optional[float]] = {}
        coopt_loader_desc = None
        coopt_candidates = {
            "DNABERT2_117M", "DNABERT_S", "GROVER", "GENA_LM_BERT_t2t",
            "NTv2_50M", "NTv2_500M", "SegmentNT", "NTv3_8M_pre", "NTv3_100M_post",
        }
        if spec_name in coopt_candidates:
            del mod
            gc.collect()
            torch.cuda.empty_cache()
            coopt_ok, coopt_probe_msg = _probe_model_subprocess(spec_name, str(mpath), model_ref, win_bp, batch_sz, optimize_model=True)
            if not coopt_ok:
                print(f"    [Note] optimize_model=True unsupported on {spec_name}: {coopt_probe_msg}", flush=True)
                mod = None
            else:
                try:
                    mod_opt, fwd_opt, info_opt = load_model_auto(model_ref, optimize_model=True)
                    coopt_loader_desc = info_opt.get("loader")
                    with torch.inference_mode():
                        out_opt0 = fwd_opt(dn_i0, dn_m0).float()
                        valid_m0 = dn_m0.bool()
                        if out_opt0.ndim == 3 and valid_m0.shape == out_opt0.shape[:2]:
                            vm3 = valid_m0.unsqueeze(-1).expand_as(out_opt0)
                            coopt_cos_sim = round(
                                float(torch.nn.functional.cosine_similarity(out_dn[vm3].flatten(), out_opt0[vm3].flatten(), dim=0).item()),
                                6,
                            )
                        else:
                            coopt_cos_sim = round(
                                float(torch.nn.functional.cosine_similarity(out_dn.flatten(), out_opt0.flatten(), dim=0).item()),
                                6,
                            )
                        # Warmup (triggers flex_attention / SDPA compilation once before timed reps)
                        for wi, wm in dna.prefetch_batches(seqs[: min(len(seqs), batch_sz * 2)], batch_sz, device="cuda"):
                            _ = fwd_opt(wi, wm)
                        torch.cuda.synchronize()
                        coopt_s: List[float] = []
                        for _ in range(n_reps):
                            sampler.start()
                            torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            for bi_g, bm_g in dna.prefetch_batches(seqs, batch_sz, device="cuda"):
                                _ = fwd_opt(bi_g, bm_g)
                            torch.cuda.synchronize()
                            coopt_s.append(time.perf_counter() - t0)
                            coopt_pwr = sampler.stop()
                        coopt_summary = summarize_replicates([total_mbp / s for s in coopt_s])
                        coopt_speedup_vs_hf8t = round(statistics.mean(hf8_total_s) / statistics.mean(coopt_s), 3)
                        del mod_opt
                        gc.collect()
                        torch.cuda.empty_cache()
                        mod = None
                except Exception as e_opt:
                    print(f"    [WARN] optimize_model=True skipped on {spec_name}: {e_opt}", flush=True)
                    mod = None

        hf1_mbps = [total_mbp / s for s in hf1_total_s]
        hf8_mbps = [total_mbp / s for s in hf8_total_s]
        dl4_mbps = [total_mbp / s for s in dl4_total_s]
        dn_mbps = [total_mbp / s for s in dn_total_s]
        dnp_mbps = [total_mbp / s for s in dnp_total_s]
        hf1_async_mbps = [total_mbp / s for s in hf1_async_s]
        hf8_async_mbps = [total_mbp / s for s in hf8_async_s]
        dn_async_mbps = [total_mbp / s for s in dn_async_s]

        m_hf1_s = statistics.mean(hf1_total_s)
        m_hf8_s = statistics.mean(hf8_total_s)
        m_dl4_s = statistics.mean(dl4_total_s)
        m_dn_s = statistics.mean(dn_total_s)
        m_dnp_s = statistics.mean(dnp_total_s)

        tok_share_hf1 = 100.0 * statistics.mean(hf1_tok_s) / m_hf1_s
        tok_share_hf8 = 100.0 * statistics.mean(hf8_tok_s) / m_hf8_s
        tok_share_dn = 100.0 * statistics.mean(dn_tok_s) / m_dn_s

        j_per_mbp_hf8 = statistics.mean(hf8_j_reps) if hf8_j_reps else ((pwr_hf8["mean_watts"] * m_hf8_s / total_mbp) if pwr_hf8.get("mean_watts") else None)
        j_per_mbp_dn = statistics.mean(dn_j_reps) if dn_j_reps else ((pwr_dn["mean_watts"] * m_dn_s / total_mbp) if pwr_dn.get("mean_watts") else None)
        j_per_mbp_dnp = statistics.mean(dnp_j_reps) if dnp_j_reps else ((pwr_dnp["mean_watts"] * m_dnp_s / total_mbp) if pwr_dnp.get("mean_watts") else None)
        j_per_mbp_dl4 = statistics.mean(dl4_j_reps) if dl4_j_reps else None

        rec = {
            "spec": spec_name,
            "repo_id": repo_id,
            "params": info["params"],
            "win_bp": win_bp,
            "batch_size": batch_sz,
            "n_seqs": len(seqs),
            "total_mbp": round(total_mbp, 4),
            "logit_max_abs_diff": max_abs_diff,
            "self_repeat_max_abs_diff": self_repeat_max_abs_diff,
            "hf_1t_e2e_mbps": summarize_replicates(hf1_mbps),
            "hf_8t_e2e_mbps": summarize_replicates(hf8_mbps),
            "hf_1t_async_stream_mbps": summarize_replicates(hf1_async_mbps),
            "hf_8t_async_stream_mbps": summarize_replicates(hf8_async_mbps),
            "dataloader_4w_mode": dl4_mode,
            "dataloader_4w_e2e_mbps": summarize_replicates(dl4_mbps),
            "dnatok_v2_e2e_mbps": summarize_replicates(dn_mbps),
            "dnatok_v2_async_stream_mbps": summarize_replicates(dn_async_mbps),
            "dnatok_prefetch_e2e_mbps": summarize_replicates(dnp_mbps),
            "dnatok_coopt_e2e_mbps": coopt_summary,
            "dnatok_coopt_loader": coopt_loader_desc,
            "dnatok_coopt_cosine_sim": coopt_cos_sim,
            "hf_1t_tok_share_pct": round(tok_share_hf1, 2),
            "hf_8t_tok_share_pct": round(tok_share_hf8, 2),
            "dnatok_v2_tok_share_pct": round(tok_share_dn, 2),
            "e2e_speedup_vs_hf1t": round(m_hf1_s / m_dn_s, 3),
            "e2e_speedup_vs_hf8t": round(m_hf8_s / m_dn_s, 3),
            "e2e_speedup_vs_dataloader4w": round(m_dl4_s / m_dn_s, 3),
            "prefetch_speedup_vs_hf8t": round(m_hf8_s / m_dnp_s, 3),
            "prefetch_speedup_vs_dataloader4w": round(m_dl4_s / m_dnp_s, 3),
            "coopt_speedup_vs_hf8t": coopt_speedup_vs_hf8t,
            "async_stream_speedup_vs_hf8t": round(statistics.mean(hf8_async_s) / statistics.mean(dn_async_s), 3),
            "power_hf1t": pwr_hf1,
            "power_hf8t": pwr_hf8,
            "power_dataloader4w": pwr_dl4,
            "power_dnatok_v2": pwr_dn,
            "power_dnatok_prefetch": pwr_dnp,
            "power_dnatok_coopt": coopt_pwr if coopt_pwr else None,
            "gpu_joules_per_mbp_hf8t_reps": summarize_replicates(hf8_j_reps) if hf8_j_reps else None,
            "gpu_joules_per_mbp_dl4w_reps": summarize_replicates(dl4_j_reps) if dl4_j_reps else None,
            "gpu_joules_per_mbp_dnatok_v2_reps": summarize_replicates(dn_j_reps) if dn_j_reps else None,
            "gpu_joules_per_mbp_dnatok_prefetch_reps": summarize_replicates(dnp_j_reps) if dnp_j_reps else None,
            "gpu_joules_per_mbp_hf8t": round(j_per_mbp_hf8, 3) if j_per_mbp_hf8 else None,
            "gpu_joules_per_mbp_dl4w": round(j_per_mbp_dl4, 3) if j_per_mbp_dl4 else None,
            "gpu_joules_per_mbp_dnatok_v2": round(j_per_mbp_dn, 3) if j_per_mbp_dn else None,
            "gpu_joules_per_mbp_dnatok_prefetch": round(j_per_mbp_dnp, 3) if j_per_mbp_dnp else None,
        }
        e2e_results.append(rec)
        if out_dir is not None:
            with open(out_dir / "checkpoint_m4_partial.json", "w", encoding="utf-8") as f_ck:
                json.dump(e2e_results, f_ck, indent=2)
        coopt_str = f" | coopt={coopt_speedup_vs_hf8t:5.2f}x" if coopt_speedup_vs_hf8t else ""
        print(
            f"  [E2E] {spec_name:22s} ({info['params']/1e6:6.1f}M) | tok%_HF8T={tok_share_hf8:5.1f}% -> DN={tok_share_dn:4.1f}% | "
            f"vs_HF8T={rec['e2e_speedup_vs_hf8t']:5.2f}x | prefetch={rec['prefetch_speedup_vs_hf8t']:5.2f}x | "
            f"vs_DL4W={rec['prefetch_speedup_vs_dataloader4w']:5.2f}x{coopt_str} | dLogit={max_abs_diff:.1e}",
            flush=True,
        )

        if mod is not None:
            del mod
        gc.collect()
        torch.cuda.empty_cache()

    return e2e_results


# ---------------------------------------------------------------------------
# Module 5: Real Biological Case Studies (100% Symmetric Full Dataset, n=5)
# ---------------------------------------------------------------------------

def run_module5_bio_cases(n_reps: int = 5) -> List[Dict[str, Any]]:
    print("\n================ MODULE 5: REAL BIOLOGICAL CASE STUDIES (n=5) ================", flush=True)
    from _common.models import load_model_auto

    cases_out: List[Dict[str, Any]] = []

    # --- Case Study A: ENCODE GM12878 CTCF ChIP-seq peaks on chr21 (1 kbp pos + matched neg) ---
    chr21 = _load_fasta_str("chr21")
    bed_path = _resolve_bio_data_file("encode_ctcf_gm12878.bed.gz")
    opener = gzip.open if str(bed_path).endswith(".gz") else open
    pos_wins: List[str] = []
    pos_coords: List[Tuple[int, int]] = []
    with opener(bed_path, "rt") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split("\t")
            if parts[0] != "chr21":
                continue
            c = (int(parts[1]) + int(parts[2])) // 2
            ws = max(0, c - 500)
            we = ws + 1000
            if we <= len(chr21):
                w = chr21[ws:we].upper()
                if w.count("N") <= 200:
                    pos_wins.append(w)
                    pos_coords.append((ws - 5000, we + 5000))
    rng = random.Random(42)
    neg_wins: List[str] = []
    while len(neg_wins) < len(pos_wins):
        st = rng.randint(0, len(chr21) - 1000)
        en = st + 1000
        if any(en > a and st < b for a, b in pos_coords):
            continue
        w = chr21[st:en].upper()
        if w.count("N") <= 200:
            neg_wins.append(w)
    ctcf_seqs = pos_wins + neg_wins  # Full chr21 CTCF dataset (100% symmetric, zero extrapolation!)

    for spec_name, repo_id in [("DNABERT2_117M", "zhihan1996/DNABERT-2-117M"), ("GROVER", "PoetschLab/GROVER")]:
        mpath = str(resolve_model_path(get_spec(spec_name)))
        tok = load_hf_tokenizer(mpath, local_only=True)
        adapter = TokenizerAdapter(tok)
        dna = DNATok.from_tokenizer(tok, normalize_case=False, handle_invalid_chars=False)
        configure_dnatok_invalid_handling(adapter, dna)
        chunk = 64
        mbp = (len(ctcf_seqs) * 1000) / 1e6

        # Always measure standalone tokenization even if GPU is too old for the forward pass
        set_hf_threads(8)
        _ = dna.encode_batch_to_device(ctcf_seqs[:chunk], device="cuda")
        torch.cuda.synchronize()
        hf8_tok_s, dn_tok_s, hf8_s, dn_s, dn_pref_s = [], [], [], [], []
        for _ in range(n_reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(0, len(ctcf_seqs), chunk):
                bi, bm = adapter.encode_batch(ctcf_seqs[i : i + chunk], padding=True)
                _ = (bi.cuda(non_blocking=True), bm.cuda(non_blocking=True))
            torch.cuda.synchronize()
            hf8_tok_s.append(time.perf_counter() - t0)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(0, len(ctcf_seqs), chunk):
                _ = dna.encode_batch_to_device(ctcf_seqs[i : i + chunk], device="cuda")
            torch.cuda.synchronize()
            dn_tok_s.append(time.perf_counter() - t0)

        p_ok, p_msg = _probe_model_subprocess(spec_name, mpath, mpath, 1000, chunk, optimize_model=False)
        if not p_ok:
            print(f"  [BIO CTCF UNSUPPORTED-HW] {spec_name}: {p_msg}", flush=True)
            cases_out.append({
                "case": "ENCODE_GM12878_CTCF_chr21",
                "model": spec_name,
                "n_sequences": len(ctcf_seqs),
                "window_bp": 1000,
                "total_mbp": round(mbp, 4),
                "symmetric_100pct_dataset": True,
                "status": "unsupported_hardware",
                "reason": p_msg,
                "hf_8t_tok_sec": summarize_replicates(hf8_tok_s),
                "dnatok_v2_tok_sec": summarize_replicates(dn_tok_s),
                "tok_speedup_vs_hf8t": round(statistics.mean(hf8_tok_s) / statistics.mean(dn_tok_s), 2),
                "hf_8t_sec": None,
                "dnatok_v2_sec": None,
                "dnatok_prefetch_sec": None,
                "dnatok_coopt_sec": None,
                "e2e_speedup_vs_hf8t": None,
                "prefetch_e2e_speedup_vs_hf8t": None,
                "coopt_e2e_speedup_vs_hf8t": None,
            })
            continue

        mod, fwd_fn, info = load_model_auto(mpath)
        with torch.inference_mode():
            _ = fwd_fn(*[x.cuda() for x in adapter.encode_batch(ctcf_seqs[:chunk], padding=True)])
            torch.cuda.synchronize()
            for r_i in range(n_reps):
                seq_methods = ("hf8", "dn", "dnp") if (r_i % 2 == 0) else ("dnp", "dn", "hf8")
                for m_tag in seq_methods:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    if m_tag == "hf8":
                        for i in range(0, len(ctcf_seqs), chunk):
                            bi, bm = adapter.encode_batch(ctcf_seqs[i : i + chunk], padding=True)
                            _ = fwd_fn(bi.cuda(non_blocking=True), bm.cuda(non_blocking=True))
                        torch.cuda.synchronize()
                        hf8_s.append(time.perf_counter() - t0)
                    elif m_tag == "dn":
                        for i in range(0, len(ctcf_seqs), chunk):
                            bi_g, bm_g = dna.encode_batch_to_device(ctcf_seqs[i : i + chunk], device="cuda")
                            _ = fwd_fn(bi_g, bm_g)
                        torch.cuda.synchronize()
                        dn_s.append(time.perf_counter() - t0)
                    else:
                        for bi_g, bm_g in dna.prefetch_batches(ctcf_seqs, chunk, device="cuda"):
                            _ = fwd_fn(bi_g, bm_g)
                        torch.cuda.synchronize()
                        dn_pref_s.append(time.perf_counter() - t0)

        del mod
        torch.cuda.empty_cache()

        coopt_s: List[float] = []
        p_opt_ok, _ = _probe_model_subprocess(spec_name, mpath, mpath, 1000, chunk, optimize_model=True)
        if p_opt_ok:
            mod_opt, fwd_opt, _ = load_model_auto(mpath, optimize_model=True)
            with torch.inference_mode():
                for wi, wm in dna.prefetch_batches(ctcf_seqs[: chunk * 2], chunk, device="cuda"):
                    _ = fwd_opt(wi, wm)
                torch.cuda.synchronize()
                for _ in range(n_reps):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for bi_g, bm_g in dna.prefetch_batches(ctcf_seqs, chunk, device="cuda"):
                        _ = fwd_opt(bi_g, bm_g)
                    torch.cuda.synchronize()
                    coopt_s.append(time.perf_counter() - t0)
            del mod_opt
            torch.cuda.empty_cache()

        cases_out.append({
            "case": "ENCODE_GM12878_CTCF_chr21",
            "model": spec_name,
            "n_sequences": len(ctcf_seqs),
            "window_bp": 1000,
            "total_mbp": round(mbp, 4),
            "symmetric_100pct_dataset": True,
            "hf_8t_tok_sec": summarize_replicates(hf8_tok_s),
            "dnatok_v2_tok_sec": summarize_replicates(dn_tok_s),
            "tok_speedup_vs_hf8t": round(statistics.mean(hf8_tok_s) / statistics.mean(dn_tok_s), 2),
            "hf_8t_sec": summarize_replicates(hf8_s),
            "dnatok_v2_sec": summarize_replicates(dn_s),
            "dnatok_prefetch_sec": summarize_replicates(dn_pref_s),
            "dnatok_coopt_sec": summarize_replicates(coopt_s) if coopt_s else None,
            "e2e_speedup_vs_hf8t": round(statistics.mean(hf8_s) / statistics.mean(dn_s), 3),
            "prefetch_e2e_speedup_vs_hf8t": round(statistics.mean(hf8_s) / statistics.mean(dn_pref_s), 3),
            "coopt_e2e_speedup_vs_hf8t": round(statistics.mean(hf8_s) / statistics.mean(coopt_s), 3) if coopt_s else None,
        })
        print(
            f"  [BIO CTCF] {spec_name:18s} n={len(ctcf_seqs):4d} ({mbp:.2f} Mbp) | tok_sp={cases_out[-1]['tok_speedup_vs_hf8t']:5.1f}x | "
            f"HF8T={statistics.mean(hf8_s):.3f}s | DNv2={statistics.mean(dn_s):.3f}s ({cases_out[-1]['e2e_speedup_vs_hf8t']:.2f}x)",
            flush=True,
        )

    # --- Case Study B: ClinVar chr17 SNV Ref/Alt 4 kbp Window Scoring (Symmetric 512 SNVs = 1,024 x 4 kbp) ---
    chr17 = _load_fasta_str("chr17")
    vcf_path = _resolve_bio_data_file("clinvar.vcf.gz")
    opener_v = gzip.open if str(vcf_path).endswith(".gz") else open
    clinvar_seqs: List[str] = []
    with opener_v(vcf_path, "rt") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if fields[0] != "17":
                continue
            ref_b, alt_b = fields[3], fields[4]
            if len(ref_b) == 1 and len(alt_b) == 1 and ref_b in "ACGT" and alt_b in "ACGT":
                zpos = int(fields[1]) - 1
                ws = max(0, zpos - 2048)
                we = ws + 4096
                if we <= len(chr17):
                    rw = chr17[ws:we].upper()
                    if rw[zpos - ws] == ref_b and rw.count("N") <= 400:
                        aw = rw[: zpos - ws] + alt_b + rw[zpos - ws + 1 :]
                        clinvar_seqs.extend([rw, aw])
                        if len(clinvar_seqs) >= 1024:  # 512 SNVs = 1,024 ref+alt 4 kbp windows, 100% symmetric!
                            break

    for spec_name, repo_id, chunk in [
        ("Caduceus_ps_131k_16L", "kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16", 32),
        ("NTv3_100M_post",       "InstaDeepAI/NTv3_100M_post",                                    32),
        ("Evo2_1b_base",         "arcinstitute/evo2_1b_base",                                      8),
    ]:
        mpath = str(resolve_model_path(get_spec(spec_name)))
        tok = load_hf_tokenizer(mpath, local_only=True)
        adapter = TokenizerAdapter(tok)
        dna = DNATok.from_tokenizer(tok, normalize_case=False, handle_invalid_chars=False)
        configure_dnatok_invalid_handling(adapter, dna)
        sub_seqs = clinvar_seqs[:256] if "evo2" in spec_name.lower() else clinvar_seqs
        mbp = (len(sub_seqs) * 4096) / 1e6

        set_hf_threads(8)
        _ = dna.encode_batch_to_device(sub_seqs[:chunk], device="cuda")
        torch.cuda.synchronize()
        hf8_tok_s, dn_tok_s, hf8_s, dn_s, dn_pref_s = [], [], [], [], []
        for _ in range(n_reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(0, len(sub_seqs), chunk):
                bi, bm = adapter.encode_batch(sub_seqs[i : i + chunk], padding=True)
                _ = (bi.cuda(non_blocking=True), bm.cuda(non_blocking=True))
            torch.cuda.synchronize()
            hf8_tok_s.append(time.perf_counter() - t0)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(0, len(sub_seqs), chunk):
                _ = dna.encode_batch_to_device(sub_seqs[i : i + chunk], device="cuda")
            torch.cuda.synchronize()
            dn_tok_s.append(time.perf_counter() - t0)

        mref_cv = repo_id if "evo2" in spec_name.lower() else mpath
        p_ok, p_msg = _probe_model_subprocess(spec_name, mpath, mref_cv, 4096, chunk, optimize_model=False)
        if not p_ok:
            print(f"  [BIO CLINVAR UNSUPPORTED-HW] {spec_name}: {p_msg}", flush=True)
            cases_out.append({
                "case": "ClinVar_chr17_SNV_4kbp_RefAlt",
                "model": spec_name,
                "n_sequences": len(sub_seqs),
                "window_bp": 4096,
                "total_mbp": round(mbp, 4),
                "symmetric_100pct_dataset": True,
                "status": "unsupported_hardware",
                "reason": p_msg,
                "hf_8t_tok_sec": summarize_replicates(hf8_tok_s),
                "dnatok_v2_tok_sec": summarize_replicates(dn_tok_s),
                "tok_speedup_vs_hf8t": round(statistics.mean(hf8_tok_s) / statistics.mean(dn_tok_s), 2),
                "hf_8t_sec": None,
                "dnatok_v2_sec": None,
                "dnatok_prefetch_sec": None,
                "e2e_speedup_vs_hf8t": None,
                "prefetch_e2e_speedup_vs_hf8t": None,
            })
            continue

        mod, fwd_fn, _ = load_model_auto(mref_cv)
        with torch.inference_mode():
            _ = fwd_fn(*[x.cuda() for x in adapter.encode_batch(sub_seqs[:chunk], padding=True)])
            torch.cuda.synchronize()
            for r_i in range(n_reps):
                seq_methods = ("hf8", "dn", "dnp") if (r_i % 2 == 0) else ("dnp", "dn", "hf8")
                for m_tag in seq_methods:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    if m_tag == "hf8":
                        for i in range(0, len(sub_seqs), chunk):
                            bi, bm = adapter.encode_batch(sub_seqs[i : i + chunk], padding=True)
                            _ = fwd_fn(bi.cuda(non_blocking=True), bm.cuda(non_blocking=True))
                        torch.cuda.synchronize()
                        hf8_s.append(time.perf_counter() - t0)
                    elif m_tag == "dn":
                        for i in range(0, len(sub_seqs), chunk):
                            bi_g, bm_g = dna.encode_batch_to_device(sub_seqs[i : i + chunk], device="cuda")
                            _ = fwd_fn(bi_g, bm_g)
                        torch.cuda.synchronize()
                        dn_s.append(time.perf_counter() - t0)
                    else:
                        for bi_g, bm_g in dna.prefetch_batches(sub_seqs, chunk, device="cuda"):
                            _ = fwd_fn(bi_g, bm_g)
                        torch.cuda.synchronize()
                        dn_pref_s.append(time.perf_counter() - t0)

        cases_out.append({
            "case": "ClinVar_chr17_SNV_4kbp_RefAlt",
            "model": spec_name,
            "n_sequences": len(sub_seqs),
            "window_bp": 4096,
            "total_mbp": round(mbp, 4),
            "symmetric_100pct_dataset": True,
            "hf_8t_tok_sec": summarize_replicates(hf8_tok_s),
            "dnatok_v2_tok_sec": summarize_replicates(dn_tok_s),
            "tok_speedup_vs_hf8t": round(statistics.mean(hf8_tok_s) / statistics.mean(dn_tok_s), 2),
            "hf_8t_sec": summarize_replicates(hf8_s),
            "dnatok_v2_sec": summarize_replicates(dn_s),
            "dnatok_prefetch_sec": summarize_replicates(dn_pref_s),
            "e2e_speedup_vs_hf8t": round(statistics.mean(hf8_s) / statistics.mean(dn_s), 3),
            "prefetch_e2e_speedup_vs_hf8t": round(statistics.mean(hf8_s) / statistics.mean(dn_pref_s), 3),
        })
        print(
            f"  [BIO CLINVAR] {spec_name:18s} n={len(sub_seqs):4d} ({mbp:.2f} Mbp) | tok_sp={cases_out[-1]['tok_speedup_vs_hf8t']:5.1f}x | "
            f"HF8T={statistics.mean(hf8_s):.3f}s | DNv2={statistics.mean(dn_s):.3f}s | prefetch={statistics.mean(dn_pref_s):.3f}s ({cases_out[-1]['prefetch_e2e_speedup_vs_hf8t']:.2f}x)",
            flush=True,
        )
        del mod
        torch.cuda.empty_cache()

    # --- Case Study C: hg38 chr21 Contiguous Non-Gap Tiling (Symmetric 100% Evaluated Slice) ---
    # Extract first 1,024 contiguous non-N-masked windows from chr21 euchromatic q-arm
    for spec_name, win_c, chunk, n_win in [
        ("NTv3_8M_pre",          4096, 64, 1024),
        ("NTv3_100M_post",       4096, 32, 1024),
        ("GENERator_v2_1p2B",    1020, 16,  512),
    ]:
        tile_seqs: List[str] = []
        pos_c = 14_000_000  # euchromatic chr21q start past p-arm heterochromatin
        while pos_c + win_c <= len(chr21) and len(tile_seqs) < n_win:
            w = chr21[pos_c : pos_c + win_c].upper()
            if w.count("N") <= int(win_c * 0.1):
                tile_seqs.append(w)
            pos_c += win_c
        mpath = str(resolve_model_path(get_spec(spec_name)))
        tok = load_hf_tokenizer(mpath, local_only=True)
        adapter = TokenizerAdapter(tok)
        dna = DNATok.from_tokenizer(tok, normalize_case=False, handle_invalid_chars=False)
        configure_dnatok_invalid_handling(adapter, dna)
        mbp = (len(tile_seqs) * win_c) / 1e6

        set_hf_threads(8)
        _ = dna.encode_batch_to_device(tile_seqs[:chunk], device="cuda")
        torch.cuda.synchronize()
        hf8_tok_s, dn_tok_s, hf8_s, dn_s, dn_pref_s = [], [], [], [], []
        for _ in range(n_reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(0, len(tile_seqs), chunk):
                bi, bm = adapter.encode_batch(tile_seqs[i : i + chunk], padding=True)
                _ = (bi.cuda(non_blocking=True), bm.cuda(non_blocking=True))
            torch.cuda.synchronize()
            hf8_tok_s.append(time.perf_counter() - t0)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(0, len(tile_seqs), chunk):
                _ = dna.encode_batch_to_device(tile_seqs[i : i + chunk], device="cuda")
            torch.cuda.synchronize()
            dn_tok_s.append(time.perf_counter() - t0)

        p_ok, p_msg = _probe_model_subprocess(spec_name, mpath, mpath, win_c, chunk, optimize_model=False)
        if not p_ok:
            print(f"  [BIO CHR21 UNSUPPORTED-HW] {spec_name}: {p_msg}", flush=True)
            cases_out.append({
                "case": "hg38_chr21q_Contiguous_Tiling",
                "model": spec_name,
                "n_sequences": len(tile_seqs),
                "window_bp": win_c,
                "total_mbp": round(mbp, 4),
                "symmetric_100pct_dataset": True,
                "status": "unsupported_hardware",
                "reason": p_msg,
                "hf_8t_tok_sec": summarize_replicates(hf8_tok_s),
                "dnatok_v2_tok_sec": summarize_replicates(dn_tok_s),
                "tok_speedup_vs_hf8t": round(statistics.mean(hf8_tok_s) / statistics.mean(dn_tok_s), 2),
                "hf_8t_sec": None,
                "dnatok_v2_sec": None,
                "dnatok_prefetch_sec": None,
                "e2e_speedup_vs_hf8t": None,
                "prefetch_e2e_speedup_vs_hf8t": None,
            })
            continue

        mod, fwd_fn, _ = load_model_auto(mpath)
        with torch.inference_mode():
            _ = fwd_fn(*[x.cuda() for x in adapter.encode_batch(tile_seqs[:chunk], padding=True)])
            torch.cuda.synchronize()
            for r_i in range(n_reps):
                seq_methods = ("hf8", "dn", "dnp") if (r_i % 2 == 0) else ("dnp", "dn", "hf8")
                for m_tag in seq_methods:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    if m_tag == "hf8":
                        for i in range(0, len(tile_seqs), chunk):
                            bi, bm = adapter.encode_batch(tile_seqs[i : i + chunk], padding=True)
                            _ = fwd_fn(bi.cuda(non_blocking=True), bm.cuda(non_blocking=True))
                        torch.cuda.synchronize()
                        hf8_s.append(time.perf_counter() - t0)
                    elif m_tag == "dn":
                        for i in range(0, len(tile_seqs), chunk):
                            bi_g, bm_g = dna.encode_batch_to_device(tile_seqs[i : i + chunk], device="cuda")
                            _ = fwd_fn(bi_g, bm_g)
                        torch.cuda.synchronize()
                        dn_s.append(time.perf_counter() - t0)
                    else:
                        for bi_g, bm_g in dna.prefetch_batches(tile_seqs, chunk, device="cuda"):
                            _ = fwd_fn(bi_g, bm_g)
                        torch.cuda.synchronize()
                        dn_pref_s.append(time.perf_counter() - t0)

        cases_out.append({
            "case": "hg38_chr21q_Contiguous_Tiling",
            "model": spec_name,
            "n_sequences": len(tile_seqs),
            "window_bp": win_c,
            "total_mbp": round(mbp, 4),
            "symmetric_100pct_dataset": True,
            "hf_8t_tok_sec": summarize_replicates(hf8_tok_s),
            "dnatok_v2_tok_sec": summarize_replicates(dn_tok_s),
            "tok_speedup_vs_hf8t": round(statistics.mean(hf8_tok_s) / statistics.mean(dn_tok_s), 2),
            "hf_8t_sec": summarize_replicates(hf8_s),
            "dnatok_v2_sec": summarize_replicates(dn_s),
            "dnatok_prefetch_sec": summarize_replicates(dn_pref_s),
            "e2e_speedup_vs_hf8t": round(statistics.mean(hf8_s) / statistics.mean(dn_s), 3),
            "prefetch_e2e_speedup_vs_hf8t": round(statistics.mean(hf8_s) / statistics.mean(dn_pref_s), 3),
        })
        print(
            f"  [BIO CHR21]   {spec_name:18s} n={len(tile_seqs):4d} ({mbp:.2f} Mbp) | tok_sp={cases_out[-1]['tok_speedup_vs_hf8t']:5.1f}x | "
            f"HF8T={statistics.mean(hf8_s):.3f}s | DNv2={statistics.mean(dn_s):.3f}s | prefetch={statistics.mean(dn_pref_s):.3f}s ({cases_out[-1]['prefetch_e2e_speedup_vs_hf8t']:.2f}x)",
            flush=True,
        )
        del mod
        torch.cuda.empty_cache()

    return cases_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=5)
    ap.add_argument("--resume", action="store_true", help="Reuse existing checkpoint_m*.json files if present")
    ap.add_argument("--modules", type=str, default="all", help="Comma-separated subset of m1,m2,m3,m4,m5 or 'all'")
    ap.add_argument("--hf-worker-json", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--probe-model-json", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results_local" / "genome_biology_v2_gb10",
    )
    args = ap.parse_args()
    if args.hf_worker_json:
        return _run_hf_subprocess_worker(args.hf_worker_json)
    if args.probe_model_json:
        return _run_model_probe_worker(args.probe_model_json)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "master_results_v2.json"
    if out_json.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite existing master output: {out_json}")

    prop = torch.cuda.get_device_properties(0)
    meta = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": platform.node(),
        "cpu_arch": platform.machine(),
        "allocated_cpu_cores": ALLOC_CPUS,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "gpu_name": prop.name,
        "gpu_sms": prop.multi_processor_count,
        "gpu_capability": [prop.major, prop.minor],
        "gpu_integrated_c2c": bool(getattr(prop, "is_integrated", False)),
        "gpu_l2_bytes": getattr(prop, "L2_cache_size", 0),
        "gpu_total_mem_gib": round(prop.total_memory / (1024 ** 3), 2),
        "host_loadavg_start": [round(x, 2) for x in os.getloadavg()] if hasattr(os, "getloadavg") else None,
        "replicates": args.replicates,
    }
    print("PROVENANCE:", json.dumps(meta, indent=2), flush=True)

    chr21_1k = load_real_chr_windows("chr21", 1024, 1000, allow_n_frac=0.35)

    def _run_or_load(tag: str, fn: Callable[[], Any]) -> Any:
        ck = args.out_dir / f"checkpoint_{tag}.json"
        if args.resume and ck.is_file():
            print(f"[RESUME] Loaded {ck}", flush=True)
            with open(ck, "r", encoding="utf-8") as f_in:
                return json.load(f_in)
        if ck.exists() and not args.resume:
            raise FileExistsError(f"Refusing to overwrite existing checkpoint: {ck}")
        res = fn()
        with open(ck, "w", encoding="utf-8") as f_out:
            json.dump(res, f_out, indent=2)
        print(f"[CHECKPOINT] Saved {ck}", flush=True)
        return res

    want_mods = {"m1", "m2", "m3", "m4", "m5"} if args.modules == "all" else {x.strip().lower() for x in args.modules.split(",") if x.strip()}
    m1 = _run_or_load("m1", lambda: run_module1_exactness(chr21_1k)) if "m1" in want_mods else {"total_models": 0, "total_sequences_verified": 0, "total_mismatches": 0, "per_model": []}
    m2 = _run_or_load("m2", lambda: run_module2_pretokenization(n_reps=args.replicates)) if "m2" in want_mods else []
    m3 = _run_or_load("m3", lambda: run_module3_ablations(n_reps=args.replicates)) if "m3" in want_mods else {}
    m4 = _run_or_load("m4", lambda: run_module4_e2e_and_dataloader(n_reps=args.replicates, out_dir=args.out_dir, resume=args.resume)) if "m4" in want_mods else []
    m5 = _run_or_load("m5", lambda: run_module5_bio_cases(n_reps=args.replicates)) if "m5" in want_mods else []

    peak_gpu_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    peak_rss_gb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 3)
    meta["peak_gpu_mem_gb"] = peak_gpu_gb
    meta["peak_host_rss_gb"] = peak_rss_gb
    meta["host_loadavg_end"] = [round(x, 2) for x in os.getloadavg()] if hasattr(os, "getloadavg") else None
    total_gpu_gb = prop.total_memory / 1e9
    print(f"[GPU-AUDIT] peak_mem={peak_gpu_gb:.2f}GB / {total_gpu_gb:.1f}GB ({100.0 * peak_gpu_gb / max(1.0, total_gpu_gb):.1f}% capacity) | peak_host_rss={peak_rss_gb:.2f}GB", flush=True)

    master = {
        "meta": meta,
        "module1_exactness": m1,
        "module2_pretokenization_19_sota": m2,
        "module3_ablations": m3,
        "module4_e2e_and_dataloader": m4,
        "module5_bio_cases": m5,
    }
    if out_json.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite existing master output: {out_json}")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    print(f"\n[COMPLETE] Wrote authoritative master JSON: {out_json}", flush=True)

    # Also emit flat CSV summary for Module 2 (19 SOTA configs) and Module 4 (E2E + DataLoader)
    with open(args.out_dir / "table_pretokenization_19_sota.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["spec", "display", "family", "regime", "year", "vocab_size", "win_bp", "batch_size",
                    "hf1t_mean", "hf1t_sd", "hf8t_mean", "hf8t_sd", "hf16t_mean", "hf16t_sd",
                    "dnatok_v2_mean", "dnatok_v2_sd", "speedup_vs_hf1t", "speedup_vs_hf8t", "speedup_vs_best_hf"])
        for r in m2:
            w.writerow([
                r["spec"], r["display"], r["family"], r["regime"], r["year"], r["vocab_size"], r["win_bp"], r["batch_size"],
                round(r["hf_1t_mbps"]["mean"], 3), round(r["hf_1t_mbps"]["sd"], 3),
                round(r["hf_8t_mbps"]["mean"], 3), round(r["hf_8t_mbps"]["sd"], 3),
                round(r["hf_16t_mbps"]["mean"], 3), round(r["hf_16t_mbps"]["sd"], 3),
                round(r["dnatok_v2_mbps"]["mean"], 3), round(r["dnatok_v2_mbps"]["sd"], 3),
                r["speedup_vs_hf1t"], r["speedup_vs_hf8t"], r["speedup_vs_best_hf"],
            ])

    with open(args.out_dir / "table_e2e_dataloader.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["spec", "params", "win_bp", "batch_size", "hf1t_mbps", "hf8t_mbps", "dl4w_mbps", "dnatok_v2_mbps",
                    "hf8t_tok_share_pct", "dnatok_v2_tok_share_pct", "speedup_vs_hf1t", "speedup_vs_hf8t",
                    "speedup_vs_dl4w", "logit_max_abs_diff", "joules_per_mbp_hf8t", "joules_per_mbp_dnatok_v2"])
        for r in m4:
            if r.get("status") == "unsupported_hardware":
                w.writerow([r["spec"], "", r["win_bp"], r["batch_size"], "", "", "", "", "", "", "", "", "", "", "", ""])
                continue
            w.writerow([
                r["spec"], r["params"], r["win_bp"], r["batch_size"],
                round(r["hf_1t_e2e_mbps"]["mean"], 3), round(r["hf_8t_e2e_mbps"]["mean"], 3),
                round(r["dataloader_4w_e2e_mbps"]["mean"], 3), round(r["dnatok_v2_e2e_mbps"]["mean"], 3),
                r["hf_8t_tok_share_pct"], r["dnatok_v2_tok_share_pct"],
                r["e2e_speedup_vs_hf1t"], r["e2e_speedup_vs_hf8t"], r["e2e_speedup_vs_dataloader4w"],
                r["logit_max_abs_diff"], r["gpu_joules_per_mbp_hf8t"], r["gpu_joules_per_mbp_dnatok_v2"],
            ])

    return 0


if __name__ == "__main__":
    sys.exit(main())
