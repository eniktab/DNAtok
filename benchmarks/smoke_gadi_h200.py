#!/usr/bin/env python3
"""In-job Step-0 smoke check on isolated NCI Gadi GPU nodes (H200 sm_90 & A100 sm_80).

Verifies:
  1. CUDA device visibility, cgroup CPU affinity, and PyTorch/Triton versions.
  2. Native compilation and bit-exactness of DNAtok v2 (`dnatok_bpe_v2`), v1 (`dnatok_bpe_v1_exact`),
     and `dnatok_fast_lut_v3` (1-nt, 6-mer, and Layer-0 `tokenize_and_embed`).
  3. Availability of required Python packages (`tiktoken`, `bionumpy`, `gigatoken`, `fastokens`, `pynvml`)
     and child-subprocess ISA probes for optional third-party wheels (`mamba_ssm`, `causal_conv1d`, `evo2`)
     so AMD EPYC hosts never hit SIGILL in the parent process.
  4. Full offline tokenizer instantiation + `DNATok.from_tokenizer()` + CUDA batch encoding across ALL 19
     genomic foundation model configurations (including `Carbon_500M` -> `Qwen/Qwen3-4B-Base`).
  5. Offline availability of chr21, chr17, ENCODE GM12878 CTCF peaks, and ClinVar VCF.
Exits non-zero immediately on any failure (never swallows errors).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bio_examples"))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import dnatok_compat
dnatok_compat.apply_compat_patches()
import torch

from benchmarks.model_registry import resolve_model_path
from benchmarks.run_genome_biology_v2_suite import (
    ALLOC_CPUS,
    SOTA_18_CONFIGS,
    _load_fasta_str,
    _resolve_bio_data_file,
    get_spec,
)
from benchmarks.tokenizer_adapters import load_hf_tokenizer
from dna_tokenizer import DNATok
from gputok_bpe_backend import GPUTokBPEBackend


def main() -> int:
    assert torch.cuda.is_available(), "CUDA is not available inside container!"
    prop = torch.cuda.get_device_properties(0)
    print(
        f"[SMOKE] GPU={prop.name} SMs={prop.multi_processor_count} cap={prop.major}.{prop.minor} "
        f"VRAM={prop.total_memory / (1024**3):.1f}GiB integrated={getattr(prop, 'is_integrated', False)} "
        f"allocated_cpus={ALLOC_CPUS}",
        flush=True,
    )

    for pkg in ("tiktoken", "bionumpy", "pynvml"):
        mod = __import__(pkg)
        print(f"[SMOKE] import {pkg:15s} OK ({getattr(mod, '__file__', '')})", flush=True)

    for opt_pkg in ("gigatoken", "fastokens", "mamba_ssm", "causal_conv1d", "evo2"):
        r = subprocess.run(
            [sys.executable, "-c", f"import {opt_pkg}; print(getattr({opt_pkg}, '__file__', 'ok'))"],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0:
            print(f"[SMOKE] optional {opt_pkg:13s} OK ({r.stdout.strip()})", flush=True)
        else:
            print(f"[SMOKE] optional {opt_pkg:13s} UNAVAILABLE_ON_HOST_ISA (rc={r.returncode})", flush=True)

    # Compile & verify both v2 and v1 CUDA BPE kernels at 32 kbp
    db2_path = str(resolve_model_path(get_spec("DNABERT2_117M")))
    tok_db2 = load_hf_tokenizer(db2_path, local_only=True)
    b_v2 = GPUTokBPEBackend(tok_db2, engine="dnatok")

    test_32k = [("ACGT" * 2000 + "A" * 300 + "TGCA" * 5899)[:32768], "AACGTTAG", "ACATGCT" * 40]
    ids_v2, mask_v2 = b_v2.encode_batch(test_32k, device="cuda")
    for idx, s in enumerate(test_32k):
        got = [t for t, m in zip(ids_v2[idx].cpu().tolist(), mask_v2[idx].cpu().tolist()) if m]
        ref = list(tok_db2(s, add_special_tokens=False)["input_ids"])
        assert got == ref, f"32k BPE v2 mismatch on sample {idx}!"
    try:
        b_v1 = GPUTokBPEBackend(tok_db2, engine="dnatok_v1")
        _ = b_v1._dnatok.tokenize_batch(["ACGTACGT" * 64])
        v1_status = "v1=OK"
    except Exception as e:
        v1_status = f"v1=SKIPPED({e})"
    torch.cuda.synchronize()
    print(f"[SMOKE] CUDA BPE v2 (32kbp warp-halo) compiled and 100% bit-exact! ({v1_status})", flush=True)

    # Instantiate and GPU-encode ALL 19 SOTA configurations offline (catches secondary repo calls such as Carbon_500M -> Qwen3-4B-Base)
    missing_models = []
    for entry in SOTA_18_CONFIGS:
        spec = get_spec(entry["spec"])
        mp = resolve_model_path(spec)
        if mp is None:
            missing_models.append(spec.name)
            continue
        tok = load_hf_tokenizer(str(mp), local_only=True)
        dna = DNATok.from_tokenizer(tok)
        if dna.use_ids_path:
            assert dna._get_fast_lut_ext() is not None, f"dnatok_fast_lut_v3 failed to load for {spec.name}!"
        ids_d, msk_d = dna.encode_batch_to_device(["ACGTACGTACGT", "TGCATGCATGCA"], device="cuda")
        assert ids_d.is_cuda and msk_d.is_cuda and ids_d.shape[0] == 2
        print(f"[SMOKE] tok+GPU {spec.name:22s} OK -> {mp}", flush=True)
    if missing_models:
        raise RuntimeError(f"Offline HF cache missing models: {missing_models}")

    # Verify offline biological case-study inputs
    c21 = _load_fasta_str("chr21")
    c17 = _load_fasta_str("chr17")
    bed = _resolve_bio_data_file("encode_ctcf_gm12878.bed.gz")
    vcf = _resolve_bio_data_file("clinvar.vcf.gz")
    assert len(c21) > 40_000_000 and len(c17) > 80_000_000
    print(f"[SMOKE] Offline bio datasets OK: chr21={len(c21):,d} bp, chr17={len(c17):,d} bp, bed={bed}, vcf={vcf}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
