"""DNAtok command-line interface.

Single entry-point with sub-commands:
    dnatok --version
    dnatok doctor
    dnatok list-models
    dnatok info        --model zhihan1996/DNABERT-2-117M
    dnatok encode      --model zhihan1996/DNABERT-2-117M --seq ACGTACGT
    dnatok certify     --model zhihan1996/DNABERT-2-117M --out cert.json
    dnatok validate    --model zhihan1996/DNABERT-2-117M --n 1000
    dnatok bench       --model zhihan1996/DNABERT-2-117M --window 1024 --n 1000
    dnatok demo        --model zhihan1996/DNABERT-2-117M
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT, _ROOT / "bio_examples", _ROOT / "benchmarks"):
    sp = str(_p)
    if sp.strip() and os.path.isdir(sp) and sp not in sys.path:
        sys.path.insert(0, sp)

try:
    from importlib.metadata import version as _pkg_version
    __version__ = _pkg_version("dnatok")
except Exception:
    __version__ = "2.2.0"

# All 19 validated open-weight configurations across 16 genomic model families (2023-2026)
MODEL_REGISTRY = {
    "DNABERT-2 (117M)": (
        "zhihan1996/DNABERT-2-117M", "CUDA_BPE", "H200/A100/GB10",
        "BPE (4,096 vocab, 4,087 merges)",
    ),
    "DNABERT-S (117M)": (
        "zhihan1996/DNABERT-S", "CUDA_BPE", "H200/A100/GB10",
        "Species-aware metagenomic BPE (4,096 vocab)",
    ),
    "GROVER (86M)": (
        "PoetschLab/GROVER", "CUDA_BPE", "H200/A100/GB10",
        "Frequency-balanced human DNA BPE (610 vocab, 604 merges)",
    ),
    "GENA-LM-T2T (111M)": (
        "AIRI-Institute/gena-lm-bert-base-t2t", "CUDA_BPE", "H200/A100/GB10",
        "Long-context BPE (32,000 vocab, N{10,}->- normalizer)",
    ),
    "GenomeOcean (100M)": (
        "DOEJGI/GenomeOcean-100M", "CUDA_BPE", "H200/A100/GB10",
        "Metagenomic causal Mistral BPE (4,096 vocab)",
    ),
    "Mistral-DNA (138M)": (
        "RaphaelMourad/Mistral-DNA-v1-138M-hg38", "CUDA_BPE", "H200/A100/GB10",
        "Human GRCh38 causal BPE (4,096 vocab)",
    ),
    "Omni-DNA (116M)": (
        "zehui127/Omni-DNA-116M", "CUDA_BPE", "H200/A100/GB10",
        "Cross-modal multi-task OLMo DNA BPE (4,096 vocab)",
    ),
    "METAGENE-1 (7B)": (
        "metagene-ai/METAGENE-1", "CUDA_BPE", "H200/A100/GB10",
        "SentencePiece Metaspace BPE (1,024 vocab)",
    ),
    "NTv2 (50M)": (
        "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species", "KMER_LUT", "H200/A100/GB10",
        "Frame-shifting non-overlapping 6-mer (4,107 vocab)",
    ),
    "NTv2 (500M)": (
        "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species", "KMER_LUT", "H200/A100/GB10",
        "Frame-shifting non-overlapping 6-mer (4,107 vocab)",
    ),
    "SegmentNT (559M)": (
        "InstaDeepAI/segment_nt", "KMER_LUT", "H200/A100/GB10",
        "Single-nucleotide annotation U-Net with frame-shifting 6-mer tokenizer",
    ),
    "GENERator-v2 (1.2B)": (
        "GenerTeam/GENERator-v2-eukaryote-1.2b-base", "KMER_LUT", "H200/A100/GB10",
        "Fixed-frame codon-aligned 6-mer (4,128 vocab)",
    ),
    "Carbon (500M)": (
        "HuggingFaceBio/Carbon-500M", "KMER_LUT", "H200/A100/GB10",
        "Fixed-frame 6-mer with <dna>...</dna> boundary tokens (155,776 vocab)",
    ),
    "NTv3 (8M/100M/650M)": (
        "InstaDeepAI/NTv3_650M_post_131kb", "ASCII_LUT", "H200/A100/GB10",
        "Single-nucleotide GPU byte LUT (11 vocab, up to 131 kbp)",
    ),
    "HyenaDNA (1k-1M)": (
        "LongSafari/hyenadna-large-1m-seqlen-hf", "ASCII_LUT", "H200/A100/GB10",
        "Single-nucleotide left-padded GPU byte LUT (12 vocab, up to 1 Mbp)",
    ),
    "Caduceus-PS (131k)": (
        "kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16", "ASCII_LUT", "H200/A100/GB10",
        "RC-equivariant bidirectional Mamba single-nucleotide GPU LUT (12 vocab)",
    ),
    "PlantCaduceus (L20)": (
        "kuleshov-group/PlantCaduceus_l20", "ASCII_LUT", "H200/A100/GB10",
        "Cross-species plant single-nucleotide GPU LUT (7 vocab)",
    ),
    "gLM2 (650M)": (
        "tattabio/gLM2_650M", "ASCII_LUT", "H200/A100/GB10",
        "Mixed-modality genomic/proteomic GPU byte LUT (37 vocab)",
    ),
    "Evo 2 (1B/7B)": (
        "arcinstitute/evo2_1b_base", "ASCII_LUT", "H200/A100/GB10",
        "StripedHyena-2 512-symbol byte-level GPU LUT",
    ),
}


def _load_tokenizer(model_id: str):
    import dnatok_compat
    dnatok_compat._ensure_writable_hf_modules_cache()
    dnatok_compat.apply_compat_patches(include_importlib=True)
    local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    resolved_target = model_id
    try:
        from benchmarks.model_registry import MODEL_SPECS, resolve_model_path
        for sp in MODEL_SPECS:
            if getattr(sp, "hf_repo", None) == model_id or sp.name == model_id:
                rp = resolve_model_path(sp)
                if rp is not None:
                    resolved_target = str(rp)
                    local_only = True
                break
    except Exception:
        pass
    try:
        from benchmarks.tokenizer_adapters import load_hf_tokenizer
        return load_hf_tokenizer(resolved_target, local_only=local_only)
    except Exception:
        pass
    if "evo2" in model_id.lower():
        from dnatok_compat import Evo2ByteTokenizer
        return Evo2ByteTokenizer()
    extra_kw = {"auto_dna_tags": True} if "carbon" in model_id.lower() else {}
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(
        resolved_target, trust_remote_code=True, local_files_only=local_only, **extra_kw
    )


def _build_dnatok(model_id: str):
    from dna_tokenizer import DNATok
    hf = _load_tokenizer(model_id)
    dn = DNATok.from_tokenizer(hf, normalize_case=False, handle_invalid_chars=False)
    try:
        p_ids = list(hf("ACGT", add_special_tokens=False)["input_ids"])
        n_ids = list(hf("ACGN", add_special_tokens=False)["input_ids"])
        r_ids = list(hf("ACGR", add_special_tokens=False)["input_ids"])
        if dn.use_ids_path and r_ids == n_ids and r_ids != p_ids:
            dn.handle_invalid_chars = True
            dn.invalid_char_policy = "replace_with_n"
            dn._refresh_effective_ascii_lut()
    except Exception:
        pass
    return hf, dn


def _detect_path(dn) -> str:
    if getattr(dn, "kmer_k", None) is not None:
        return f"KMER_LUT(k={dn.kmer_k})"
    if getattr(dn, "ascii_lut", None) is not None and getattr(dn, "use_ids_path", False):
        return "ASCII_LUT"
    if getattr(dn, "bpe_backend", None) is not None:
        return "CUDA_BPE"
    if getattr(dn, "lmm_bpe", None) is not None:
        return "CachedLMMBPE(opt-in)"
    return "upstream-reference"


def _default_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _emit(payload, as_json: bool) -> None:
    if as_json:
        json.dump(payload, sys.stdout, indent=2)
        print()
    elif isinstance(payload, dict):
        width = max(len(k) for k in payload) if payload else 0
        for k, v in payload.items():
            print(f"  {k:<{width}}  {v}")
    else:
        print(payload)


def cmd_doctor(args) -> int:
    """Zero-network diagnostic checking Python, PyTorch, CUDA kernels, and synthetic parity."""
    import torch

    tf_ver = tok_ver = "not-installed"
    try:
        import transformers
        tf_ver = transformers.__version__
    except Exception:
        pass
    try:
        import tokenizers
        tok_ver = tokenizers.__version__
    except Exception:
        pass

    cuda_avail = bool(torch.cuda.is_available())
    gpu_name = None
    sm_cap = None
    if cuda_avail:
        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        sm_cap = f"sm_{cap[0]}{cap[1]}"

    nvcc_path = shutil.which("nvcc")
    ninja_path = shutil.which("ninja")

    bpe_ext_status = "cpu-only (no CUDA GPU)"
    lut_ext_status = "cpu-only (no CUDA GPU)"
    if cuda_avail:
        try:
            from dnatok_bpe_kernel import _load_extension, _try_load_precompiled_so
            aot_bpe = _try_load_precompiled_so("dnatok_bpe_v2") is not None
            _load_extension("v2")
            bpe_ext_status = "ready (AOT precompiled)" if aot_bpe else "ready (JIT compiled)"
        except Exception as e:
            bpe_ext_status = f"unavailable ({e})"
        try:
            from dnatok_bpe_kernel import _try_load_precompiled_so, get_fast_lut_kernel
            aot_lut = _try_load_precompiled_so("dnatok_fast_lut_v3") is not None
            get_fast_lut_kernel()
            lut_ext_status = "ready (AOT precompiled)" if aot_lut else "ready (JIT compiled)"
        except Exception as e:
            lut_ext_status = f"unavailable ({e})"

    # Offline synthetic parity check via Evo2ByteTokenizer
    from dnatok_compat import Evo2ByteTokenizer
    import dnatok
    evo_tok = Evo2ByteTokenizer()
    acc_tok = dnatok.accelerate(evo_tok, device=("cuda" if cuda_avail else "cpu"))
    probes = ["ACGTACGTNNTGCA", "GATTACA" * 9]
    got = acc_tok(probes, padding=True, return_tensors="pt")
    ref = evo_tok(probes, padding=True, return_tensors="pt")
    parity_ok = bool(
        torch.equal(got["input_ids"].cpu(), ref["input_ids"].cpu())
        and torch.equal(got["attention_mask"].cpu(), ref["attention_mask"].cpu())
    )

    report = {
        "dnatok_version": __version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "torch": torch.__version__,
        "transformers": tf_ver,
        "tokenizers": tok_ver,
        "cuda_available": cuda_avail,
        "gpu_device": gpu_name or "none",
        "compute_capability": sm_cap or "n/a",
        "nvcc_found": bool(nvcc_path),
        "ninja_found": bool(ninja_path),
        "cuda_bpe_kernel": bpe_ext_status,
        "cuda_fast_lut_kernel": lut_ext_status,
        "offline_byte_lut_parity": "PASS" if parity_ok else "FAIL",
    }
    _emit(report, args.json)
    return 0 if parity_ok else 1


def cmd_info(args) -> int:
    device = args.device or _default_device()
    hf, dn = _build_dnatok(args.model)
    info = {
        "model": args.model,
        "tokenizer_class": type(hf).__name__,
        "vocab_size": int(getattr(hf, "vocab_size", 0)) or (len(hf.get_vocab()) if hasattr(hf, "get_vocab") else 0),
        "selected_path": _detect_path(dn),
        "device": device,
        "kmer_k": dn.kmer_k,
        "kmer_phase_shifting": bool(getattr(dn, "kmer_is_phase_shifting", False)) if dn.kmer_k else None,
        "has_ascii_lut": dn.ascii_lut is not None and dn.use_ids_path,
        "has_gpu_bpe_backend": dn.bpe_backend is not None,
        "has_cached_lmm": dn.lmm_bpe is not None,
        "padding_side": dn.padding_side,
        "id_pad": int(dn.id_pad),
    }
    _emit(info, args.json)
    return 0


def cmd_encode(args) -> int:
    device = args.device or _default_device()
    _, dn = _build_dnatok(args.model)
    ids_dev, mask_dev = dn.encode_batch_to_device([args.seq], device=device)
    ids = ids_dev[0][mask_dev[0].bool()].cpu().tolist()
    payload = {
        "model": args.model,
        "sequence": args.seq[:80] + ("..." if len(args.seq) > 80 else ""),
        "sequence_length_bp": len(args.seq),
        "n_tokens": len(ids),
        "token_ids": ids if args.json else ids[:32] + (["..."] if len(ids) > 32 else []),
        "selected_path": _detect_path(dn),
    }
    _emit(payload, args.json)
    return 0


def cmd_certify(args) -> int:
    from dnatok.certify import certify
    device = args.device or _default_device()
    hf = _load_tokenizer(args.model)
    cert = certify(hf, device=device, n_random=args.n, window_bp=args.window)
    payload = cert.to_dict()
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(cert.to_json(indent=2) + "\n", encoding="utf-8")
    _emit(payload, args.json)
    return 0 if cert.verified_exact else 1


def cmd_validate(args) -> int:
    device = args.device or _default_device()
    hf, dn = _build_dnatok(args.model)
    rng = random.Random(args.seed)
    alphabet = "acgt" if "glm2" in args.model.lower() else "ACGTN"
    seqs = ["".join(rng.choices(alphabet, k=args.window)) for _ in range(args.n)]
    ids_dev, mask_dev = dn.encode_batch_to_device(seqs, device=device)
    ids_cpu = ids_dev.cpu()
    mask_cpu = mask_dev.cpu().bool()

    hf_batch = hf(
        seqs, add_special_tokens=False, padding=False, truncation=False, return_tensors=None
    )["input_ids"]
    n_match = n_mismatch = 0
    first_mismatch = None
    for i, s in enumerate(seqs):
        hf_ids = hf_batch[i]
        if hasattr(hf_ids, "tolist"):
            hf_ids = hf_ids.tolist()
        dn_ids = ids_cpu[i][mask_cpu[i]].tolist()
        if list(dn_ids) == list(hf_ids):
            n_match += 1
        else:
            n_mismatch += 1
            if first_mismatch is None:
                first_mismatch = {
                    "i": i,
                    "seq_head": s[:40],
                    "dnatok_head": list(dn_ids)[:8],
                    "hf_head": list(hf_ids)[:8],
                }
    payload = {
        "model": args.model,
        "n_sequences": args.n,
        "n_match": n_match,
        "n_mismatch": n_mismatch,
        "match_rate": n_match / args.n,
        "selected_path": _detect_path(dn),
        "first_mismatch": first_mismatch,
    }
    _emit(payload, args.json)
    return 0 if n_mismatch == 0 else 1


def cmd_bench(args) -> int:
    import torch
    device = args.device or _default_device()
    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    os.environ["RAYON_NUM_THREADS"] = str(args.hf_threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "true" if args.hf_threads > 1 else "false"
    hf, dn = _build_dnatok(args.model)
    rng = random.Random(args.seed)
    alphabet = "acgt" if "glm2" in args.model.lower() else "ACGT"
    seqs = ["".join(rng.choices(alphabet, k=args.window)) for _ in range(args.n)]
    bp_total = sum(len(s) for s in seqs)

    w_enc = hf(seqs[: min(args.chunk, args.n)], add_special_tokens=False, padding="longest", return_tensors="pt")
    if is_cuda:
        _ = w_enc["input_ids"].to(device)
    _ = dn.encode_batch_to_device(seqs[: min(args.chunk, args.n)], device=device)
    if is_cuda:
        torch.cuda.synchronize()

    # Symmetric device-ready HF timing (CPU encode + H2D transfer when device is CUDA)
    shards_hf = []
    t_hf_host = 0.0
    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(0, args.n, args.chunk):
        th0 = time.perf_counter()
        enc = hf(seqs[i : i + args.chunk], add_special_tokens=False, padding="longest", return_tensors="pt")
        t_hf_host += time.perf_counter() - th0
        ids_t = enc["input_ids"]
        msk_t = enc.get("attention_mask")
        if is_cuda:
            ids_t = ids_t.to(device, non_blocking=True)
            if msk_t is not None:
                msk_t = msk_t.to(device, non_blocking=True)
        shards_hf.append((ids_t, msk_t))
    if is_cuda:
        torch.cuda.synchronize()
    t_hf = time.perf_counter() - t0

    shards_dn = []
    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(0, args.n, args.chunk):
        shards_dn.append(dn.encode_batch_to_device(seqs[i : i + args.chunk], device=device))
    if is_cuda:
        torch.cuda.synchronize()
    t_dn = time.perf_counter() - t0

    payload = {
        "model": args.model,
        "n_sequences": args.n,
        "window_bp": args.window,
        "chunk": args.chunk,
        "total_bp": bp_total,
        "hf_threads": args.hf_threads,
        "hf_time_s": round(t_hf, 4),
        "hf_mbp_per_s": round(bp_total / max(t_hf, 1e-9) / 1e6, 2),
        "hf_host_only_mbp_per_s": round(bp_total / max(t_hf_host, 1e-9) / 1e6, 2),
        "dnatok_time_s": round(t_dn, 4),
        "dnatok_mbp_per_s": round(bp_total / max(t_dn, 1e-9) / 1e6, 2),
        "speedup_dnatok_vs_hf": round(t_hf / max(t_dn, 1e-9), 2),
        "selected_path": _detect_path(dn),
        "device": device,
    }
    _emit(payload, args.json)
    return 0


def cmd_demo(args) -> int:
    print("=" * 70)
    print(f"DNAtok demo -- model={args.model}")
    print("=" * 70)
    print("\n[1/4] tokenizer info ...")
    args.json = False
    cmd_info(args)

    print("\n[2/4] encode a sample sequence ...")
    sample = args.sample or ("acgt" * 15 if "glm2" in args.model.lower() else "ACGT" * 15)
    args.seq = sample
    cmd_encode(args)

    print("\n[3/4] SHA-256 parity certification vs upstream ...")
    args.n = 64
    args.window = 256
    args.out = None
    rc = cmd_certify(args)
    if rc != 0:
        print("  FAIL: parity mismatch")
        return rc
    print("  PASS: 100% certified bit-identical")

    print("\n[4/4] quick throughput benchmark (n=256, win=1024, chunk=64, HF threads=8) ...")
    args.n = 256
    args.window = 1024
    args.chunk = 64
    args.hf_threads = 8
    args.seed = 11
    return cmd_bench(args)


def cmd_list_models(args) -> int:
    rows = [
        {"configuration": fam, "hf_id": hf_id, "backend": path, "tested_on": tested, "notes": notes}
        for fam, (hf_id, path, tested, notes) in MODEL_REGISTRY.items()
    ]
    if args.json:
        json.dump(rows, sys.stdout, indent=2)
        print()
    else:
        widths = {k: max(len(k), max(len(str(r[k])) for r in rows)) for k in rows[0]}
        print("  " + "  ".join(k.ljust(widths[k]) for k in rows[0]))
        print("  " + "  ".join("-" * widths[k] for k in rows[0]))
        for r in rows:
            print("  " + "  ".join(str(r[k]).ljust(widths[k]) for k in rows[0]))
    return 0


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="dnatok",
        description="DNAtok: Eliminating host-side tokenization bottlenecks across 16 genomic foundation-model families.",
    )
    ap.add_argument("--version", "-V", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p, with_model: bool = True) -> None:
        if with_model:
            p.add_argument("--model", required=True, help="Hugging Face model ID (e.g. zhihan1996/DNABERT-2-117M)")
        p.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
        p.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    p = sub.add_parser("doctor", help="Run zero-network GPU, CUDA extension, and parity health check")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("info", help="Inspect discovered fast path and tokenizer metadata")
    _add_common(p)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("encode", help="Encode a single DNA sequence")
    _add_common(p)
    p.add_argument("--seq", required=True, help="DNA sequence")
    p.set_defaults(func=cmd_encode)

    p = sub.add_parser("certify", help="Issue a SHA-256 structural and empirical parity certificate")
    _add_common(p)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--out", default=None, help="Optional JSON certificate output path")
    p.set_defaults(func=cmd_certify)

    p = sub.add_parser("validate", help="Verify bit-identical output against upstream reference")
    _add_common(p)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("bench", help="Symmetric device-ready tokenization throughput benchmark")
    _add_common(p)
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--hf-threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=11)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("demo", help="Run info + encode + certify + quick bench")
    _add_common(p)
    p.add_argument("--sample", default=None)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("list-models", help="List all 19 validated open-weight model configurations")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_list_models)

    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\n[dnatok] interrupted", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"\n[dnatok] error: {type(e).__name__}: {e}", file=sys.stderr)
        if os.environ.get("DNATOK_DEBUG"):
            import traceback
            traceback.print_exc()
        return 2


if __name__ == "__main__":
    sys.exit(main())
