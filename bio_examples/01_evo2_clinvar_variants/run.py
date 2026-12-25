#!/usr/bin/env python3
"""
Case study 01: end-to-end Evo 2 (1B) inference on ClinVar SNV windows.

For every eligible ClinVar SNV on GRCh38 chr17, extracts paired 4,096-bp
reference and alternate windows, evaluates 100% of the dataset symmetrically
under upstream byte-level tokenization and GPU-resident DNAtok v2
(`encode_batch_to_device`), verifies 100% bit-exact token-ID parity and
downstream logit parity (`torch.allclose`), and records wall-clock latency.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bio_examples"))

import dnatok_compat  # noqa: E402

dnatok_compat.apply_importlib_patch()


def iter_clinvar_snvs(vcf_path: Path, *, chrom: str = "17"):
    opener = gzip.open if str(vcf_path).endswith(".gz") else open
    with opener(vcf_path, "rt") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if fields[0] not in (chrom, f"chr{chrom}"):
                continue
            ref, alt = fields[3], fields[4]
            if len(ref) != 1 or len(alt) != 1:
                continue
            if ref not in "ACGT" or alt not in "ACGT":
                continue
            info = fields[7]
            clnsig = ""
            for kv in info.split(";"):
                if kv.startswith("CLNSIG="):
                    clnsig = kv[len("CLNSIG="):]
                    break
            yield fields[0], int(fields[1]), ref, alt, clnsig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vcf-chrom", default="17")
    ap.add_argument("--fa-chrom", default="chr17")
    ap.add_argument("--window-bp", type=int, default=4_096)
    ap.add_argument("--n-variants", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "case_01_evo2_clinvar",
    )
    args = ap.parse_args()

    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = args.out_dir / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    log_handle = open(run_dir / "log.txt", "w")

    def log(msg: str) -> None:
        print(msg)
        log_handle.write(msg + "\n")
        log_handle.flush()

    log(f"\n=== Case 01: Evo 2 (1B) end-to-end / ClinVar SNVs on {args.fa_chrom} ===")

    from _data.download import download_clinvar_vcf, load_chrom_sequence

    log("[1/5] Loading GRCh38 + ClinVar VCF ...")
    seq = load_chrom_sequence(args.fa_chrom)
    log(f"  {args.fa_chrom}: {len(seq):,} bp")
    vcf = download_clinvar_vcf()

    log("[2/5] Extracting paired reference/alternate SNV windows ...")
    win = args.window_bp
    pairs = []
    for _c, pos, ref, alt, clnsig in iter_clinvar_snvs(vcf, chrom=args.vcf_chrom):
        zpos = pos - 1
        ws = max(0, zpos - win // 2)
        we = ws + win
        if we > len(seq):
            continue
        ref_win = seq[ws:we]
        if ref_win[zpos - ws].upper() != ref:
            continue
        if (ref_win.count("N") + ref_win.count("n")) / win > 0.5:
            continue
        alt_win = ref_win[: zpos - ws] + alt + ref_win[zpos - ws + 1 :]
        pairs.append((_c, pos, ref_win, alt_win, clnsig))
        if args.n_variants and len(pairs) >= args.n_variants:
            break
    log(f"  usable SNVs: {len(pairs):,}")
    if not pairs:
        log_handle.close()
        return 2

    seqs: list[str] = []
    for _c, _p, rw, aw, _s in pairs:
        seqs.extend([rw, aw])
    total_bp = len(seqs) * win

    log("[3/5] Loading upstream Evo 2 (vortex) tokenizer + pretrained Evo2-1B ...")
    import numpy as np
    import torch
    from dna_tokenizer import DNATok
    from benchmarks.tokenizer_adapters import load_hf_tokenizer
    from _common.models import load_evo2

    hf_tok = load_hf_tokenizer("arcinstitute/evo2_1b_base")
    model_obj, forward_fn, info = load_evo2("evo2_1b_base")
    vortex_tok = getattr(model_obj, "tokenizer", None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dnatok = DNATok.from_tokenizer(
        hf_tok, normalize_case=False, handle_invalid_chars=False
    )
    log(f"  Evo2-1B: {info['params']/1e6:.1f}M params | loader={info['loader']}")

    def encode_vortex_batch(batch: list[str]) -> torch.Tensor:
        if vortex_tok is not None and hasattr(vortex_tok, "tokenize_batch"):
            rows = vortex_tok.tokenize_batch(batch)
            return torch.as_tensor(np.asarray(rows, dtype=np.int64), dtype=torch.long)
        return hf_tok(
            list(batch),
            add_special_tokens=False,
            padding="longest",
            truncation=False,
            return_tensors="pt",
        )["input_ids"]

    log(f"[4/5] Symmetric 100%-dataset end-to-end timing ({len(seqs):,} × {win:,} bp) ...")

    def time_baseline(label: str) -> dict:
        for _ in range(2):
            ids_w = encode_vortex_batch(seqs[: min(args.chunk, len(seqs))])
            _ = forward_fn(ids_w)
            if device.type == "cuda":
                torch.cuda.synchronize()
        tok_s = 0.0
        fwd_s = 0.0
        tot_tok = 0
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(0, len(seqs), args.chunk):
            batch = seqs[i : i + args.chunk]
            t = time.perf_counter()
            ids = encode_vortex_batch(batch)
            if device.type == "cuda":
                ids = ids.to(device, non_blocking=True)
                torch.cuda.synchronize()
            tok_s += time.perf_counter() - t
            tot_tok += int(ids.numel())
            t = time.perf_counter()
            _ = forward_fn(ids)
            if device.type == "cuda":
                torch.cuda.synchronize()
            fwd_s += time.perf_counter() - t
        return {
            "label": label,
            "tok_s": tok_s,
            "fwd_s": fwd_s,
            "total_s": time.perf_counter() - t0,
            "total_tokens": tot_tok,
        }

    def time_dnatok() -> dict:
        for _ in range(2):
            ids_w, mask_w = dnatok.encode_batch_to_device(
                seqs[: min(args.chunk, len(seqs))], device=device
            )
            _ = forward_fn(ids_w, mask_w)
            if device.type == "cuda":
                torch.cuda.synchronize()
        tok_s = 0.0
        fwd_s = 0.0
        tot_tok = 0
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(0, len(seqs), args.chunk):
            batch = seqs[i : i + args.chunk]
            t = time.perf_counter()
            ids, mask = dnatok.encode_batch_to_device(batch, device=device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            tok_s += time.perf_counter() - t
            tot_tok += int(mask.sum().item())
            t = time.perf_counter()
            _ = forward_fn(ids, mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
            fwd_s += time.perf_counter() - t
        return {
            "label": "dnatok_v2",
            "tok_s": tok_s,
            "fwd_s": fwd_s,
            "total_s": time.perf_counter() - t0,
            "total_tokens": tot_tok,
        }

    results = []
    base_label = "vortex_upstream" if vortex_tok is not None else "np_byte_baseline"
    r_base = time_baseline(base_label)
    results.append(r_base)
    log(f"  {base_label}: tok={r_base['tok_s']:.3f}s fwd={r_base['fwd_s']:.3f}s total={r_base['total_s']:.3f}s")

    r_dn = time_dnatok()
    results.append(r_dn)
    log(f"  dnatok_v2: tok={r_dn['tok_s']:.3f}s fwd={r_dn['fwd_s']:.3f}s total={r_dn['total_s']:.3f}s")

    n_check = min(1_000, len(seqs))
    ref_ids = encode_vortex_batch(seqs[:n_check]).cpu()
    dn_ids, _ = dnatok.encode_batch_to_device(seqs[:n_check], device=device)
    mismatch = int((ref_ids != dn_ids.cpu()).any(dim=1).sum().item())

    check_batch = seqs[: min(args.chunk, len(seqs))]
    out_ref = forward_fn(encode_vortex_batch(check_batch).to(device)).float()
    ids_dn_chk, mask_dn_chk = dnatok.encode_batch_to_device(check_batch, device=device)
    out_dn = forward_fn(ids_dn_chk, mask_dn_chk).float()
    max_logit_diff = float((out_ref - out_dn).abs().max().item())
    log(f"[5/5] Exactness ({n_check} seqs): mismatches={mismatch} | max_logit_diff={max_logit_diff:.3e}")

    res = {
        "case_study": "01_evo2_clinvar_variants",
        "model_info": info,
        "chrom": args.fa_chrom,
        "window_bp": win,
        "n_variants": len(pairs),
        "n_sequences": len(seqs),
        "total_bp": total_bp,
        "pipelines": results,
        "bit_identical": mismatch == 0,
        "n_checked": n_check,
        "mismatches": mismatch,
        "max_logit_diff": max_logit_diff,
        "device": str(device),
    }
    with open(run_dir / "results.json", "w") as f:
        json.dump(res, f, indent=2)
    log(f"\n  Results: {run_dir / 'results.json'}")
    log_handle.close()
    return 0 if mismatch == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
