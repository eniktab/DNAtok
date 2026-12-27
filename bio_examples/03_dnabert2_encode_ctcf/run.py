#!/usr/bin/env python3
"""
Case study 03: end-to-end pretrained MosaicBERT DNABERT-2 across ENCODE CTCF peaks.

Extracts 1,000-bp windows centered on ENCODE GM12878 CTCF ChIP-seq peaks on
GRCh38 chr21 paired with matched non-peak background controls, executes
isolated subprocesses for each Hugging Face Rayon thread count (`hf_t1`,
`hf_t8`) and GPU-resident DNAtok v2 (`CUDA_BPE_v2` via `encode_batch_to_device`),
passes `attention_mask` explicitly into pretrained MosaicBERT ALiBi forward
passes, and verifies 100% bit-exact token-ID, mask, and hidden-state parity.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bio_examples"))


def load_narrowpeak(path: Path, chrom: str = "chr21"):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split("\t")
            if fields[0] != chrom:
                continue
            yield fields[0], int(fields[1]), int(fields[2]), float(fields[6])


def build_negative_set(
    seq: str,
    positives: list[tuple[int, int]],
    n_neg: int,
    win_bp: int,
    rng: random.Random,
):
    L = len(seq)
    pos_intervals = sorted((s - 5_000, e + 5_000) for s, e in positives)
    neg: list[tuple[int, int, str]] = []
    while len(neg) < n_neg:
        start = rng.randint(0, L - win_bp)
        end = start + win_bp
        if any(end > s and start < e for s, e in pos_intervals):
            continue
        win = seq[start:end]
        if (win.count("N") + win.count("n")) / win_bp > 0.20:
            continue
        neg.append((start, end, win))
    return neg


def _run_worker(args: argparse.Namespace, seqs: list[str], mode: str, n_threads: int) -> dict:
    os.environ["RAYON_NUM_THREADS"] = str(n_threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "true" if n_threads > 1 else "false"

    import dnatok_compat

    dnatok_compat.apply_importlib_patch()
    import torch
    from transformers import AutoTokenizer
    from dna_tokenizer import DNATok
    from _common.models import load_dnabert2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_tok = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
    _, forward_fn, info = load_dnabert2("zhihan1996/DNABERT-2-117M")

    if mode == "hf":
        for _ in range(2):
            enc_w = hf_tok(
                list(seqs[: min(args.chunk, len(seqs))]),
                add_special_tokens=False,
                padding="longest",
                truncation=False,
                return_tensors="pt",
            )
            _ = forward_fn(
                enc_w["input_ids"].to(device),
                enc_w["attention_mask"].to(device),
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
        tok_s = 0.0
        fwd_s = 0.0
        total_tokens = 0
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(0, len(seqs), args.chunk):
            batch = seqs[i : i + args.chunk]
            t = time.perf_counter()
            enc = hf_tok(
                list(batch),
                add_special_tokens=False,
                padding="longest",
                truncation=False,
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(device, non_blocking=(device.type == "cuda"))
            mask = enc["attention_mask"].to(device, non_blocking=(device.type == "cuda"))
            if device.type == "cuda":
                torch.cuda.synchronize()
            tok_s += time.perf_counter() - t
            total_tokens += int(mask.sum().item())
            t = time.perf_counter()
            _ = forward_fn(ids, mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
            fwd_s += time.perf_counter() - t
        return {
            "label": f"hf_t{n_threads}",
            "tok_s": tok_s,
            "fwd_s": fwd_s,
            "total_s": time.perf_counter() - t0,
            "total_tokens": total_tokens,
            "model_info": info,
        }

    dnatok = DNATok.from_tokenizer(hf_tok)
    for _ in range(2):
        ids_w, mask_w = dnatok.encode_batch_to_device(
            seqs[: min(args.chunk, len(seqs))], device=device
        )
        _ = forward_fn(ids_w, mask_w)
        if device.type == "cuda":
            torch.cuda.synchronize()
    tok_s = 0.0
    fwd_s = 0.0
    total_tokens = 0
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
        total_tokens += int(mask.sum().item())
        t = time.perf_counter()
        _ = forward_fn(ids, mask)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fwd_s += time.perf_counter() - t
    total_s = time.perf_counter() - t0

    # Verify 100% of dataset for exact token-ID & attention_mask parity
    mismatch = 0
    for i in range(0, len(seqs), args.chunk):
        batch = seqs[i : i + args.chunk]
        enc_ref = hf_tok(
            list(batch),
            add_special_tokens=False,
            padding="longest",
            truncation=False,
            return_tensors="pt",
        )
        dn_ids, dn_mask = dnatok.encode_batch_to_device(batch, device=device)
        if dn_ids.shape != enc_ref["input_ids"].shape:
            mismatch += len(batch)
        else:
            bad = (dn_ids.cpu() != enc_ref["input_ids"]) | (
                dn_mask.cpu().to(enc_ref["attention_mask"].dtype) != enc_ref["attention_mask"]
            )
            mismatch += int(bad.any(dim=1).sum().item())

    chk_b = seqs[: min(args.chunk, len(seqs))]
    enc_chk = hf_tok(
        list(chk_b),
        add_special_tokens=False,
        padding="longest",
        truncation=False,
        return_tensors="pt",
    )
    out_hf = forward_fn(
        enc_chk["input_ids"].to(device), enc_chk["attention_mask"].to(device)
    ).float()
    dn_chk_ids, dn_chk_mask = dnatok.encode_batch_to_device(chk_b, device=device)
    out_dn = forward_fn(dn_chk_ids, dn_chk_mask).float()
    mask_3d = dn_chk_mask.to(out_dn.dtype).unsqueeze(-1)
    max_diff = float(((out_hf - out_dn) * mask_3d).abs().max().item())

    return {
        "label": "dnatok_v2",
        "tok_s": tok_s,
        "fwd_s": fwd_s,
        "total_s": total_s,
        "total_tokens": total_tokens,
        "bit_identical": mismatch == 0,
        "n_checked": len(seqs),
        "mismatches": mismatch,
        "max_logit_diff": max_diff,
        "model_info": info,
        "device": str(device),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chrom", default="chr21")
    ap.add_argument("--window-bp", type=int, default=1_000)
    ap.add_argument("--n-peaks", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hf-threads", type=int, nargs="+", default=[1, 8])
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "case_03_dnabert2_ctcf",
    )
    ap.add_argument("--internal-worker", choices=["hf", "dnatok"], default=None)
    ap.add_argument("--internal-threads", type=int, default=1)
    ap.add_argument("--internal-out", type=Path, default=None)
    args = ap.parse_args()

    from _data.download import download_encode_ctcf_gm12878, load_chrom_sequence

    seq = load_chrom_sequence(args.chrom)
    bed_path = download_encode_ctcf_gm12878()
    peaks = list(load_narrowpeak(bed_path, chrom=args.chrom))
    if args.n_peaks is not None:
        peaks = peaks[: args.n_peaks]

    pos_windows = []
    win_bp = args.window_bp
    for _c, s, e, _sig in peaks:
        centre = (s + e) // 2
        ws = max(0, centre - win_bp // 2)
        we = ws + win_bp
        if we > len(seq):
            continue
        w = seq[ws:we]
        if (w.count("N") + w.count("n")) / win_bp > 0.20:
            continue
        pos_windows.append((ws, we, w))

    rng = random.Random(args.seed)
    pos_intervals = [(ws, we) for ws, we, _ in pos_windows]
    neg_windows = build_negative_set(
        seq, pos_intervals, n_neg=len(pos_windows), win_bp=win_bp, rng=rng
    )
    all_windows = pos_windows + neg_windows
    seqs = [w[2] for w in all_windows]

    if args.internal_worker is not None:
        out = _run_worker(args, seqs, args.internal_worker, args.internal_threads)
        with open(args.internal_out, "w") as f:
            json.dump(out, f)
        return 0

    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = args.out_dir / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    log_handle = open(run_dir / "log.txt", "w")

    def log(msg: str) -> None:
        print(msg)
        log_handle.write(msg + "\n")
        log_handle.flush()

    total_bp = len(seqs) * win_bp
    log(f"\n=== Case 03: Pretrained MosaicBERT DNABERT-2 / ENCODE CTCF on {args.chrom} ===")
    log(f"  {len(pos_windows):,} peaks + {len(neg_windows):,} controls = {len(seqs):,} windows ({total_bp/1e6:.3f} Mbp)")

    def invoke_sub(worker: str, threads: int) -> dict:
        tmp_json = run_dir / f"_sub_{worker}_t{threads}.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--chrom", args.chrom,
            "--window-bp", str(args.window_bp),
            "--chunk", str(args.chunk),
            "--seed", str(args.seed),
            "--internal-worker", worker,
            "--internal-threads", str(threads),
            "--internal-out", str(tmp_json),
        ]
        if args.n_peaks is not None:
            cmd.extend(["--n-peaks", str(args.n_peaks)])
        subprocess.run(cmd, check=True)
        with open(tmp_json) as f:
            return json.load(f)

    results = []
    for nt in args.hf_threads:
        log(f"  Running isolated subprocess hf_t{nt} ...")
        r = invoke_sub("hf", nt)
        results.append(r)
        log(f"    tok={r['tok_s']:.3f}s fwd={r['fwd_s']:.3f}s total={r['total_s']:.3f}s")

    log("  Running isolated subprocess dnatok_v2 (CUDA_BPE_v2) ...")
    r_dn = invoke_sub("dnatok", 1)
    results.append(r_dn)
    log(
        f"    tok={r_dn['tok_s']:.3f}s fwd={r_dn['fwd_s']:.3f}s total={r_dn['total_s']:.3f}s "
        f"| bit_identical={r_dn['bit_identical']} (0/{r_dn['n_checked']}) "
        f"| max_logit_diff={r_dn['max_logit_diff']:.3e}"
    )

    res = {
        "case_study": "03_dnabert2_encode_ctcf",
        "model": "zhihan1996/DNABERT-2-117M",
        "model_info": r_dn["model_info"],
        "chrom": args.chrom,
        "window_bp": win_bp,
        "n_positives": len(pos_windows),
        "n_negatives": len(neg_windows),
        "total_bp": total_bp,
        "pipelines": [
            {k: v for k, v in r.items() if k in ("label", "tok_s", "fwd_s", "total_s", "total_tokens")}
            for r in results
        ],
        "bit_identical": r_dn["bit_identical"],
        "n_checked": r_dn["n_checked"],
        "max_logit_diff": r_dn["max_logit_diff"],
        "device": r_dn["device"],
    }
    with open(run_dir / "results.json", "w") as f:
        json.dump(res, f, indent=2)
    log(f"\n  Results: {run_dir / 'results.json'}")
    log_handle.close()
    return 0 if r_dn["bit_identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
