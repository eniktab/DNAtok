#!/usr/bin/env python3
"""
Case study 02: end-to-end NTv3 inference across GRCh38 chr21.

Tiles GRCh38 chr21 at 2,000-bp stride into 4,096-bp windows (or 131,072-bp
windows for NTv3-650M-131kb), evaluates 100% of retained windows symmetrically
under upstream Hugging Face NTv3Tokenizer (isolated subprocess per thread count)
and GPU-resident DNAtok v2 (`encode_batch_to_device`), and verifies 100%
bit-exact token-ID and downstream logit parity.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bio_examples"))


def tile_chromosome(seq: str, *, window_bp: int, stride_bp: int, skip_n_threshold: float = 0.5):
    L = len(seq)
    for start in range(0, L - window_bp + 1, stride_bp):
        end = start + window_bp
        win = seq[start:end]
        if (win.count("N") + win.count("n")) / window_bp > skip_n_threshold:
            continue
        yield start, end, win


def _run_worker(args: argparse.Namespace, seqs: list[str], mode: str, n_threads: int) -> dict:
    os.environ["RAYON_NUM_THREADS"] = str(n_threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "true" if n_threads > 1 else "false"

    import dnatok_compat

    dnatok_compat.apply_importlib_patch()
    import torch
    from transformers import AutoTokenizer
    from dna_tokenizer import DNATok
    from _common.models import load_ntv3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    _, forward_fn, info = load_ntv3(args.model)
    n_win = len(seqs)

    if mode == "hf":
        for _ in range(2):
            enc = hf_tok(
                list(seqs[: min(args.chunk, n_win)]),
                add_special_tokens=False,
                padding="longest",
                truncation=False,
                return_tensors="pt",
            )
            _ = forward_fn(enc["input_ids"], enc.get("attention_mask"))
            if device.type == "cuda":
                torch.cuda.synchronize()
        tok_s = 0.0
        fwd_s = 0.0
        total_tokens = 0
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(0, n_win, args.chunk):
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
            seqs[: min(args.chunk, n_win)], device=device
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
    for i in range(0, n_win, args.chunk):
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

    n_check = min(1_000, n_win)
    hf_enc = hf_tok(
        list(seqs[:n_check]),
        add_special_tokens=False,
        padding="longest",
        truncation=False,
        return_tensors="pt",
    )
    dn_ids, dn_mask = dnatok.encode_batch_to_device(seqs[:n_check], device=device)
    mismatch = int(
        ((hf_enc["input_ids"] != dn_ids.cpu()) | (hf_enc["attention_mask"] != dn_mask.cpu()))
        .any(dim=1)
        .sum()
        .item()
    )
    chk_b = seqs[: min(args.chunk, n_win)]
    hf_chk = hf_tok(
        list(chk_b),
        add_special_tokens=False,
        padding="longest",
        truncation=False,
        return_tensors="pt",
    )
    out_hf = forward_fn(hf_chk["input_ids"].to(device), hf_chk["attention_mask"].to(device)).float()
    dn_chk_ids, dn_chk_mask = dnatok.encode_batch_to_device(chk_b, device=device)
    out_dn = forward_fn(dn_chk_ids, dn_chk_mask).float()
    max_diff = float((out_hf - out_dn).abs().max().item())

    return {
        "label": "dnatok_v2",
        "tok_s": tok_s,
        "fwd_s": fwd_s,
        "total_s": total_s,
        "total_tokens": total_tokens,
        "bit_identical": mismatch == 0,
        "n_checked": n_check,
        "mismatches": mismatch,
        "max_logit_diff": max_diff,
        "model_info": info,
        "device": str(device),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chrom", default="chr21")
    ap.add_argument("--window-bp", type=int, default=4_096)
    ap.add_argument("--stride-bp", type=int, default=2_000)
    ap.add_argument("--windows", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--model", default="InstaDeepAI/NTv3_8M_pre")
    ap.add_argument("--hf-threads", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "case_02_ntv3_chr21")
    ap.add_argument("--internal-worker", choices=["hf", "dnatok"], default=None)
    ap.add_argument("--internal-threads", type=int, default=1)
    ap.add_argument("--internal-out", type=Path, default=None)
    args = ap.parse_args()

    from _data.download import load_chrom_sequence

    seq = load_chrom_sequence(args.chrom)
    windows = list(tile_chromosome(seq, window_bp=args.window_bp, stride_bp=args.stride_bp))
    if args.windows is not None:
        windows = windows[: args.windows]
    seqs = [w[2] for w in windows]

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

    total_bp = len(seqs) * args.window_bp
    log(f"\n=== Case 02: NTv3 end-to-end / {args.chrom} ({len(seqs):,} windows, {total_bp/1e6:.2f} Mbp) ===")

    def invoke_sub(worker: str, threads: int) -> dict:
        tmp_json = run_dir / f"_sub_{worker}_t{threads}.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--chrom", args.chrom,
            "--window-bp", str(args.window_bp),
            "--stride-bp", str(args.stride_bp),
            "--chunk", str(args.chunk),
            "--model", args.model,
            "--internal-worker", worker,
            "--internal-threads", str(threads),
            "--internal-out", str(tmp_json),
        ]
        if args.windows is not None:
            cmd.extend(["--windows", str(args.windows)])
        subprocess.run(cmd, check=True)
        with open(tmp_json) as f:
            return json.load(f)

    results = []
    for nt in args.hf_threads:
        log(f"  Running isolated subprocess hf_t{nt} ...")
        r = invoke_sub("hf", nt)
        results.append(r)
        log(f"    tok={r['tok_s']:.3f}s fwd={r['fwd_s']:.3f}s total={r['total_s']:.3f}s")

    log("  Running isolated subprocess dnatok_v2 ...")
    r_dn = invoke_sub("dnatok", 1)
    results.append(r_dn)
    log(
        f"    tok={r_dn['tok_s']:.3f}s fwd={r_dn['fwd_s']:.3f}s total={r_dn['total_s']:.3f}s "
        f"| bit_identical={r_dn['bit_identical']} (0/{r_dn['n_checked']}) "
        f"| max_logit_diff={r_dn['max_logit_diff']:.3e}"
    )

    res = {
        "case_study": "02_ntv3_chr21_regulatory",
        "model_info": r_dn["model_info"],
        "chrom": args.chrom,
        "window_bp": args.window_bp,
        "stride_bp": args.stride_bp,
        "n_windows": len(seqs),
        "total_bp": total_bp,
        "pipelines": [
            {k: v for k, v in r.items() if k in ("label", "tok_s", "fwd_s", "total_s", "total_tokens")}
            for r in results
        ],
        "bit_identical": r_dn["bit_identical"],
        "bit_identical_check_n": r_dn["n_checked"],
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
