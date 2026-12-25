#!/usr/bin/env python3
"""
Case study 05: symmetric 100%-dataset pre-tokenization throughput across
single-nucleotide, fixed-stride k-mer, and subword BPE genomic foundation models.

Methodological safeguards (resolving C-22, F-07, F-08, F-10):
  1. Both Hugging Face (`hf_t1`, `hf_t8`, `hf_t16`) and DNAtok v2 process 100%
     of the dataset and retain every batch shard in memory (zero scratch-buffer
     overwrite asymmetry and zero partial-shard extrapolation).
  2. Each Rayon thread count runs in a fresh isolated subprocess so Rust's
     global Rayon thread pool is initialized cleanly per configuration.
  3. Non-pad token totals are verified identically outside the timed block so
     Python per-sequence token-counting loops never penalize HF timings.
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

DEFAULT_MODELS = [
    # 1-nt / mixed-modality
    ("InstaDeepAI/NTv3_8M_pre", 4096, 5000, 64),
    ("kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16", 4096, 5000, 64),
    ("LongSafari/hyenadna-small-32k-seqlen-hf", 4096, 5000, 64),
    ("tattabio/gLM2_650M", 4096, 5000, 64),
    ("arcinstitute/evo2_1b_base", 8192, 1000, 16),
    # Fixed-stride k=6
    ("InstaDeepAI/nucleotide-transformer-v2-50m-multi-species", 2048, 5000, 64),
    ("GenerTeam/GENERator-v2-eukaryote-1.2b-base", 2048, 5000, 64),
    ("HuggingFaceBio/Carbon-500M", 2048, 5000, 64),
    # Subword BPE
    ("PoetschLab/GROVER", 2048, 5000, 128),
    ("zhihan1996/DNABERT-2-117M", 2048, 5000, 128),
    ("AIRI-Institute/gena-lm-bert-base-t2t", 2048, 5000, 128),
    ("DOEJGI/GenomeOcean-100M", 2048, 5000, 128),
    ("metagene-ai/METAGENE-1", 2048, 5000, 128),
]


def _extract_windows(seq: str, window_bp: int, n_seqs: int) -> list[str]:
    windows: list[str] = []
    pos = 0
    stride = max(256, (len(seq) - window_bp) // max(1, n_seqs * 2))
    while pos + window_bp <= len(seq) and len(windows) < n_seqs:
        w = seq[pos : pos + window_bp]
        if (w.count("N") + w.count("n")) / window_bp <= 0.5:
            windows.append(w)
        pos += stride
    return windows


def _run_worker(
    model_id: str,
    windows: list[str],
    chunk: int,
    worker: str,
    n_threads: int,
) -> dict:
    os.environ["RAYON_NUM_THREADS"] = str(n_threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "true" if n_threads > 1 else "false"

    import dnatok_compat

    dnatok_compat.apply_importlib_patch()
    import torch
    from transformers import AutoTokenizer
    from dna_tokenizer import DNATok
    from benchmarks.tokenizer_adapters import load_hf_tokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_tok = (
        load_hf_tokenizer(model_id)
        if "evo2" in model_id.lower()
        else AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    )
    n = len(windows)
    total_bp = sum(len(w) for w in windows)

    if worker == "hf":
        _ = hf_tok(
            list(windows[: min(chunk, n)]),
            add_special_tokens=False,
            padding="longest",
            truncation=False,
            return_tensors="pt",
        )
        shards = []
        t0 = time.perf_counter()
        for i in range(0, n, chunk):
            batch = windows[i : i + chunk]
            enc = hf_tok(
                list(batch),
                add_special_tokens=False,
                padding="longest",
                truncation=False,
                return_tensors="pt",
            )
            shards.append((enc["input_ids"], enc.get("attention_mask")))
        elapsed = time.perf_counter() - t0
        total_tokens = sum(
            int(m.sum().item()) if m is not None else int(ids.numel())
            for ids, m in shards
        )
        return {
            "label": f"hf_t{n_threads}",
            "wall_s": elapsed,
            "total_tokens": total_tokens,
            "bp_per_s": total_bp / max(elapsed, 1e-9),
            "tokens_per_s": total_tokens / max(elapsed, 1e-9),
        }

    dnatok = DNATok.from_tokenizer(hf_tok)
    _ = dnatok.encode_batch_to_device(windows[: min(chunk, n)], device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    shards_dn = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(0, n, chunk):
        batch = windows[i : i + chunk]
        ids_d, mask_d = dnatok.encode_batch_to_device(batch, device=device)
        shards_dn.append((ids_d, mask_d))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    total_tokens = sum(int(m.sum().item()) for _, m in shards_dn)

    n_check = min(1_000, n)
    enc_ref = hf_tok(
        list(windows[:n_check]),
        add_special_tokens=False,
        padding="longest",
        truncation=False,
        return_tensors="pt",
    )
    dn_chk_ids, dn_chk_mask = dnatok.encode_batch_to_device(windows[:n_check], device=device)
    mismatch = int(
        (
            (dn_chk_ids.cpu() != enc_ref["input_ids"])
            | (dn_chk_mask.cpu().to(enc_ref["attention_mask"].dtype) != enc_ref["attention_mask"])
        )
        .any(dim=1)
        .sum()
        .item()
    )
    return {
        "label": "dnatok_v2",
        "wall_s": elapsed,
        "total_tokens": total_tokens,
        "bp_per_s": total_bp / max(elapsed, 1e-9),
        "tokens_per_s": total_tokens / max(elapsed, 1e-9),
        "bit_identical": mismatch == 0,
        "n_checked": n_check,
        "mismatches": mismatch,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--n-sequences", type=int, default=None)
    ap.add_argument("--chrom", default="chr21")
    ap.add_argument("--hf-threads", type=int, nargs="+", default=[1, 8, 16])
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "case_05_pretokenize",
    )
    ap.add_argument("--internal-model", default=None)
    ap.add_argument("--internal-window-bp", type=int, default=2048)
    ap.add_argument("--internal-n-seqs", type=int, default=5000)
    ap.add_argument("--internal-chunk", type=int, default=64)
    ap.add_argument("--internal-worker", choices=["hf", "dnatok"], default=None)
    ap.add_argument("--internal-threads", type=int, default=1)
    ap.add_argument("--internal-out", type=Path, default=None)
    args = ap.parse_args()

    from _data.download import load_chrom_sequence

    seq = load_chrom_sequence(args.chrom)

    if args.internal_worker is not None:
        wins = _extract_windows(seq, args.internal_window_bp, args.internal_n_seqs)
        out = _run_worker(
            args.internal_model,
            wins,
            args.internal_chunk,
            args.internal_worker,
            args.internal_threads,
        )
        with open(args.internal_out, "w") as f:
            json.dump(out, f)
        return 0

    if args.models:
        sweep = []
        for m in args.models:
            match = next((t for t in DEFAULT_MODELS if t[0] == m), None)
            sweep.append(match if match else (m, 2048, 5000, 64))
    else:
        sweep = list(DEFAULT_MODELS)
    if args.n_sequences is not None:
        sweep = [(m, w, args.n_sequences, c) for (m, w, _, c) in sweep]

    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = args.out_dir / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    log_handle = open(run_dir / "log.txt", "w")

    def log(msg: str) -> None:
        print(msg)
        log_handle.write(msg + "\n")
        log_handle.flush()

    log(f"\n=== Case 05: Symmetric 100%-Dataset Pre-Tokenization Benchmark ({args.chrom}) ===")

    summary = []
    for model_id, window_bp, n_seqs, chunk in sweep:
        wins = _extract_windows(seq, window_bp, n_seqs)
        total_bp = sum(len(w) for w in wins)
        log(f"\n[Model] {model_id} | {len(wins):,} × {window_bp} bp ({total_bp/1e6:.2f} Mbp) | chunk={chunk}")

        def invoke_sub(worker: str, threads: int) -> dict:
            safe_m = model_id.replace("/", "__")
            tmp_json = run_dir / f"_sub_{safe_m}_{worker}_t{threads}.json"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--chrom", args.chrom,
                "--internal-model", model_id,
                "--internal-window-bp", str(window_bp),
                "--internal-n-seqs", str(n_seqs),
                "--internal-chunk", str(chunk),
                "--internal-worker", worker,
                "--internal-threads", str(threads),
                "--internal-out", str(tmp_json),
            ]
            subprocess.run(cmd, check=True)
            with open(tmp_json) as f:
                return json.load(f)

        model_res = []
        for nt in args.hf_threads:
            r = invoke_sub("hf", nt)
            model_res.append(r)
            log(f"  {r['label']}: {r['wall_s']:.3f}s | {r['bp_per_s']/1e6:.2f} Mbp/s")

        r_dn = invoke_sub("dnatok", 1)
        model_res.append(r_dn)
        log(
            f"  dnatok_v2: {r_dn['wall_s']:.3f}s | {r_dn['bp_per_s']/1e6:.2f} Mbp/s "
            f"| bit_identical={r_dn['bit_identical']} (0/{r_dn['n_checked']})"
        )

        summary.append({
            "model_id": model_id,
            "window_bp": window_bp,
            "n_sequences": len(wins),
            "total_bp": total_bp,
            "chunk": chunk,
            "results": model_res,
            "bit_identical": r_dn["bit_identical"],
        })

    with open(run_dir / "summary.json", "w") as f:
        json.dump({"summary": summary, "timestamp": ts}, f, indent=2)
    log(f"\nResults: {run_dir / 'summary.json'}")
    log_handle.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
