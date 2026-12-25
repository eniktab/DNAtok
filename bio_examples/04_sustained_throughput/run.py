#!/usr/bin/env python3
"""
Case study 04: sustained inference throughput across synchronous, pipelined,
spawned multi-worker PyTorch DataLoader (`num_workers=4, pin_memory=True`),
and GPU-resident DNAtok v2 (`encode_batch_to_device`) regimes.

Isolates Hugging Face Rayon thread counts (`hf_t1`, `hf_t8`) in fresh
subprocesses so thread-pool state never leaks across benchmarks, samples GPU
power/utilization at 20 Hz via in-process NVML (`pynvml`), and passes explicit
`attention_mask` tensors to all model forward passes.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bio_examples"))


class NVMLSampler:
    """In-process 20 Hz NVML GPU utilization & power (Joules) sampler."""

    def __init__(self, period_s: float = 0.05):
        self.period_s = period_s
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._thread = None

    def _loop(self) -> None:
        handle = None
        pynvml = None
        try:
            import pynvml as _nvml

            _nvml.nvmlInit()
            handle = _nvml.nvmlDeviceGetHandleByIndex(0)
            pynvml = _nvml
        except Exception:
            pynvml = None

        while not self._stop.is_set():
            t_now = time.perf_counter()
            util_pct = None
            power_w = None
            if pynvml is not None and handle is not None:
                try:
                    util_pct = int(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
                except Exception:
                    util_pct = None
                try:
                    power_w = float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
                except Exception:
                    power_w = None
            self.samples.append({"t": t_now, "util_pct": util_pct, "power_w": power_w})
            self._stop.wait(self.period_s)

    def summary(self) -> dict:
        utils = sorted(s["util_pct"] for s in self.samples if s["util_pct"] is not None)
        pows = [(s["t"], s["power_w"]) for s in self.samples if s["power_w"] is not None]
        energy_j = 0.0
        for i in range(1, len(pows)):
            dt = pows[i][0] - pows[i - 1][0]
            energy_j += 0.5 * (pows[i][1] + pows[i - 1][1]) * dt
        n_u = len(utils)
        return {
            "util_mean": (sum(utils) / n_u) if n_u else None,
            "util_p50": utils[n_u // 2] if n_u else None,
            "power_mean_w": (sum(p for _, p in pows) / len(pows)) if pows else None,
            "energy_j": energy_j if len(pows) >= 2 else None,
            "n_samples": len(self.samples),
            "n_util_samples": n_u,
            "n_power_samples": len(pows),
        }


class _PrebatchedDataset:
    def __init__(self, batches: list[list[str]]):
        self.batches = batches

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int) -> list[str]:
        return self.batches[idx]


class _HFBatchCollate:
    def __init__(self, model_id: str):
        self.model_id = model_id
        self._tok = None

    def __call__(self, batch_of_batches):
        if self._tok is None:
            os.environ["RAYON_NUM_THREADS"] = "1"
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            import dnatok_compat

            dnatok_compat.apply_importlib_patch()
            from transformers import AutoTokenizer
            from benchmarks.tokenizer_adapters import load_hf_tokenizer

            self._tok = (
                load_hf_tokenizer(self.model_id)
                if "evo2" in self.model_id.lower()
                else AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
            )
        batch = batch_of_batches[0]
        enc = self._tok(
            list(batch),
            add_special_tokens=False,
            padding="longest",
            truncation=False,
            return_tensors="pt",
        )
        return enc["input_ids"], enc.get("attention_mask")


def _run_worker(args: argparse.Namespace, windows: list[str], mode: str, n_threads: int) -> list[dict]:
    os.environ["RAYON_NUM_THREADS"] = str(n_threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "true" if n_threads > 1 else "false"

    import dnatok_compat

    dnatok_compat.apply_importlib_patch()
    import torch
    import torch.multiprocessing as mp
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from dna_tokenizer import DNATok
    from _common.models import load_model_auto
    from benchmarks.tokenizer_adapters import load_hf_tokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_tok = (
        load_hf_tokenizer(args.model)
        if "evo2" in args.model.lower()
        else AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    )
    _, forward_fn, _ = load_model_auto(args.model)

    def hf_tok_fn(batch: list[str]):
        enc = hf_tok(
            list(batch),
            add_special_tokens=False,
            padding="longest",
            truncation=False,
            return_tensors="pt",
        )
        return enc["input_ids"], enc.get("attention_mask")

    for _ in range(3):
        ids_w, mask_w = hf_tok_fn(windows[: args.chunk])
        _ = forward_fn(ids_w.to(device), mask_w.to(device) if mask_w is not None else None)
    if device.type == "cuda":
        torch.cuda.synchronize()

    out_rows: list[dict] = []

    if mode == "hf":
        # 1. Sequential
        sampler = NVMLSampler(0.05)
        if device.type == "cuda":
            torch.cuda.synchronize()
        sampler.start()
        tok_s = 0.0
        fwd_s = 0.0
        tot_tok = 0
        t0 = time.perf_counter()
        for i in range(0, len(windows), args.chunk):
            b = windows[i : i + args.chunk]
            t = time.perf_counter()
            ids, mask = hf_tok_fn(b)
            ids_d = ids.to(device, non_blocking=(device.type == "cuda"))
            mask_d = mask.to(device, non_blocking=(device.type == "cuda")) if mask is not None else None
            if device.type == "cuda":
                torch.cuda.synchronize()
            tok_s += time.perf_counter() - t
            tot_tok += int(mask.sum().item()) if mask is not None else int(ids.numel())
            t = time.perf_counter()
            _ = forward_fn(ids_d, mask_d)
            if device.type == "cuda":
                torch.cuda.synchronize()
            fwd_s += time.perf_counter() - t
        total_s = time.perf_counter() - t0
        sampler.stop()
        out_rows.append({
            "label": f"hf_t{n_threads}_sequential",
            "mode": "sequential",
            "tok_s": tok_s,
            "fwd_s": fwd_s,
            "wait_s": 0.0,
            "total_s": total_s,
            "total_tokens": tot_tok,
            "e2e_tokens_per_s": tot_tok / max(total_s, 1e-9),
            "gpu": sampler.summary(),
        })

        # 2. Thread-pipelined
        sampler = NVMLSampler(0.05)
        q: queue.Queue = queue.Queue(maxsize=4)
        tok_p = 0.0
        fwd_p = 0.0
        wait_p = 0.0
        tot_tok_p = 0

        def producer():
            nonlocal tok_p
            for i in range(0, len(windows), args.chunk):
                t = time.perf_counter()
                pair = hf_tok_fn(windows[i : i + args.chunk])
                tok_p += time.perf_counter() - t
                q.put(pair)
            q.put(None)

        if device.type == "cuda":
            torch.cuda.synchronize()
        sampler.start()
        t0 = time.perf_counter()
        tp = threading.Thread(target=producer, daemon=True)
        tp.start()
        while True:
            tw = time.perf_counter()
            item = q.get()
            wait_p += time.perf_counter() - tw
            if item is None:
                break
            ids, mask = item
            tot_tok_p += int(mask.sum().item()) if mask is not None else int(ids.numel())
            t = time.perf_counter()
            ids_d = ids.to(device, non_blocking=(device.type == "cuda"))
            mask_d = mask.to(device, non_blocking=(device.type == "cuda")) if mask is not None else None
            _ = forward_fn(ids_d, mask_d)
            if device.type == "cuda":
                torch.cuda.synchronize()
            fwd_p += time.perf_counter() - t
        tp.join()
        total_p = time.perf_counter() - t0
        sampler.stop()
        out_rows.append({
            "label": f"hf_t{n_threads}_pipelined",
            "mode": "pipelined",
            "tok_s": tok_p,
            "fwd_s": fwd_p,
            "wait_s": wait_p,
            "total_s": total_p,
            "total_tokens": tot_tok_p,
            "e2e_tokens_per_s": tot_tok_p / max(total_p, 1e-9),
            "gpu": sampler.summary(),
        })
        return out_rows

    if mode == "dataloader":
        batches = [windows[i : i + args.chunk] for i in range(0, len(windows), args.chunk)]
        ds = _PrebatchedDataset(batches)
        ctx = mp.get_context("spawn")
        loader = DataLoader(
            ds,
            batch_size=1,
            shuffle=False,
            num_workers=args.dataloader_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=_HFBatchCollate(args.model),
            multiprocessing_context=ctx,
            persistent_workers=True,
        )
        # Warm worker pool once before steady-state measurement
        for ids_w, mask_w in loader:
            _ = forward_fn(
                ids_w.to(device, non_blocking=True),
                mask_w.to(device, non_blocking=True) if mask_w is not None else None,
            )
            break
        if device.type == "cuda":
            torch.cuda.synchronize()
        sampler = NVMLSampler(0.05)
        sampler.start()
        fwd_dl = 0.0
        tot_tok_dl = 0
        t0 = time.perf_counter()
        for ids, mask in loader:
            tot_tok_dl += int(mask.sum().item()) if mask is not None else int(ids.numel())
            t = time.perf_counter()
            ids_d = ids.to(device, non_blocking=(device.type == "cuda"))
            mask_d = mask.to(device, non_blocking=(device.type == "cuda")) if mask is not None else None
            _ = forward_fn(ids_d, mask_d)
            if device.type == "cuda":
                torch.cuda.synchronize()
            fwd_dl += time.perf_counter() - t
        total_dl = time.perf_counter() - t0
        sampler.stop()
        del loader
        gc.collect()
        return [{
            "label": f"dataloader_w{args.dataloader_workers}",
            "mode": "dataloader",
            "tok_s": max(0.0, total_dl - fwd_dl),
            "fwd_s": fwd_dl,
            "wait_s": max(0.0, total_dl - fwd_dl),
            "total_s": total_dl,
            "total_tokens": tot_tok_dl,
            "e2e_tokens_per_s": tot_tok_dl / max(total_dl, 1e-9),
            "gpu": sampler.summary(),
        }]

    # DNAtok v2 GPU-resident device path
    dnatok = DNATok.from_tokenizer(hf_tok)
    for _ in range(3):
        ids_w, mask_w = dnatok.encode_batch_to_device(windows[: args.chunk], device=device)
        _ = forward_fn(ids_w, mask_w)
    if device.type == "cuda":
        torch.cuda.synchronize()

    sampler = NVMLSampler(0.05)
    sampler.start()
    tok_dn = 0.0
    fwd_dn = 0.0
    tot_tok_dn = 0
    t0 = time.perf_counter()
    for i in range(0, len(windows), args.chunk):
        b = windows[i : i + args.chunk]
        t = time.perf_counter()
        ids_d, mask_d = dnatok.encode_batch_to_device(b, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tok_dn += time.perf_counter() - t
        tot_tok_dn += int(mask_d.sum().item())
        t = time.perf_counter()
        _ = forward_fn(ids_d, mask_d)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fwd_dn += time.perf_counter() - t
    total_dn = time.perf_counter() - t0
    sampler.stop()
    return [{
        "label": "dnatok_v2_device",
        "mode": "gpu_resident",
        "tok_s": tok_dn,
        "fwd_s": fwd_dn,
        "wait_s": 0.0,
        "total_s": total_dn,
        "total_tokens": tot_tok_dn,
        "e2e_tokens_per_s": tot_tok_dn / max(total_dn, 1e-9),
        "gpu": sampler.summary(),
    }]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chrom", default="chr21")
    ap.add_argument("--n-sequences", type=int, default=5_000)
    ap.add_argument("--window-bp", type=int, default=4_096)
    ap.add_argument("--stride-bp", type=int, default=4_000)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--model", default="InstaDeepAI/NTv3_8M_pre")
    ap.add_argument("--hf-threads", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--dataloader-workers", type=int, default=4)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "case_04_sustained_throughput",
    )
    ap.add_argument("--internal-worker", choices=["hf", "dataloader", "dnatok"], default=None)
    ap.add_argument("--internal-threads", type=int, default=1)
    ap.add_argument("--internal-out", type=Path, default=None)
    args = ap.parse_args()

    from _data.download import load_chrom_sequence

    seq = load_chrom_sequence(args.chrom)
    L = len(seq)
    windows: list[str] = []
    pos = 0
    while pos + args.window_bp <= L and len(windows) < args.n_sequences:
        win = seq[pos : pos + args.window_bp]
        if (win.count("N") + win.count("n")) / args.window_bp <= 0.5:
            windows.append(win)
        pos += args.stride_bp

    if args.internal_worker is not None:
        rows = _run_worker(args, windows, args.internal_worker, args.internal_threads)
        with open(args.internal_out, "w") as f:
            json.dump(rows, f)
        return 0

    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = args.out_dir / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    log_handle = open(run_dir / "log.txt", "w")

    def log(msg: str) -> None:
        print(msg)
        log_handle.write(msg + "\n")
        log_handle.flush()

    total_bp = len(windows) * args.window_bp
    log(f"\n=== Case 04: Sustained throughput on {args.model} ({len(windows):,} × {args.window_bp} bp = {total_bp/1e6:.2f} Mbp) ===")

    def invoke_sub(worker: str, threads: int) -> list[dict]:
        tmp_json = run_dir / f"_sub_{worker}_t{threads}.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--chrom", args.chrom,
            "--n-sequences", str(args.n_sequences),
            "--window-bp", str(args.window_bp),
            "--stride-bp", str(args.stride_bp),
            "--chunk", str(args.chunk),
            "--model", args.model,
            "--dataloader-workers", str(args.dataloader_workers),
            "--internal-worker", worker,
            "--internal-threads", str(threads),
            "--internal-out", str(tmp_json),
        ]
        subprocess.run(cmd, check=True)
        with open(tmp_json) as f:
            return json.load(f)

    results: list[dict] = []
    for nt in args.hf_threads:
        log(f"  Isolated subprocess hf_t{nt} (sequential + pipelined) ...")
        rows = invoke_sub("hf", nt)
        results.extend(rows)
        for r in rows:
            log(f"    {r['label']}: total={r['total_s']:.3f}s tok={r['tok_s']:.3f}s fwd={r['fwd_s']:.3f}s")

    log(f"  Isolated subprocess PyTorch DataLoader(num_workers={args.dataloader_workers}) ...")
    dl_rows = invoke_sub("dataloader", 1)
    results.extend(dl_rows)
    for r in dl_rows:
        log(f"    {r['label']}: total={r['total_s']:.3f}s fwd={r['fwd_s']:.3f}s")

    log("  Isolated subprocess DNAtok v2 GPU-resident ...")
    dn_rows = invoke_sub("dnatok", 1)
    results.extend(dn_rows)
    for r in dn_rows:
        log(f"    {r['label']}: total={r['total_s']:.3f}s tok={r['tok_s']:.3f}s fwd={r['fwd_s']:.3f}s")

    res = {
        "case_study": "04_sustained_throughput",
        "model": args.model,
        "chrom": args.chrom,
        "n_sequences": len(windows),
        "window_bp": args.window_bp,
        "total_bp": total_bp,
        "chunk": args.chunk,
        "dataloader_workers": args.dataloader_workers,
        "results": results,
    }
    with open(run_dir / "results.json", "w") as f:
        json.dump(res, f, indent=2)
    log(f"\n  Results: {run_dir / 'results.json'}")
    log_handle.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
