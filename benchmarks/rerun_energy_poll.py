#!/usr/bin/env python3
"""RR-ENERGY: GPU power-draw polling for selected benchmark cells.

Re-runs 6 representative (model × window × batch) cells with
nvidia-smi power.draw polled at 100ms cadence. Reports mean power
(Watts), peak power, total energy (Joules), and tokens-per-Watt-second.

This is for the paper's energy-efficiency claim: "DNAtok delivers X×
better Mbp/Watt-second than HF Rust BPE".
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import dnatok_compat  # noqa: F401, E402


# Six representative cells (mix of byte-level, k-mer, BPE, char-level)
CELLS = [
    ("InstaDeepAI/NTv3_8M_pre", 4096, 256, "NTv3 byte"),
    ("LongSafari/hyenadna-tiny-1k-seqlen-hf", 1024, 1024, "HyenaDNA char"),
    ("InstaDeepAI/nucleotide-transformer-v2-50m-multi-species", 1024, 256, "NTv2 kmer"),
    ("zhihan1996/DNABERT-2-117M", 4096, 256, "DNABERT-2 BPE"),
    ("AIRI-Institute/gena-lm-bert-base-t2t", 4096, 64, "GENA-LM BPE"),
    ("arcinstitute/evo2_1b_base", 8192, 8, "Evo2-1B byte"),
]


class PowerPoller(threading.Thread):
    """Background thread polling nvidia-smi power.draw."""
    def __init__(self, interval=0.1):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples = []  # list of (timestamp, power_watts)
        self._stop_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            try:
                r = subprocess.run(
                    ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2,
                )
                if r.returncode == 0 and r.stdout:
                    val = float(r.stdout.strip().split("\n")[0])
                    self.samples.append((time.time(), val))
            except Exception:
                pass
            time.sleep(self.interval)

    def stop(self):
        self._stop_event.set()


def load_chrom():
    p = ROOT / "bio_examples" / "_data" / "chr21.fa"
    parts = []
    with p.open() as f:
        for line in f:
            if not line.startswith(">"):
                parts.append(line.strip())
    return "".join(parts).upper()


def bench_one_cell(chrom: str, model_id: str, window_bp: int, batch: int, model_label: str):
    """Run one HF + one DNAtok pass with power polling for each."""
    rng = random.Random(11)
    upper = max(1, len(chrom) - window_bp - 1)
    n = max(batch * 4, 64)  # at least 4 batches of work
    seqs = [chrom[rng.randrange(0, upper):][:window_bp] for _ in range(n)]
    bp_total = sum(len(s) for s in seqs)

    out = {"model": model_id, "label": model_label, "window_bp": window_bp,
           "batch": batch, "n_seqs": n}

    # --- HF (Evo2 needs the byte-level fallback adapter; everything else
    # loads via AutoTokenizer with trust_remote_code).
    if "evo2" in model_id.lower():
        from benchmarks.tokenizer_adapters import load_hf_tokenizer
        tok = load_hf_tokenizer(model_id)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    poller = PowerPoller()
    poller.start()
    t0 = time.perf_counter()
    _ = tok(seqs, add_special_tokens=False)["input_ids"]
    t_hf = time.perf_counter() - t0
    poller.stop()
    poller.join(timeout=2)
    powers = [w for _t, w in poller.samples]
    energy_hf = (sum(powers) / len(powers) * t_hf) if powers else 0.0
    out["hf_time_s"] = round(t_hf, 4)
    out["hf_mean_power_W"] = round(sum(powers) / len(powers), 2) if powers else None
    out["hf_peak_power_W"] = round(max(powers), 2) if powers else None
    out["hf_energy_J"] = round(energy_hf, 2)
    out["hf_mbp_per_J"] = round((bp_total / 1e6) / energy_hf, 6) if energy_hf > 0 else None

    # --- DNAtok (via dna_tokenizer fast paths; for BPE this includes CachedLMM)
    try:
        from dna_tokenizer import DNATok
        class Shim:
            def __init__(self, t): self.tokenizer = t
            def embed_tokens(self, ids): return None
        emb = Shim(tok)
        dnatok = DNATok(emb, normalize_case=False, handle_invalid_chars=False)
        dnatok.discover()
        # encode_batch_to_ids on a batch
        poller = PowerPoller()
        poller.start()
        t0 = time.perf_counter()
        for i in range(0, n, batch):
            _ = dnatok.encode_batch_to_ids(seqs[i:i + batch])
        t_dn = time.perf_counter() - t0
        poller.stop()
        poller.join(timeout=2)
        powers = [w for _t, w in poller.samples]
        energy_dn = (sum(powers) / len(powers) * t_dn) if powers else 0.0
        out["dnatok_time_s"] = round(t_dn, 4)
        out["dnatok_mean_power_W"] = round(sum(powers) / len(powers), 2) if powers else None
        out["dnatok_peak_power_W"] = round(max(powers), 2) if powers else None
        out["dnatok_energy_J"] = round(energy_dn, 2)
        out["dnatok_mbp_per_J"] = round((bp_total / 1e6) / energy_dn, 6) if energy_dn > 0 else None
        if energy_hf > 0 and energy_dn > 0:
            out["energy_efficiency_ratio"] = round(energy_hf / energy_dn, 3)
    except Exception as e:
        out["dnatok_error"] = str(e)

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading chr21 ...", flush=True)
    chrom = load_chrom()

    results = []
    for model_id, win, batch, label in CELLS:
        print(f"\n=== {label}: {model_id}  win={win}  batch={batch} ===", flush=True)
        try:
            r = bench_one_cell(chrom, model_id, win, batch, label)
            print(json.dumps(r, indent=2), flush=True)
            results.append(r)
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
            results.append({"model": model_id, "label": label, "window_bp": win,
                             "batch": batch, "error": str(e)})

    out_json = args.out_dir / "energy_poll.json"
    out_json.write_text(json.dumps({"cells": results}, indent=2))
    out_csv = args.out_dir / "energy_poll.csv"
    keys = sorted({k for r in results for k in r.keys()})
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"\nWrote {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()
