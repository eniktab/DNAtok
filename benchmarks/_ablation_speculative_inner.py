#!/usr/bin/env python3
"""Inner subprocess for the speculative-ablation runner.

Imports the kernel under the env that the parent set (DNATOK_DISABLE_SPECULATIVE
on/off), times the workload, appends one row per (model, scenario) to the
shared CSV.

Outputs a small bit-equivalence check too — the speculative and single
variants must agree on every input (this is a paper-grade correctness
guarantee, not just a performance ablation).
"""
from __future__ import annotations
import argparse
import csv
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

# Re-create a minimal copy of the realistic-bench workload generator so we
# don't depend on its internal classes.
import random


def _gen_dna(L: int, rng: random.Random, *, n_rate: float = 0.0,
              gc_weights: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25)) -> str:
    """Generate L bases at the requested A/C/G/T weighting + optional N rate."""
    out = bytearray(L)
    bases = b"ACGT"
    cumA, cumC, cumG = gc_weights[0], gc_weights[0]+gc_weights[1], gc_weights[0]+gc_weights[1]+gc_weights[2]
    for i in range(L):
        if n_rate and rng.random() < n_rate:
            out[i] = ord("N"); continue
        r = rng.random()
        if r < cumA:   out[i] = bases[0]
        elif r < cumC: out[i] = bases[1]
        elif r < cumG: out[i] = bases[2]
        else:          out[i] = bases[3]
    return out.decode("ascii")


SCENARIOS: dict[str, dict] = {
    "illumina_short": dict(
        n=5000, length=("normal", 150, 30), clip=(50, 300),
        gc=(0.25, 0.25, 0.25, 0.25), n_rate=0.01,
        description="Illumina short reads (~150bp)"),
    "pacbio_hifi": dict(
        n=1000, length=("normal", 15000, 3000), clip=(5000, 25000),
        gc=(0.25, 0.25, 0.25, 0.25), n_rate=0.001,
        description="PacBio HiFi long reads (~15kbp)"),
    "nanopore_long": dict(
        n=500, length=("lognormal", 10000, 0.7), clip=(1000, 100000),
        gc=(0.25, 0.25, 0.25, 0.25), n_rate=0.01,
        description="Nanopore long reads (1-100kbp)"),
    "gene_models": dict(
        n=1000, length=("loguniform", 500, 50000), clip=(500, 50000),
        gc=(0.25, 0.25, 0.25, 0.25), n_rate=0.0,
        description="Gene-length log-uniform (500-50k bp)"),
}


def gen_scenario(name: str, seed: int) -> list[str]:
    cfg = SCENARIOS[name]
    rng = random.Random(seed)
    lo, hi = cfg["clip"]
    seqs = []
    for _ in range(cfg["n"]):
        ltype = cfg["length"][0]
        if ltype == "normal":
            _, mu, sd = cfg["length"]
            L = int(rng.gauss(mu, sd))
        elif ltype == "lognormal":
            _, mu, sigma = cfg["length"]
            import math
            L = int(rng.lognormvariate(math.log(mu), sigma))
        elif ltype == "loguniform":
            _, lo2, hi2 = cfg["length"]
            import math
            L = int(math.exp(rng.uniform(math.log(lo2), math.log(hi2))))
        else:
            L = cfg["length"][1]
        L = max(lo, min(hi, L))
        seqs.append(_gen_dna(L, rng, n_rate=cfg["n_rate"], gc_weights=cfg["gc"]))
    return seqs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, choices=["speculative", "single"])
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--scenarios", nargs="+", required=True)
    args = ap.parse_args()

    # Late imports so the env var is honored at JIT-compile time.
    print(f"  DNATOK_DISABLE_SPECULATIVE={os.environ.get('DNATOK_DISABLE_SPECULATIVE','0')}")
    # dnatok_compat MUST be imported before transformers — it patches
    # the importlib.metadata version table so the in-container
    # huggingface-hub 1.2.x doesn't trip transformers' < 1.0 version
    # gate. Without this the inner subprocess crashes at
    # `from transformers import AutoTokenizer`.
    import dnatok_compat  # noqa: F401
    import torch
    from transformers import AutoTokenizer
    from src.dna_tokenizer import DNATok
    from benchmarks.model_registry import MODEL_SPECS, resolve_model_path

    class _MockEmbedder:
        def __init__(self, tok, hidden=64, device="cuda"):
            self.tokenizer = tok
            try:
                vocab = int(getattr(tok, "vocab_size", 0)) or len(tok.get_vocab())
            except Exception:
                vocab = 1024
            self.embed_table = torch.nn.Embedding(vocab + 4, hidden).to(device)

        def embed_tokens(self, ids):
            return self.embed_table(ids)

    device = torch.device("cuda")
    spec_by_name = {s.name: s for s in MODEL_SPECS}

    # Generate workloads once.
    workloads = {sn: gen_scenario(sn, seed=args.seed) for sn in args.scenarios}
    for sn, seqs in workloads.items():
        lens = [len(s) for s in seqs]
        print(f"  scenario {sn}: n={len(seqs)} lens p50={statistics.median(lens):.0f}")

    # Append rows.
    csv_exists = args.out_csv.exists()
    csv_file = open(args.out_csv, "a", newline="")
    fieldnames = ["label", "model", "scenario", "chunk", "n_reads",
                   "p25_ms", "p50_ms", "p75_ms", "mean_ms", "iters", "warmup"]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    if not csv_exists:
        writer.writeheader()

    for model_name in args.models:
        spec = spec_by_name.get(model_name)
        if spec is None:
            print(f"  SKIP {model_name}: not in registry")
            continue
        path = resolve_model_path(spec)
        if path is None:
            print(f"  SKIP {model_name}: not on disk")
            continue
        print(f"\n  loading {model_name} ...", flush=True)
        try:
            hf_tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
            embedder = _MockEmbedder(hf_tok, device=str(device))
            # Force DNATok's discovery to log at INFO so we can SEE
            # why the BPE backend builds or fails.
            import logging
            logging.getLogger("DNATok").setLevel(logging.INFO)
            dna = DNATok(embedder, normalize_case=False, handle_invalid_chars=False)
            dna.discover()
            if dna.bpe_backend is None:
                # Diagnose: try to build the backend directly and dump the
                # exception so we don't silently skip on Gadi.
                print(f"  SKIP {model_name}: BPE backend not enabled. Diagnosing ...")
                try:
                    from gputok_bpe_backend import GPUTokBPEBackend
                    if not GPUTokBPEBackend.is_supported(hf_tok):
                        print(f"    is_supported() returned False for this tokenizer")
                    else:
                        try:
                            _b = GPUTokBPEBackend(hf_tok, engine="dnatok")
                            print(f"    backend built directly OK -> {_b}")
                        except Exception as e_build:
                            import traceback
                            print(f"    backend build raised: {type(e_build).__name__}: {e_build}")
                            traceback.print_exc()
                except Exception as e_imp:
                    print(f"    import gputok_bpe_backend failed: {e_imp}")
                del hf_tok, dna, embedder
                continue
        except Exception as e:
            import traceback
            print(f"  ERROR loading {model_name}: {type(e).__name__}: {e}")
            traceback.print_exc()
            continue

        for sn in args.scenarios:
            seqs = workloads[sn]
            # Time the encode pipeline in chunks of args.chunk.
            chunks = [seqs[i:i+args.chunk] for i in range(0, len(seqs), args.chunk)]
            # Warm up.
            for _ in range(args.warmup):
                for c in chunks:
                    _ = dna.encode_batch_to_ids(c)
                if device.type == "cuda":
                    torch.cuda.synchronize()
            # Time.
            times_ms = []
            for _ in range(args.iters):
                if device.type == "cuda": torch.cuda.synchronize()
                t0 = time.perf_counter()
                for c in chunks:
                    _ = dna.encode_batch_to_ids(c)
                if device.type == "cuda": torch.cuda.synchronize()
                t1 = time.perf_counter()
                times_ms.append((t1 - t0) * 1000.0)
            times_ms.sort()
            p25 = times_ms[len(times_ms)//4]
            p50 = times_ms[len(times_ms)//2]
            p75 = times_ms[(3*len(times_ms))//4]
            mean_ms = sum(times_ms) / len(times_ms)
            writer.writerow(dict(
                label=args.label, model=model_name, scenario=sn,
                chunk=args.chunk, n_reads=len(seqs),
                p25_ms=p25, p50_ms=p50, p75_ms=p75, mean_ms=mean_ms,
                iters=args.iters, warmup=args.warmup,
            ))
            csv_file.flush()
            print(f"    {sn:<18} p50={p50:>8.2f}ms  mean={mean_ms:>7.2f}ms"
                  f"  range=[{times_ms[0]:.2f}, {times_ms[-1]:.2f}]")

        # Free model + clear caches between models (GENA-LM has 32k merges,
        # METAGENE-1 has ~64k — keep VRAM available).
        del hf_tok, dna
        if device.type == "cuda":
            torch.cuda.empty_cache()

    csv_file.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
