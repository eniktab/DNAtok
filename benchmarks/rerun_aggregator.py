#!/usr/bin/env python3
"""Aggregate RR1-RR7 outputs into per-figure data CSVs.

After rerun_h200_critical_path.sh (and optional A100/GB10 runs) finish,
this script walks the rerun output directory and produces one CSV per
main-text figure panel:

  figure1_panel_b_gpu_util.csv     <- RR1 GPU util traces (per model)
  figure1_panel_c_bubble.csv        <- RR1 speedup vs util gain
  figure1_panel_d_pretok.csv        <- RR2 pre-tok throughput per family
  figure2_panel_a_through_d.csv     <- RR1 sustained timing breakdown
  figure2_panel_e_envelope.csv      <- RR1 max-batch envelope scatter
  figure3_panel_b_identity_matrix.csv <- RR4a 56-cell identity grid
  figure3_panel_b_angles.csv        <- 11-angle match-rate bars (static)
  figure3_panel_c_seqlen.csv        <- RR4b speedup vs seqlen curve
  figure3_panel_d_warmup.csv        <- RR4c warmup curve
  figure3_panel_e_breadth.csv       <- RR4c breadth-focus scatter
  figure4_panels.csv                <- RR3 case-study breakdowns
  figure5_panel_a_platforms.csv     <- RR5 cross-platform headlines
  figure5_panel_b_v1_ablation.csv   <- RR6 ablation contributions
  figure5_panel_c_k_sweep.csv       <- RR7 K-sweep

Each CSV has a `source_file` column pointing back to the raw JSON so
provenance is trivially auditable when we write the Methods section.

This is a *write-only* aggregator: it never mutates inputs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def load_json(p: Path) -> dict[str, Any]:
    with p.open() as fh:
        return json.load(fh)


def find_all(root: Path, glob: str) -> list[Path]:
    return sorted(root.rglob(glob))


def aggregate_rr1_sustained(in_dir: Path, out_dir: Path) -> None:
    """Pipeline 04 sustained throughput → Fig 1b, 1c, 2a-d, 2e."""
    # Look for results from h200_final_all.sh's bio_examples/04 outputs
    sustained_files = find_all(in_dir, "*sustained*.json") + \
                      find_all(in_dir, "*max_batch*.json") + \
                      find_all(in_dir, "04_*/results*.json")

    fig1b_rows = []  # GPU util
    fig1c_rows = []  # bubble: speedup vs util gain
    fig2_rows = []   # timing breakdown
    fig2e_rows = []  # max-batch envelope

    for f in sustained_files:
        try:
            d = load_json(f)
        except Exception as e:
            print(f"  WARN: skipping {f}: {e}")
            continue

        model = d.get("model") or d.get("model_id") or f.stem
        window_bp = d.get("window_bp") or d.get("window")
        batch_size = d.get("batch_size")

        for variant in ("hf", "dnatok"):
            stats = d.get(variant) or d.get(f"{variant}_stats")
            if not stats:
                continue
            gpu_util_mean = stats.get("gpu_util_mean")
            wall_time = stats.get("wall_time_s") or stats.get("total_s")
            tok_time = stats.get("tok_time_s")
            fwd_time = stats.get("fwd_time_s")

            fig1b_rows.append({
                "model": model, "variant": variant,
                "gpu_util_mean": gpu_util_mean,
                "source_file": str(f),
            })
            fig2_rows.append({
                "model": model, "variant": variant,
                "window_bp": window_bp, "batch_size": batch_size,
                "wall_time_s": wall_time,
                "tok_time_s": tok_time, "fwd_time_s": fwd_time,
                "source_file": str(f),
            })

        # Speedup-vs-util-gain bubble entry
        hf = d.get("hf") or {}
        dt = d.get("dnatok") or {}
        if hf and dt and hf.get("wall_time_s") and dt.get("wall_time_s"):
            speedup = hf["wall_time_s"] / dt["wall_time_s"]
            util_gain = (dt.get("gpu_util_mean", 0) or 0) - (hf.get("gpu_util_mean", 0) or 0)
            fig1c_rows.append({
                "model": model, "window_bp": window_bp, "batch_size": batch_size,
                "speedup": speedup, "util_gain_pp": util_gain,
                "source_file": str(f),
            })
            fig2e_rows.append({
                "model": model, "window_bp": window_bp, "batch_size": batch_size,
                "speedup": speedup, "dnatok_gpu_util_mean": dt.get("gpu_util_mean"),
                "source_file": str(f),
            })

    write_csv(out_dir / "figure1_panel_b_gpu_util.csv", fig1b_rows)
    write_csv(out_dir / "figure1_panel_c_bubble.csv", fig1c_rows)
    write_csv(out_dir / "figure2_panel_a_through_d.csv", fig2_rows)
    write_csv(out_dir / "figure2_panel_e_envelope.csv", fig2e_rows)


def aggregate_rr2_pretok(in_dir: Path, out_dir: Path) -> None:
    """Pipeline 05 → Fig 1d."""
    pretok_files = find_all(in_dir, "*pretokenize*.json") + \
                   find_all(in_dir, "05_*/*.json")
    rows = []
    for f in pretok_files:
        try:
            d = load_json(f)
        except Exception:
            continue
        for model in d.get("models", []):
            rows.append({
                "model": model.get("model_id"),
                "throughput_mbps_hf": model.get("hf", {}).get("mbp_per_s"),
                "throughput_mbps_dnatok": model.get("dnatok", {}).get("mbp_per_s"),
                "speedup": model.get("speedup"),
                "source_file": str(f),
            })
    write_csv(out_dir / "figure1_panel_d_pretok.csv", rows)


def aggregate_rr3_biology(in_dir: Path, out_dir: Path) -> None:
    """Bio Pipelines → Fig 4a, 4b, 4c, 4d."""
    rows = []
    for stem, pattern in [
        ("ntv3_chr21", "02_*/*.json"),
        ("evo2_clinvar", "RR3_evo2_clinvar/*.json"),
        ("dnabert2_ctcf", "03_*/*.json"),
    ]:
        for f in find_all(in_dir, pattern):
            try:
                d = load_json(f)
            except Exception:
                continue
            hf = d.get("hf") or {}
            dt = d.get("dnatok") or {}
            rows.append({
                "case_study": stem,
                "tok_time_hf_s": hf.get("tok_time_s"),
                "fwd_time_hf_s": hf.get("fwd_time_s"),
                "tok_time_dnatok_s": dt.get("tok_time_s"),
                "fwd_time_dnatok_s": dt.get("fwd_time_s"),
                "speedup_tok": (hf.get("tok_time_s") or 0) / (dt.get("tok_time_s") or 1),
                "speedup_total": ((hf.get("tok_time_s", 0) or 0) + (hf.get("fwd_time_s", 0) or 0)) /
                                 max(1e-9, (dt.get("tok_time_s", 0) or 0) + (dt.get("fwd_time_s", 0) or 0)),
                "source_file": str(f),
            })
    write_csv(out_dir / "figure4_panels.csv", rows)


def aggregate_rr4_bpe(in_dir: Path, out_dir: Path) -> None:
    """BPE identity + curves → Fig 3b, 3c, 3d, 3e."""
    # Identity matrix
    identity_rows = []
    for f in find_all(in_dir, "RR4a_identity/*.json"):
        try:
            d = load_json(f)
        except Exception:
            continue
        for cell in d.get("cells", []):
            identity_rows.append({
                "model": cell.get("model"),
                "chromosome": cell.get("chromosome"),
                "window_bp": cell.get("window_bp"),
                "n_sequences": cell.get("n_sequences"),
                "match_count": cell.get("match_count"),
                "identity_rate": cell.get("identity_rate"),
                "source_file": str(f),
            })
    write_csv(out_dir / "figure3_panel_b_identity_matrix.csv", identity_rows)

    # Seqlen curve
    seqlen_rows = []
    for f in find_all(in_dir, "RR4b_speedup_curve/*.json"):
        try:
            d = load_json(f)
        except Exception:
            continue
        for pt in d.get("points", []):
            seqlen_rows.append({
                "model": pt.get("model"),
                "seqlen_bp": pt.get("seqlen_bp"),
                "speedup": pt.get("speedup"),
                "source_file": str(f),
            })
    write_csv(out_dir / "figure3_panel_c_seqlen.csv", seqlen_rows)

    # Warmup curve + breadth-focus
    warmup_rows = []
    breadth_rows = []
    for f in find_all(in_dir, "RR4c_warmup/*.json"):
        try:
            d = load_json(f)
        except Exception:
            continue
        for pt in d.get("warmup_curve", []):
            warmup_rows.append({
                "model": pt.get("model"),
                "warmup_mbp": pt.get("warmup_mbp"),
                "speedup": pt.get("speedup"),
                "source_file": str(f),
            })
        for pt in d.get("breadth_focus", []):
            breadth_rows.append({
                "model": pt.get("model"),
                "warmup_policy": pt.get("warmup_policy"),
                "speedup_warmup_chrom": pt.get("speedup_warmup_chrom"),
                "speedup_held_out_chrom": pt.get("speedup_held_out_chrom"),
                "source_file": str(f),
            })
    write_csv(out_dir / "figure3_panel_d_warmup.csv", warmup_rows)
    write_csv(out_dir / "figure3_panel_e_breadth.csv", breadth_rows)

    # Static 11-angle bars (from existing experiments/bpe_acceleration/results/)
    angles_root = Path(__file__).resolve().parents[1] / "experiments" / "bpe_acceleration" / "results"
    angle_rows = []
    if angles_root.exists():
        for f in sorted(angles_root.glob("angle*.json")):
            try:
                d = load_json(f)
            except Exception:
                continue
            angle_rows.append({
                "angle_name": f.stem,
                "match_rate": d.get("match_rate") or d.get("identity_rate"),
                "speedup": d.get("speedup"),
                "verdict": d.get("verdict"),
                "source_file": str(f),
            })
    write_csv(out_dir / "figure3_panel_b_angles.csv", angle_rows)


def aggregate_rr5_cross_platform(in_dir: Path, out_dir: Path) -> None:
    """Headlines on H200/A100/GB10 → Fig 5a."""
    rows = []
    for platform in ("h200", "a100", "gb10"):
        for f in find_all(in_dir.parent, f"*{platform}*headlines*.json"):
            try:
                d = load_json(f)
            except Exception:
                continue
            for entry in d.get("entries", []):
                rows.append({
                    "platform": platform,
                    "configuration": entry.get("configuration"),
                    "speedup": entry.get("speedup"),
                    "source_file": str(f),
                })
    write_csv(out_dir / "figure5_panel_a_platforms.csv", rows)


def aggregate_rr6_ablation(in_dir: Path, out_dir: Path) -> None:
    """V1 ablation → Fig 5b."""
    rows = []
    for f in find_all(in_dir, "*v1_stack*.json") + find_all(in_dir, "RR6_v1_ablation/*.json"):
        try:
            d = load_json(f)
        except Exception:
            continue
        for entry in d.get("ablation_entries", []):
            rows.append({
                "stack_level": entry.get("stack_level"),
                "component_added": entry.get("component_added"),
                "wall_time_s": entry.get("wall_time_s"),
                "speedup_vs_baseline": entry.get("speedup_vs_baseline"),
                "source_file": str(f),
            })
    write_csv(out_dir / "figure5_panel_b_v1_ablation.csv", rows)


def aggregate_rr7_k_sweep(in_dir: Path, out_dir: Path) -> None:
    """K-sweep → Fig 5c."""
    rows = []
    # The k-sweep runner writes its own summary CSV — just promote it
    for f in find_all(in_dir, "RR7_k_sweep/k_sweep_summary.csv"):
        with f.open() as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                r["source_file"] = str(f)
                rows.append(r)
    write_csv(out_dir / "figure5_panel_c_k_sweep.csv", rows)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        print(f"  (empty) {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {len(rows):4d} rows → {path.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="rerun output dir (e.g. results_hpc/h200_rerun_*)")
    ap.add_argument("--figure-data", required=True, help="output dir for figure-data CSVs")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.figure_data)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[aggregator] in={in_dir}")
    print(f"[aggregator] out={out_dir}")

    aggregate_rr1_sustained(in_dir, out_dir)
    aggregate_rr2_pretok(in_dir, out_dir)
    aggregate_rr3_biology(in_dir, out_dir)
    aggregate_rr4_bpe(in_dir, out_dir)
    aggregate_rr5_cross_platform(in_dir, out_dir)
    aggregate_rr6_ablation(in_dir, out_dir)
    aggregate_rr7_k_sweep(in_dir, out_dir)

    print(f"\n[aggregator] done. Figure data in {out_dir}")
    print("Next step: render figures with benchmarks/make_publication_figures.py "
          "--figure-data " + str(out_dir))


if __name__ == "__main__":
    main()
