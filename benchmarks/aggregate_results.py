#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from benchmarks.utils import ensure_dir


def load_json(path: Path) -> Optional[dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def format_sci(value: Optional[float]) -> str:
    if value is None or math.isnan(value):
        return "--"
    if value == 0:
        return "0"
    mantissa, exp = f"{value:.2e}".split("e")
    exp = int(exp)
    return f"{mantissa}\\times 10^{{{exp}}}"


def format_speedup(value: Optional[float]) -> str:
    if value is None or math.isnan(value):
        return "--"
    if value >= 10:
        fmt = f"{value:.0f}"
    elif value >= 1:
        fmt = f"{value:.1f}"
    else:
        fmt = f"{value:.2f}"
    return f"${fmt}\\times$"


PHASE_TO_METRIC = {
    "encode": "encode_tok_s",
    "h2d": "h2d_tok_s",
    "e2e": "end2end_tok_s",
}


def _extract_system_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    if not metadata:
        return {}
    gpu_meta = metadata.get("gpu", {}) or {}
    return {
        "system_device": metadata.get("device"),
        "system_device_name": metadata.get("device_name"),
        "system_cuda_version": metadata.get("cuda_version"),
        "system_driver_version": metadata.get("driver_version"),
        "system_cudnn_version": metadata.get("cudnn_version"),
        "system_python": metadata.get("python"),
        "system_torch": metadata.get("torch"),
        "system_gpu_name": gpu_meta.get("name"),
        "system_gpu_memory": gpu_meta.get("total_memory"),
        "system_gpu_mp": gpu_meta.get("multi_processor_count"),
        "system_gpu_compute": gpu_meta.get("compute_capability"),
        "system_cpu_count": metadata.get("cpu_count"),
        "git_commit": metadata.get("git_commit"),
    }


def _attach_metric_summary(row: dict[str, Any], metrics: dict[str, Any]) -> None:
    lat = metrics.get("latency_s", {}) or {}
    row["latency_mean"] = lat.get("mean")
    row["latency_std"] = lat.get("std")
    row["latency_min"] = lat.get("min")
    row["latency_max"] = lat.get("max")
    gpu = metrics.get("gpu", {}) or {}
    row["gpu_util_avg"] = gpu.get("gpu_util_avg")
    row["gpu_util_peak"] = gpu.get("gpu_util_peak")
    row["gpu_mem_used_peak"] = gpu.get("mem_used_peak")
    row["gpu_peak_allocated"] = gpu.get("peak_allocated")
    row["gpu_peak_reserved"] = gpu.get("peak_reserved")
    cpu = metrics.get("cpu", {}) or {}
    row["cpu_percent_avg"] = cpu.get("cpu_percent_avg")
    row["cpu_percent_peak"] = cpu.get("cpu_percent_peak")
    row["cpu_rss_peak"] = cpu.get("rss_peak")
    row["tokens_per_sec"] = metrics.get("tokens_per_sec")
    row["seqs_per_sec"] = metrics.get("seqs_per_sec")
    summary = metrics.get("tokens_per_sec_summary", {}) or {}
    row["tokens_per_sec_mean"] = summary.get("mean")
    row["tokens_per_sec_std"] = summary.get("std")


def normalize_config_name(config: dict[str, Any]) -> str:
    name = config.get("name") or ""
    if name == "batch_sweep":
        return f"batch_sweep_{config.get('batch_size')}"
    if name == "length_sweep":
        return f"length_sweep_{config.get('seq_len')}"
    return str(name)


def build_plot_tables(micro: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summary_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []
    if not micro:
        return summary_rows, trial_rows

    for entry in micro.get("results", []):
        phase = entry.get("phase")
        metric = PHASE_TO_METRIC.get(phase)
        if metric is None:
            continue
        config = entry.get("config", {})
        config_name = normalize_config_name(config)
        method = entry.get("method")
        metrics = entry.get("metrics", {})
        summary = metrics.get("tokens_per_sec_summary", {}) or {}
        mean = summary.get("mean") or metrics.get("tokens_per_sec")
        std = summary.get("std")
        summary_rows.append(
            {
                "config_name": config_name,
                "metric": metric,
                "method": method,
                "throughput_mean": mean,
                "throughput_std": std,
            }
        )
        for val in metrics.get("tokens_per_sec_samples", []) or []:
            trial_rows.append(
                {
                    "config_name": config_name,
                    "metric": metric,
                    "method": method,
                    "value": val,
                }
            )

    # Add ablation rows derived from standard E2E runs.
    ablation_map = {
        "dnatok_baseline": "ablation_baseline",
        "dnatok_int32_only": "ablation_int32_only",
        "dnatok_overlap_only": "ablation_overlap_only",
        "dnatok_int32_overlap": "ablation_both",
    }
    ablation_rows = []
    for row in summary_rows:
        if row["config_name"] == "standard" and row["metric"] == "end2end_tok_s":
            cfg = ablation_map.get(row["method"])
            if cfg:
                ablation_rows.append({**row, "config_name": cfg})
    summary_rows.extend(ablation_rows)

    return summary_rows, trial_rows


def _group_from_model(name: Optional[str]) -> str:
    if not name:
        return "Unknown"
    if name.startswith("NTv3"):
        return "NTv3"
    if name.startswith("NTv2"):
        return "NT"
    if name.startswith("NT"):
        return "NT"
    if name.startswith("HyenaDNA"):
        return "Hyena"
    if name.startswith("Evo2"):
        return "Evo1B"
    return name


def build_real_model_tables(real: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_model: list[dict[str, Any]] = []
    grouped: list[dict[str, Any]] = []
    if not real:
        return per_model, grouped

    buckets: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in real.get("results", []):
        if entry.get("suite") != "real_models":
            continue
        phase = entry.get("phase")
        if phase not in (None, "e2e", "encode"):
            continue
        model = entry.get("model")
        family = entry.get("family") or _group_from_model(model)
        scenario = (entry.get("scenario") or {}).get("name")
        method = entry.get("method")
        metrics = entry.get("metrics", {})
        latency = metrics.get("latency_s", {}).get("mean")
        key = (model, scenario)
        if key not in buckets:
            buckets[key] = {"model": model, "scenario": scenario, "family": family}
        if method == "native":
            buckets[key]["baseline_s"] = latency
        else:
            buckets[key]["dnatok_s"] = latency
            buckets[key]["dnatok_enabled"] = entry.get("dnatok_enabled", True)

    for bucket in buckets.values():
        base = bucket.get("baseline_s")
        dnatok = bucket.get("dnatok_s")
        if base is None or dnatok is None:
            continue
        speedup = base / dnatok if dnatok else None
        per_model.append(
            {
                "Model": bucket.get("model"),
                "Family": bucket.get("family"),
                "Scenario": bucket.get("scenario"),
                "Baseline (s)": base,
                "DNATok (s)": dnatok,
                "Speedup": speedup,
                "DNATok Enabled": bucket.get("dnatok_enabled", True),
            }
        )

    # Grouped averages for figures (NT/Hyena/Evo2).
    grouped_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in per_model:
        group = row.get("Family") or _group_from_model(row.get("Model"))
        key = (group, row.get("Scenario"))
        grouped_map.setdefault(key, []).append(row)

    for (group, scenario), rows in grouped_map.items():
        base_vals = [r["Baseline (s)"] for r in rows if r.get("Baseline (s)") is not None]
        dnatok_vals = [r["DNATok (s)"] for r in rows if r.get("DNATok (s)") is not None]
        if not base_vals or not dnatok_vals:
            continue
        base_mean = float(np.mean(base_vals))
        dnatok_mean = float(np.mean(dnatok_vals))
        grouped.append(
            {
                "Model": group,
                "Scenario": scenario,
                "Baseline (s)": base_mean,
                "DNATok (s)": dnatok_mean,
                "Speedup": base_mean / dnatok_mean if dnatok_mean else None,
            }
        )

    return per_model, grouped


def flatten_microbench(micro: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    system_meta = _extract_system_metadata(micro.get("metadata", {}) or {})
    config_meta = micro.get("config", {}) or {}
    for entry in micro.get("results", []):
        cfg = entry.get("config", {}) or {}
        metrics = entry.get("metrics", {}) or {}
        row: dict[str, Any] = {
            "suite": entry.get("suite"),
            "phase": entry.get("phase"),
            "method": entry.get("method"),
            "config_name": cfg.get("name"),
            "batch_size": cfg.get("batch_size"),
            "seq_len": cfg.get("seq_len"),
            "seq_len_tokens": cfg.get("seq_len_tokens", cfg.get("seq_len")),
            "seq_len_chars": cfg.get("seq_len_chars"),
            "emb_batch": cfg.get("emb_batch"),
            "label": entry.get("label"),
            "system_warmup": config_meta.get("warmup"),
            "system_iters": config_meta.get("iters"),
            "system_seed": config_meta.get("seed"),
            "system_embed_dim": config_meta.get("embed_dim"),
            "system_vocab_size": config_meta.get("vocab_size"),
        }
        row.update(system_meta)
        _attach_metric_summary(row, metrics)
        rows.append(row)
    return rows


def flatten_real_models(real: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    system_meta = _extract_system_metadata(real.get("metadata", {}) or {})
    config_meta = real.get("config", {}) or {}
    for entry in real.get("results", []):
        if entry.get("suite") != "real_models":
            continue
        metrics = entry.get("metrics", {}) or {}
        scenario = (entry.get("scenario") or {}) or {}
        dnatok_meta = entry.get("dnatok", {}) or {}
        row: dict[str, Any] = {
            "suite": entry.get("suite"),
            "model": entry.get("model"),
            "model_group": _group_from_model(entry.get("model")),
            "phase": entry.get("phase"),
            "scenario": scenario.get("name"),
            "scenario_batch_size": scenario.get("batch_size"),
            "scenario_seq_len": scenario.get("seq_len"),
            "scenario_seq_len_tokens": scenario.get("seq_len_tokens", scenario.get("seq_len")),
            "scenario_seq_len_chars": scenario.get("seq_len_chars"),
            "scenario_data_prep_s": scenario.get("data_prep_s"),
            "scenario_requested_seq_len": scenario.get("requested_seq_len"),
            "method": entry.get("method"),
            "dnatok_enabled": entry.get("dnatok_enabled"),
            "dnatok_reason": entry.get("dnatok_reason"),
            "dnatok_use_ids_path": dnatok_meta.get("use_ids_path"),
            "dnatok_kmer_k": dnatok_meta.get("kmer_k"),
            "dnatok_padding_side": dnatok_meta.get("padding_side"),
            "dnatok_invalid_handling": dnatok_meta.get("invalid_handling"),
            "batch_size": scenario.get("batch_size"),
            "seq_len": scenario.get("seq_len"),
            "embedder_mode": config_meta.get("embedder_mode"),
            "system_warmup": config_meta.get("warmup"),
            "system_iters": config_meta.get("iters"),
            "system_seed": config_meta.get("seed"),
            "system_embed_dim": config_meta.get("embed_dim"),
            "system_vocab_size": config_meta.get("vocab_size"),
        }
        row.update(system_meta)
        _attach_metric_summary(row, metrics)
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], sep: str) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    lines = [sep.join(keys)]
    for row in rows:
        lines.append(sep.join(str(row.get(k, "")) for k in keys))
    path.write_text("\n".join(lines))


def build_benchmark_table(micro: dict[str, Any], out_path: Path) -> None:
    rows = flatten_microbench(micro)

    def find(config_name: str, phase: str, method: str) -> Optional[dict[str, Any]]:
        for row in rows:
            if row["config_name"] == config_name and row["phase"] == phase and row["method"] == method:
                return row
        return None

    def format_row(config_label: str, cfg_name: str, phase: str, method_label: str, method_key: str, speedup_base: Optional[str]):
        row = find(cfg_name, phase, method_key)
        if not row:
            return None
        mean = row.get("tokens_per_sec_mean") or row.get("tokens_per_sec")
        std = row.get("tokens_per_sec_std")
        throughput = f"${format_sci(mean)}$"
        if std is not None and std > 0:
            throughput = f"${format_sci(mean)} \\pm {format_sci(std)}$"
        speedup = "--"
        if speedup_base:
            base = find(cfg_name, phase, speedup_base)
            if base and base.get("tokens_per_sec_mean"):
                speedup = format_speedup(mean / base["tokens_per_sec_mean"])
        phase_label = "H2D" if phase == "h2d" else ("E2E" if phase == "e2e" else phase.capitalize())
        return f"{config_label} & {method_label} & {phase_label} & {throughput} & {speedup} \\\\"

    config_titles = {
        "standard": "Standard",
        "large_batch": "Large Batch",
        "long_sequence": "Long Sequence",
    }
    config_map = {}
    for name, title in config_titles.items():
        row = next((r for r in rows if r["config_name"] == name and r.get("batch_size")), None)
        if row:
            config_map[name] = f"{title} (B={row['batch_size']}, T={row['seq_len']})"
        else:
            config_map[name] = title

    lines = [
        "\\documentclass[../main.tex]{subfiles}",
        "\\begin{document}",
        "\\begingroup",
        "\\setlength{\\tabcolsep}{2pt}",
        "\\renewcommand{\\arraystretch}{0.95}",
        "\\scriptsize",
        "\\setlength\\LTleft{0pt}",
        "\\setlength\\LTright{0pt}",
        "\\begin{longtable}[c]{@{}llrrr@{}}",
        "\\caption{Tokenization throughput benchmarks. Speedup is relative to HF native tokenization within each configuration. Values are mean $\\pm$ standard deviation (tokens/second).}\\label{tab:benchmark_results}\\\\",
        "\\toprule",
        "\\textbf{Configuration} & \\textbf{Method} & \\textbf{Metric} & \\textbf{Throughput} & \\textbf{Speedup} \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        "\\multicolumn{5}{l}{\\textit{(continued from previous page)}} \\\\",
        "\\textbf{Configuration} & \\textbf{Method} & \\textbf{Metric} & \\textbf{Throughput} & \\textbf{Speedup} \\\\",
        "\\midrule",
        "\\endhead",
        "\\midrule",
        "\\multicolumn{5}{r}{\\textit{(continued on next page)}} \\\\",
        "\\endfoot",
        "\\bottomrule",
        "\\endlastfoot",
    ]

    for cfg_name, cfg_label in config_map.items():
        for method_label, method_key in (
            ("DNATok (staging i64)", "dnatok_staging_i64"),
            ("DNATok (encode i64)", "dnatok_encode_i64"),
            ("DNATok (staging i32)", "dnatok_staging_i32"),
            ("HF native", "hf_native"),
        ):
            row = format_row(cfg_label, cfg_name, "encode", method_label, method_key, "hf_native")
            if row:
                lines.append(row)
            row = format_row("", cfg_name, "h2d", method_label, method_key, "hf_native")
            if row:
                lines.append(row)

        # E2E streaming rows
        baseline = format_row("", cfg_name, "e2e", "Streaming baseline", "dnatok_baseline", None)
        pipelined = format_row("", cfg_name, "e2e", "Streaming pipelined", "dnatok_overlap_only", None)
        if baseline:
            lines.append(baseline)
        if pipelined:
            lines.append(pipelined)
        lines.append("\\addlinespace")

    lines.extend(["\\end{longtable}", "\\endgroup", "\\end{document}"])
    out_path.write_text("\n".join(lines))


def build_ablation_table(micro: dict[str, Any], out_path: Path) -> None:
    rows = flatten_microbench(micro)

    def find(method: str) -> Optional[dict[str, Any]]:
        for row in rows:
            if row["config_name"] == "standard" and row["phase"] == "e2e" and row["method"] == method:
                return row
        return None

    baseline = find("dnatok_baseline")
    if not baseline:
        return
    baseline_mean = baseline.get("tokens_per_sec_mean") or baseline.get("tokens_per_sec") or 1.0
    cfg_label = ""
    if baseline.get("batch_size") and baseline.get("seq_len"):
        cfg_label = f" (B={baseline['batch_size']}, T={baseline['seq_len']})"

    def format_line(label: str, method: str) -> str:
        row = find(method)
        if not row:
            return f"{label} & -- & -- \\\\"
        mean = row.get("tokens_per_sec_mean") or row.get("tokens_per_sec")
        throughput = f"${format_sci(mean)}$"
        speedup = format_speedup(mean / baseline_mean)
        return f"{label} & {throughput} & {speedup} \\\\"

    lines = [
        "\\documentclass[../main.tex]{subfiles}",
        "\\begin{document}",
        "\\begingroup",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\renewcommand{\\arraystretch}{1.0}",
        "\\small",
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Ablation study of DNATok optimizations{cfg_label}. Values report end-to-end throughput relative to the baseline.}}\\label{{tab:ablation_study}}",
        "\\begin{tabular}{@{}lrr@{}}",
        "\\toprule",
        "\\textbf{Configuration} & \\textbf{E2E Throughput (tok/s)} & \\textbf{Relative to Baseline} \\\\",
        "\\midrule",
        format_line("Baseline", "dnatok_baseline"),
        format_line("Int32 H2D only", "dnatok_int32_only"),
        format_line("Overlap only", "dnatok_overlap_only"),
        format_line("Both (Int32 + Overlap)", "dnatok_int32_overlap"),
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "\\endgroup",
        "\\end{document}",
    ]
    out_path.write_text("\n".join(lines))


def bytes_to_gb(value: Optional[int]) -> str:
    if value is None:
        return "N/A"
    return f"{value / (1024 ** 3):.1f} GB"


def build_system_table(micro: dict[str, Any], out_path: Path) -> None:
    meta = micro.get("metadata", {})
    cfg = micro.get("config", {})
    gpu = meta.get("gpu", {}) if meta else {}
    total_benchmarks = len(micro.get("results", []))

    try:
        import psutil

        sys_mem = f"{psutil.virtual_memory().total / (1024 ** 3):.1f} GB"
    except Exception:
        sys_mem = "N/A"

    cudnn = None
    try:
        cudnn = torch.backends.cudnn.version()
    except Exception:
        cudnn = None

    lines = [
        "\\documentclass[../main.tex]{subfiles}",
        "\\begin{document}",
        "\\begingroup",
        "\\small",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Benchmark system configuration and experimental parameters.}\\label{tab:system_config}",
        "\\begin{tabular}{@{}ll@{}}",
        "\\toprule",
        "\\textbf{Parameter} & \\textbf{Value} \\\\",
        "\\midrule",
        "\\multicolumn{2}{l}{\\textit{Hardware}} \\\\",
        f"GPU Model & {gpu.get('name', 'N/A')} \\\\",
        f"GPU Memory & {bytes_to_gb(gpu.get('total_memory'))} \\\\",
        f"Multi-processor Count & {gpu.get('multi_processor_count', 'N/A')} \\\\",
        f"Compute Capability & {gpu.get('compute_capability', 'N/A')} \\\\",
        f"CPU Cores & {meta.get('cpu_count', 'N/A')} \\\\",
        f"System Memory & {sys_mem} \\\\",
        "\\addlinespace",
        "\\multicolumn{2}{l}{\\textit{Software}} \\\\",
        f"Python Version & {meta.get('python', 'N/A')} \\\\",
        f"PyTorch Version & {meta.get('torch', 'N/A')} \\\\",
        f"CUDA Runtime & {meta.get('cuda_version', 'N/A')} \\\\",
        f"GPU Driver & {meta.get('driver_version', 'N/A')} \\\\",
        f"cuDNN Version & {cudnn if cudnn is not None else 'N/A'} \\\\",
        "\\addlinespace",
        "\\multicolumn{2}{l}{\\textit{Benchmark Parameters}} \\\\",
        f"Warmup Repetitions & {cfg.get('warmup', 'N/A')} \\\\",
        f"Random Seed & {cfg.get('seed', 'N/A')} \\\\",
        f"Embedding Dimension & {cfg.get('embed_dim', 'N/A')} \\\\",
        f"Vocabulary Size & {cfg.get('vocab_size', 'N/A')} \\\\",
        f"Total Benchmarks & {total_benchmarks} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "\\endgroup",
        "\\end{document}",
    ]
    out_path.write_text("\n".join(lines))


def build_human_summary(micro: dict[str, Any], real: dict[str, Any], out_path: Path) -> None:
    lines = ["# DNATok Benchmark Summary", ""]
    meta = (micro or {}).get("metadata") or (real or {}).get("metadata") or {}
    if meta:
        lines.extend(
            [
                "## System",
                f"- Device: {meta.get('device_name', 'N/A')} ({meta.get('device', 'N/A')})",
                f"- Torch: {meta.get('torch', 'N/A')} | CUDA: {meta.get('cuda_version', 'N/A')} | Driver: {meta.get('driver_version', 'N/A')}",
                f"- Git commit: {meta.get('git_commit', 'N/A')}",
                "",
            ]
        )

    if micro:
        rows = flatten_microbench(micro)
        def _find(cfg: str, phase: str, method: str) -> Optional[dict[str, Any]]:
            for r in rows:
                if r.get("config_name") == cfg and r.get("phase") == phase and r.get("method") == method:
                    return r
            return None

        lines.append("## Microbench (standard configuration)")
        header = "| Method | Phase | Throughput (tok/s) | Speedup vs HF |"
        sep = "| --- | --- | --- | --- |"
        lines.extend([header, sep])
        base = _find("standard", "encode", "hf_native")
        base_tps = base.get("tokens_per_sec_mean") if base else None
        for method in ("hf_native", "dnatok_staging_i32", "dnatok_staging_i64", "dnatok_encode_i64"):
            row = _find("standard", "encode", method)
            if not row:
                continue
            tps = row.get("tokens_per_sec_mean") or row.get("tokens_per_sec")
            speedup = f"{(tps / base_tps):.2f}x" if base_tps and tps else "--"
            lines.append(f"| {method} | encode | {tps:.3e} | {speedup} |" if tps else f"| {method} | encode | -- | {speedup} |")
        lines.append("")

    if real:
        _, grouped = build_real_model_tables(real)
        if grouped:
            lines.append("## Real Models (grouped speedups)")
            lines.append("| Family | Scenario | Speedup |")
            lines.append("| --- | --- | --- |")
            for row in grouped:
                speed = row.get("Speedup")
                speed_txt = f"{speed:.2f}x" if speed is not None else "--"
                lines.append(f"| {row.get('Model')} | {row.get('Scenario')} | {speed_txt} |")
            lines.append("")

    lines.append("Detailed CSVs live in `results/benchmarks` and tables in `results/paper/tables`.")
    out_path.write_text("\n".join(lines))


def generate_latex_summary(df: pd.DataFrame, out_path: Path):
    if df.empty:
        return
    # Pivot to get a nice view: Method x Scenario
    # We want to show Speedup (x) for DNATok methods relative to HF Native
    
    # Filter for relevant methods and the correct metric
    methods = [
        "hf_native", 
        "dnatok_baseline", 
        "dnatok_int32_overlap"
    ]
    # "throughput_mean" is the column with the value, "metric" tells us what kind of throughput
    df_methods = df[
        (df["method"].isin(methods)) & 
        (df["metric"] == "end2end_tok_s")
    ].copy()
    
    pivot = df_methods.pivot_table(
        index="method", 
        columns="config_name", 
        values="throughput_mean", 
        aggfunc="mean"
    )
    
    print(f"DEBUG: Pivot index: {pivot.index}")
    if "hf_native" not in pivot.index:
        print("DEBUG: hf_native not found in pivot index. Skipping LaTeX generation.")
        return

    hf_baseline = pivot.loc["hf_native"]
    speedups = pivot.div(hf_baseline, axis=1).T 
    
    # Select cols for standard configs
    cols = ["standard", "large_batch", "long_sequence"] 
    final_cols = [c for c in cols if c in speedups.index]
    
    summary_latex = speedups.loc[final_cols, ["dnatok_baseline", "dnatok_int32_overlap"]].to_latex(
        float_format="%.2f",
        caption="End-to-End Speedup (x) vs Hugging Face Tokenizer",
        label="tab:e2e_speedup"
    )
    
    out_path.write_text(summary_latex)
    print(f"Written LaTeX summary to {out_path}")


def generate_real_model_latex_summary(grouped_data: list[dict[str, Any]], out_path: Path) -> None:
    """
    Generates a LaTeX table summarizing real model performance by Family.
    Expects data like: [{'Family': 'NT', 'Throughput': 123, 'Speedup': 50}, ...]
    """
    if not grouped_data:
        print("DEBUG: No grouped real model data found. Skipping LaTeX generation.")
        return

    df = pd.DataFrame(grouped_data)
    
    
    # Map keys from build_real_model_tables "grouped" format to display names
    # grouped has: Model (which is group), Scenario, Baseline (s), DNATok (s), Speedup
    rename_map = {
        "Model": "Family", 
        "Speedup": "Mean Speedup (x)"
    }
    df = df.rename(columns=rename_map)
    
    # Ensure numeric columns
    numeric_cols = ["Baseline (s)", "DNATok (s)", "Mean Speedup (x)"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Pivot or group by Family and Scenario to get a clean summary
    # We want rows: Family, cols: Mean Speedup (x)
    
    cols_to_show = ["Mean Speedup (x)"]
    if "Throughput (tok/s)" in df.columns:
        cols_to_show.append("Throughput (tok/s)")
        
    summary = df.groupby("Family")[cols_to_show].mean()
    
    latex = summary.to_latex(
        float_format="%.1f",
        caption="Real Model Performance by Family (Mean Speedup vs HF Native)",
        label="tab:real_model_speedup"
    )
    
    out_path.write_text(latex)
    print(f"Written Real Model LaTeX summary to {out_path}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate DNATok benchmark outputs")
    parser.add_argument("--results-dir", default="results/benchmarks")
    parser.add_argument("--out-dir", default="results/benchmarks")
    parser.add_argument("--tables-dir", default="results/paper/tables")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = ensure_dir(Path(args.out_dir))
    tables_dir = ensure_dir(Path(args.tables_dir))

    micro = load_json(results_dir / "microbench.json")
    real = load_json(results_dir / "real_models.json")

    rows = []
    if micro:
        rows.extend(flatten_microbench(micro))
    if real:
        rows.extend(flatten_real_models(real))

    if rows:
        write_csv(out_dir / "summary.csv", rows, ",")
        write_csv(out_dir / "summary.tsv", rows, "\t")
        consolidated = sorted(
            rows,
            key=lambda r: (
                r.get("suite") or "",
                r.get("model") or "",
                r.get("phase") or "",
                r.get("method") or "",
                r.get("config_name") or "",
            ),
        )
        write_csv(out_dir / "consolidated_summary.csv", consolidated, ",")

    if micro:
        plot_summary, plot_trials = build_plot_tables(micro)
        if plot_summary:
            write_csv(out_dir / "benchmark_summary.csv", plot_summary, ",")
        if plot_trials:
            write_csv(out_dir / "benchmark_trials.csv", plot_trials, ",")
        
        if plot_summary:
            print("Generating LaTeX summary table...")
            df_summary = pd.DataFrame(plot_summary)
            generate_latex_summary(df_summary, out_dir / "summary_table.tex")
    if real:
        per_model, grouped = build_real_model_tables(real)
        if per_model:
            write_csv(out_dir / "real_model_benchmark.csv", per_model, ",")
        if grouped:
            write_csv(out_dir / "real_model_benchmark_grouped.csv", grouped, ",")
            generate_real_model_latex_summary(grouped, out_dir / "real_model_summary.tex")

    if micro:
        build_benchmark_table(micro, tables_dir / "benchmark.tex")
        build_ablation_table(micro, tables_dir / "abalation.tex")
        build_system_table(micro, tables_dir / "systemconfig.tex")

    if micro or real:
        build_human_summary(micro, real, out_dir / "summary.md")


if __name__ == "__main__":
    main()
