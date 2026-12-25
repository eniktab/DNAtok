from __future__ import annotations

import glob
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Optional Seaborn styling (falls back to Matplotlib if not installed)
_USE_SEABORN = True
try:
    import seaborn as sns  # type: ignore
except Exception:
    _USE_SEABORN = False

# =========================== USER SETTINGS =======================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("DNATOK_RESULTS_DIR", ROOT / "results" / "benchmarks"))
OVERRIDE_SUMMARY_CSV: Optional[str] = None
OVERRIDE_TRIALS_CSV: Optional[str] = None
OVERRIDE_REAL_MODEL_CSV: Optional[str] = None
FIG_OUT = Path(os.environ.get("DNATOK_FIG_OUT", ROOT / "results" / "figures"))


# ======================== MATPLOTLIB / STYLE ====================================


def configure_matplotlib_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 600,
            "figure.autolayout": False,
            "figure.figsize": (5.0, 3.2),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "grid.alpha": 0.3,
            "axes.titlesize": 10,  # titles unused by design
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "font.size": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "lines.markersize": 4.5,
            "lines.linewidth": 1.6,
        }
    )
    if _USE_SEABORN:
        # Clean, conservative style appropriate for CS venues
        sns.set_theme(context="paper", style="whitegrid", rc=mpl.rcParams)


# ============================ I/O HELPERS ========================================


def _latest_file(pattern: str) -> Optional[Path]:
    files = glob.glob(pattern)
    if not files:
        return None
    files = sorted(files, key=lambda p: Path(p).stat().st_mtime, reverse=True)
    return Path(files[0])


def discover_inputs(results_dir: Path) -> Tuple[Path, Path, Optional[Path]]:
    """Discover summary, trials, and optional real model benchmark CSVs."""
    if OVERRIDE_SUMMARY_CSV:
        summary: Optional[Path] = Path(OVERRIDE_SUMMARY_CSV)
    else:
        summary = results_dir / "benchmark_summary.csv"
        if not summary.exists():
            summary = _latest_file(str(results_dir / "benchmark_summary_*.csv"))

    if summary is None:
        raise FileNotFoundError("Could not find benchmark_summary.csv in RESULTS_DIR.")

    if OVERRIDE_TRIALS_CSV:
        trials: Optional[Path] = Path(OVERRIDE_TRIALS_CSV)
    else:
        trials = results_dir / "benchmark_trials.csv"
        if not trials.exists():
            trials = _latest_file(str(results_dir / "benchmark_trials_*.csv"))

    if trials is None:
        raise FileNotFoundError("Could not find benchmark_trials.csv in RESULTS_DIR.")

    # Discover real model benchmark CSV
    if OVERRIDE_REAL_MODEL_CSV:
        real_model: Optional[Path] = Path(OVERRIDE_REAL_MODEL_CSV)
    else:
        real_model = results_dir / "real_model_benchmark_grouped.csv"
        if not real_model.exists():
            real_model = results_dir / "real_model_benchmark.csv"
        if not real_model.exists():
            real_model = _latest_file(str(results_dir / "real_model_benchmark_*.csv"))

    return summary, trials, real_model


def ensure_out_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


# ============================ LABELING / MAPPING =================================

METHOD_RENAMES: Dict[str, str] = {
    "hf_native": "Hugging Face tokenizer",
    "dnatok_encode_i64": "DNATok encode (int64)",
    "dnatok_staging_i64": "DNATok staging (int64)",
    "dnatok_staging_i32": "DNATok staging (int32)",
    "dnatok_baseline": "DNATok streaming (baseline)",
    "dnatok_overlap_only": "DNATok streaming (pipelined)",
    "dnatok_int32_only": "DNATok int32-only",
    "dnatok_int32_overlap": "DNATok int32 + overlap",
}

# Short legend labels (line/sweep figs). Full names still appear in bar figs.
SHORT_METHOD_LABELS: Dict[str, str] = {
    "Hugging Face tokenizer": "Hugging Face",
    "DNATok encode (int64)": "DNATok encode i64",
    "DNATok staging (int64)": "DNATok staging i64",
    "DNATok staging (int32)": "DNATok staging i32",
    "DNATok streaming (baseline)": "DNATok stream (baseline)",
    "DNATok streaming (pipelined)": "DNATok stream (pipelined)",
    "DNATok int32-only": "DNATok int32-only",
    "DNATok int32 + overlap": "DNATok int32 + overlap",
}

# CS-journal-friendly palette: restrained, high-contrast, colorblind-safe
def _build_method_colors() -> Dict[str, Tuple[float, float, float]]:
    keys = [
        "Hugging Face tokenizer",
        "DNATok encode (int64)",
        "DNATok staging (int64)",
        "DNATok staging (int32)",
        "DNATok streaming (baseline)",
        "DNATok streaming (pipelined)",
        "DNATok int32-only",
        "DNATok int32 + overlap",
    ]
    if _USE_SEABORN:
        base = sns.color_palette("deep", len(keys))
        base = [sns.desaturate(c, 0.9) for c in base]
    else:
        base = [
            (0.18, 0.31, 0.54),  # deep blue
            (0.80, 0.47, 0.13),  # muted orange
            (0.20, 0.49, 0.23),  # deep green
            (0.55, 0.27, 0.37),  # muted maroon
            (0.37, 0.35, 0.60),  # slate/violet
            (0.40, 0.40, 0.40),  # neutral gray
            (0.12, 0.55, 0.55),  # teal accent
            (0.50, 0.45, 0.20),  # olive
        ]
    return dict(zip(keys, base))


METHOD_COLORS = _build_method_colors()

# Model-specific colors for real model benchmark
MODEL_COLORS: Dict[str, Tuple[float, float, float]] = {
    "NT": (0.20, 0.45, 0.68),        # steel blue
    "NTv3": (0.14, 0.58, 0.46),      # teal green
    "Hyena": (0.85, 0.37, 0.25),     # burnt orange
    "Evo1B": (0.32, 0.60, 0.35),     # forest green
    "Evo2": (0.32, 0.60, 0.35),      # legacy label
}

# Scenario-specific markers
SCENARIO_MARKERS: Dict[str, str] = {
    "latency": "o",
    "throughput": "s",
    "long_sequence": "^",
}

# Preferred ordering for grouped real-model plots.
REAL_MODEL_SCENARIO_ORDER = [
    "short_sequence",
    "latency",
    "throughput",
    "long_sequence",
    "ultra_long",
]
REAL_MODEL_FAMILY_ORDER = ["NT", "NTv3", "Hyena", "Evo1B", "Evo2"]

# Explain abbreviations once
ABBREV_EXPLAIN: Dict[str, str] = {
    "H2D": "H2D",
    "E2E": "E2E",
}


def pretty_method(name: str) -> str:
    return METHOD_RENAMES.get(name, name)


def short_label(pretty: str) -> str:
    return SHORT_METHOD_LABELS.get(pretty, pretty)


def _ordered_unique(values: np.ndarray, order: list[str]) -> list[str]:
    ordered = [v for v in order if v in values]
    ordered += [v for v in values if v not in ordered]
    return ordered


def _save(fig: mpl.figure.Figure, basename: str, also_png: bool = True) -> None:
    ensure_out_dir(FIG_OUT)
    fig.savefig(
        FIG_OUT / f"{basename}.pdf",
        bbox_inches="tight",
        metadata={"Title": basename, "Author": "Benchmark Plotter"},
    )
    if also_png:
        fig.savefig(
            FIG_OUT / f"{basename}.png",
            bbox_inches="tight",
            dpi=300,
        )
    plt.close(fig)


# ============================== PLOTTING UTILS ===================================


def _apply_sci(ax: mpl.axes.Axes, axis: str = "y") -> None:
    # Force scientific notation for large numbers
    ax.ticklabel_format(style="sci", axis=axis, scilimits=(0, 0), useMathText=True)


def _fmt_sci(v: float) -> str:
    # Scientific notation for annotations
    return f"{v:.2e}"


def _fmt_speedup(v: float) -> str:
    """Format speedup values for annotations."""
    if v >= 10:
        return f"{v:.0f}×"
    if v >= 1:
        return f"{v:.1f}×"
    return f"{v:.2f}×"


def _barh(ax: mpl.axes.Axes, labels: List[str], vals: List[float], colors: List) -> None:
    y = np.arange(len(labels))
    ax.barh(y, vals, color=colors, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    _apply_sci(ax, axis="x")


def _line(ax: mpl.axes.Axes, x: List[int], y: List[float], label: str, color=None) -> None:
    ax.plot(x, y, marker="o", label=label, color=color)
    _apply_sci(ax, axis="y")


def _legend_outside(ax: mpl.axes.Axes, ncols: int = 1) -> None:
    ax.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0,
        ncols=ncols,
    )


def _to_maybe_int(values: List) -> List[int]:
    out = []
    for v in values:
        try:
            out.append(int(v))
        except Exception:
            out.append(v)
    return out


def _rotate_xticks(ax: mpl.axes.Axes, angle: int = 30) -> None:
    for label in ax.get_xticklabels():
        label.set_rotation(angle)
        label.set_ha("right")


# ============================== SUMMARY HELPERS ==================================


def summarize_trials_for_metric(
    trials: pd.DataFrame,
    config_name: str,
    metric: str,
) -> pd.DataFrame:
    """
    Compute method-level means from trials for a given (config_name, metric).
    """
    d = trials[(trials["config_name"] == config_name) & (trials["metric"] == metric)]
    if d.empty:
        return pd.DataFrame(columns=["method", "throughput_mean"])
    g = (
        d.groupby("method", as_index=False)["value"]
        .mean()
        .rename(columns={"value": "throughput_mean"})
    )
    return g


# ============================== FIGURE BUILDERS ==================================


def fig_encode_bar(summary: pd.DataFrame, trials: pd.DataFrame, config_name: str = "standard") -> None:
    df = summary[
        (summary["config_name"] == config_name)
        & (summary["metric"] == "encode_tok_s")
    ]
    # If absent in summary, compute from trials on the fly
    if df.empty:
        df = summarize_trials_for_metric(trials, config_name, "encode_tok_s")
        df["config_name"] = config_name
        df["metric"] = "encode_tok_s"
    df = df.copy()
    df["method_pretty"] = df["method"].map(pretty_method)
    df = df.sort_values("throughput_mean", ascending=True)
    colors = [METHOD_COLORS.get(m, "C0") for m in df["method_pretty"]]

    fig, ax = plt.subplots(figsize=(4.8, 3.0), constrained_layout=False)
    _barh(ax, df["method_pretty"].tolist(), df["throughput_mean"].tolist(), colors)
    ax.set_xlabel("Encode throughput (tokens/s)")
    _save(fig, "F1_encode_throughput_standard")


def fig_h2d_bar(summary: pd.DataFrame, trials: pd.DataFrame, config_name: str = "standard") -> None:
    df = summary[
        (summary["config_name"] == config_name)
        & (summary["metric"] == "h2d_tok_s")
    ]
    # If absent in summary, compute from trials
    if df.empty:
        df = summarize_trials_for_metric(trials, config_name, "h2d_tok_s")
        df["config_name"] = config_name
        df["metric"] = "h2d_tok_s"

    df = df.copy()
    df["method_pretty"] = df["method"].map(pretty_method)
    df = df.sort_values("throughput_mean", ascending=True)
    colors = [METHOD_COLORS.get(m, "C0") for m in df["method_pretty"]]

    fig, ax = plt.subplots(figsize=(4.8, 3.0), constrained_layout=False)
    _barh(ax, df["method_pretty"].tolist(), df["throughput_mean"].tolist(), colors)
    ax.set_xlabel(f"{ABBREV_EXPLAIN['H2D']} throughput (tokens/s)")
    _save(fig, "F2_h2d_throughput_standard")


def fig_streaming_speedup(summary: pd.DataFrame, trials: pd.DataFrame, config_name: str = "standard") -> None:
    df = summary[
        (summary["config_name"] == config_name)
        & (summary["metric"] == "end2end_tok_s")
    ]
    if df.empty:
        # build from trials if needed
        df = summarize_trials_for_metric(trials, config_name, "end2end_tok_s")
        df["config_name"] = config_name
        df["metric"] = "end2end_tok_s"

    pivot = (
        df.assign(method_pretty=df["method"].map(pretty_method))
        .set_index("method_pretty")["throughput_mean"]
    )

    needed = {"DNATok streaming (baseline)", "DNATok streaming (pipelined)"}
    if not needed.issubset(set(pivot.index)):
        return

    baseline = pivot["DNATok streaming (baseline)"]
    piped = pivot["DNATok streaming (pipelined)"]

    fig, ax = plt.subplots(figsize=(3.9, 2.9), constrained_layout=False)
    methods = ["DNATok streaming (baseline)", "DNATok streaming (pipelined)"]
    vals = [baseline, piped]
    cols = [METHOD_COLORS[m] for m in methods]
    x = np.arange(len(methods))
    bars = ax.bar(x, vals, color=cols)
    for xi, (v, b) in enumerate(zip(vals, bars)):
        ax.text(xi, v, _fmt_sci(v), ha="center", va="bottom", fontsize=8)

    ax.set_ylabel(f"{ABBREV_EXPLAIN['E2E']} throughput (tokens/s)")
    _apply_sci(ax, axis="y")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [SHORT_METHOD_LABELS[m] for m in methods],
        rotation=30,
        ha="right",
    )
    _save(fig, "F3_streaming_e2e_speedup_standard")


def _extract_sweep(
    summary: pd.DataFrame,
    sweep_prefix: str,
    metric: str,
) -> pd.DataFrame:
    pat = re.compile(rf"{sweep_prefix}_(\d+)$")
    rows = []
    for _, r in summary.iterrows():
        m = pat.match(str(r["config_name"]))
        if m and r["metric"] == metric:
            size = int(m.group(1))
            pretty = pretty_method(r["method"])
            rows.append(
                {
                    "size": size,
                    "method_pretty": pretty,
                    "short": short_label(pretty),
                    "throughput_mean": r["throughput_mean"],
                }
            )
    return pd.DataFrame(rows)


def fig_batch_encode_sweep(summary: pd.DataFrame) -> None:
    df = _extract_sweep(summary, "batch_sweep", "encode_tok_s")
    if df.empty:
        return
    keep = {
        "Hugging Face tokenizer",
        "DNATok encode (int64)",
        "DNATok staging (int64)",
        "DNATok staging (int32)",
    }
    df = df[df["method_pretty"].isin(keep)]
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=False)
    for name, g in df.groupby("method_pretty"):
        g = g.sort_values("size")
        _line(
            ax,
            _to_maybe_int(g["size"].tolist()),
            g["throughput_mean"].tolist(),
            short_label(name),
            METHOD_COLORS.get(name, None),
        )
    ax.set_xlabel("Batch size (B)")
    ax.set_ylabel("Encode throughput (tokens/s)")
    _legend_outside(ax, ncols=1)
    _rotate_xticks(ax, 30)
    _save(fig, "F4_batch_sweep_encode")


def fig_batch_e2e_sweep(summary: pd.DataFrame) -> None:
    df = _extract_sweep(summary, "batch_sweep", "end2end_tok_s")
    if df.empty:
        return
    keep = {
        "DNATok streaming (baseline)",
        "DNATok streaming (pipelined)",
    }
    df = df[df["method_pretty"].isin(keep)]
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(4.6, 3.0), constrained_layout=False)
    for name, g in df.groupby("method_pretty"):
        g = g.sort_values("size")
        _line(
            ax,
            _to_maybe_int(g["size"].tolist()),
            g["throughput_mean"].tolist(),
            short_label(name),
            METHOD_COLORS.get(name, None),
        )
    ax.set_xlabel("Batch size (B)")
    ax.set_ylabel(f"{ABBREV_EXPLAIN['E2E']} throughput (tokens/s)")
    ax.legend(frameon=False, loc="upper left")
    _rotate_xticks(ax, 30)
    _save(fig, "F5_batch_sweep_e2e")


def fig_length_encode_sweep(summary: pd.DataFrame) -> None:
    df = _extract_sweep(summary, "length_sweep", "encode_tok_s")
    if df.empty:
        return
    keep = {
        "Hugging Face tokenizer",
        "DNATok encode (int64)",
        "DNATok staging (int64)",
        "DNATok staging (int32)",
    }
    df = df[df["method_pretty"].isin(keep)]
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=False)
    for name, g in df.groupby("method_pretty"):
        g = g.sort_values("size")
        _line(
            ax,
            _to_maybe_int(g["size"].tolist()),
            g["throughput_mean"].tolist(),
            short_label(name),
            METHOD_COLORS.get(name, None),
        )
    ax.set_xlabel("Sequence length (T)")
    ax.set_ylabel("Encode throughput (tokens/s)")
    _legend_outside(ax, ncols=1)
    _rotate_xticks(ax, 30)
    _save(fig, "F6_length_sweep_encode")


def fig_length_e2e_sweep(summary: pd.DataFrame) -> None:
    df = _extract_sweep(summary, "length_sweep", "end2end_tok_s")
    if df.empty:
        return
    keep = {
        "DNATok streaming (baseline)",
        "DNATok streaming (pipelined)",
    }
    df = df[df["method_pretty"].isin(keep)]
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(4.6, 3.0), constrained_layout=False)
    for name, g in df.groupby("method_pretty"):
        g = g.sort_values("size")
        _line(
            ax,
            _to_maybe_int(g["size"].tolist()),
            g["throughput_mean"].tolist(),
            short_label(name),
            METHOD_COLORS.get(name, None),
        )
    ax.set_xlabel("Sequence length (T)")
    ax.set_ylabel(f"{ABBREV_EXPLAIN['E2E']} throughput (tokens/s)")
    ax.legend(frameon=False, loc="upper right")
    _rotate_xticks(ax, 30)
    _save(fig, "F7_length_sweep_e2e")


def fig_ablation(summary: pd.DataFrame) -> None:
    is_ablation = summary["config_name"].astype(str).str.startswith("ablation_")
    df = summary[is_ablation & (summary["metric"] == "end2end_tok_s")].copy()
    if df.empty:
        return

    pretty_cfg = {
        "ablation_baseline": "Baseline",
        "ablation_int32_only": "Int32 H2D only",
        "ablation_overlap_only": "Overlap only",
        "ablation_both": "Both (int32 + overlap)",
    }
    df["label"] = df["config_name"].map(pretty_cfg).fillna(df["config_name"])
    df = df.groupby("label", as_index=False)["throughput_mean"].mean()
    df = df.sort_values("throughput_mean", ascending=True)

    if _USE_SEABORN:
        ab_colors = sns.color_palette("muted", len(df))
    else:
        ab_colors = [(0.40, 0.40, 0.40)] * len(df)

    fig, ax = plt.subplots(figsize=(4.2, 3.0), constrained_layout=False)
    _barh(ax, df["label"].tolist(), df["throughput_mean"].tolist(), ab_colors)
    ax.set_xlabel(f"{ABBREV_EXPLAIN['E2E']} throughput (tokens/s)")
    _save(fig, "F8_ablation_e2e")


def fig_trials_violin(
    trials: pd.DataFrame,
    summary: pd.DataFrame,
    config_name: str = "standard",
) -> None:
    d = trials[
        (trials["config_name"] == config_name)
        & (trials["metric"] == "encode_tok_s")
    ].copy()
    if d.empty:
        return

    d["method_pretty"] = d["method"].map(pretty_method)

    have = summary[
        (summary["config_name"] == config_name)
        & (summary["metric"] == "encode_tok_s")
    ][["method"]]
    if not have.empty:
        d = d[d["method"].isin(have["method"].unique())]
        if d.empty:
            return

    x_order = sorted(d["method_pretty"].unique())
    data_series = [d.loc[d["method_pretty"] == m, "value"].to_numpy() for m in x_order]

    fig, ax = plt.subplots(figsize=(5.0, 3.2), constrained_layout=False)
    parts = ax.violinplot(
        data_series,
        showmeans=False,
        showmedians=True,
        showextrema=False,
    )

    for i, body in enumerate(parts.get("bodies", [])):
        if i < len(x_order):
            color = METHOD_COLORS.get(x_order[i], (0.5, 0.5, 0.5))
            body.set_facecolor(color)
            body.set_alpha(0.7)

    ax.set_xticks(np.arange(1, len(x_order) + 1))
    ax.set_xticklabels([short_label(m) for m in x_order])
    _rotate_xticks(ax, 30)

    ax.set_ylabel("Encode throughput (tokens/s)")
    _apply_sci(ax, axis="y")
    ax.grid(True, axis="y")

    _save(fig, "F9_trials_violin_encode_standard")


# ========================== REAL MODEL BENCHMARK FIGURES =========================


def fig_real_model_speedup_bar(real_model_df: pd.DataFrame) -> None:
    if real_model_df.empty:
        return

    models = _ordered_unique(real_model_df["Model"].unique(), REAL_MODEL_FAMILY_ORDER)
    scenarios = _ordered_unique(real_model_df["Scenario"].unique(), REAL_MODEL_SCENARIO_ORDER)

    fig, ax = plt.subplots(figsize=(5.5, 3.5), constrained_layout=True)

    x = np.arange(len(models))
    width = min(0.22, 0.8 / max(len(scenarios), 1))
    offsets = (np.arange(len(scenarios)) - (len(scenarios) - 1) / 2) * width

    if _USE_SEABORN:
        scenario_colors = sns.color_palette("colorblind", len(scenarios))
    else:
        scenario_colors = [(0.35, 0.50, 0.70), (0.85, 0.55, 0.25), (0.40, 0.65, 0.45)]

    for i, scenario in enumerate(scenarios):
        subset = real_model_df[real_model_df["Scenario"] == scenario]
        speedups = []
        for model in models:
            row = subset[subset["Model"] == model]
            if len(row) > 0:
                speedups.append(row["Speedup"].values[0])
            else:
                speedups.append(0)

        bars = ax.bar(
            x + offsets[i],
            speedups,
            width * 0.9,
            label=scenario,
            color=scenario_colors[i],
            edgecolor="white",
            linewidth=0.5,
        )

        for bar, val in zip(bars, speedups):
            if val > 0:
                ypos = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    ypos,
                    _fmt_speedup(val),
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=0,
                )

    ax.set_ylabel("Speedup (DNATok / Baseline)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.set_ylim(bottom=0)

    max_speedup = real_model_df["Speedup"].max()
    if max_speedup > 10:
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.3)

    _save(fig, "F10_real_model_speedup_grouped")


def fig_real_model_speedup_heatmap(real_model_df: pd.DataFrame) -> None:
    if real_model_df.empty:
        return

    pivot = real_model_df.pivot(index="Model", columns="Scenario", values="Speedup")
    models = _ordered_unique(pivot.index.to_numpy(), REAL_MODEL_FAMILY_ORDER)
    scenarios = _ordered_unique(pivot.columns.to_numpy(), REAL_MODEL_SCENARIO_ORDER)
    pivot = pivot.reindex(index=models, columns=scenarios)

    fig, ax = plt.subplots(figsize=(4.5, 3.0), constrained_layout=True)

    if _USE_SEABORN:
        cmap = sns.diverging_palette(10, 150, s=80, l=55, as_cmap=True)
    else:
        cmap = "RdYlGn"

    log_vals = np.log10(pivot.values)
    vmax = max(abs(log_vals.min()), abs(log_vals.max()))

    im = ax.imshow(log_vals, cmap=cmap, aspect="auto", vmin=-vmax, vmax=vmax)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            text_color = "white" if abs(log_vals[i, j]) > vmax * 0.5 else "black"
            ax.text(
                j,
                i,
                _fmt_speedup(val),
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color=text_color,
            )

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticklabels(pivot.index)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("log₁₀(Speedup)", fontsize=8)

    _save(fig, "F11_real_model_speedup_heatmap")


def fig_real_model_latency_comparison(real_model_df: pd.DataFrame) -> None:
    if real_model_df.empty:
        return

    n_rows = len(real_model_df)
    fig, ax = plt.subplots(figsize=(5.5, max(3.0, n_rows * 0.4)), constrained_layout=True)

    labels = [f"{row['Model']} - {row['Scenario']}" for _, row in real_model_df.iterrows()]
    y_pos = np.arange(len(labels))

    baseline_times = real_model_df["Baseline (s)"].values * 1000
    dnatok_times = real_model_df["DNATok (s)"].values * 1000

    height = 0.35
    bars1 = ax.barh(
        y_pos - height / 2,
        baseline_times,
        height,
        label="Baseline",
        color=(0.7, 0.7, 0.7),
        edgecolor="white",
    )
    bars2 = ax.barh(
        y_pos + height / 2,
        dnatok_times,
        height,
        label="DNATok",
        color=(0.20, 0.55, 0.38),
        edgecolor="white",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Time (ms)")
    ax.legend(frameon=False, loc="lower right", fontsize=8)

    ax.set_xscale("log")

    for i, (b1, b2, speedup) in enumerate(zip(bars1, bars2, real_model_df["Speedup"])):
        x_pos = max(b1.get_width(), b2.get_width()) * 1.1
        ax.text(
            x_pos,
            y_pos[i],
            _fmt_speedup(speedup),
            va="center",
            ha="left",
            fontsize=7,
            color="green" if speedup > 1 else "red",
        )

    _save(fig, "F12_real_model_latency_comparison")


def fig_real_model_by_scenario(real_model_df: pd.DataFrame) -> None:
    if real_model_df.empty:
        return

    scenarios = _ordered_unique(real_model_df["Scenario"].unique(), REAL_MODEL_SCENARIO_ORDER)
    n_scenarios = len(scenarios)

    fig, axes = plt.subplots(
        1,
        n_scenarios,
        figsize=(3.2 * n_scenarios, 3.0),
        constrained_layout=True,
        sharey=False,
    )
    if n_scenarios == 1:
        axes = [axes]

    for ax, scenario in zip(axes, scenarios):
        subset = real_model_df[real_model_df["Scenario"] == scenario]
        models = subset["Model"].values
        speedups = subset["Speedup"].values

        colors = [MODEL_COLORS.get(m, (0.5, 0.5, 0.5)) for m in models]
        bars = ax.bar(models, speedups, color=colors, edgecolor="white", linewidth=0.5)

        for bar, val in zip(bars, speedups):
            ypos = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, ypos, _fmt_speedup(val), ha="center", va="bottom", fontsize=8)

        ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_ylabel("Speedup" if ax == axes[0] else "")
        ax.set_xlabel(scenario)

        if max(speedups) > 10:
            ax.set_yscale("log")
            ax.set_ylim(bottom=0.3)
        else:
            ax.set_ylim(bottom=0)

    _save(fig, "F13_real_model_by_scenario")


# ============================== MAIN =============================================


def main() -> None:
    configure_matplotlib_style()
    summary_csv, trials_csv, real_model_csv = discover_inputs(RESULTS_DIR)

    print("Using files:")
    print(f"  Summary CSV: {summary_csv}")
    print(f"  Trials  CSV: {trials_csv}")
    print(f"  Real model CSV: {real_model_csv}")
    ensure_out_dir(FIG_OUT)

    summary = pd.read_csv(summary_csv)
    trials = pd.read_csv(trials_csv)
    real_model = pd.read_csv(real_model_csv) if real_model_csv else pd.DataFrame()

    fig_encode_bar(summary, trials, config_name="standard")
    fig_h2d_bar(summary, trials, config_name="standard")
    fig_streaming_speedup(summary, trials, config_name="standard")
    fig_batch_encode_sweep(summary)
    fig_batch_e2e_sweep(summary)
    fig_length_encode_sweep(summary)
    fig_length_e2e_sweep(summary)
    fig_ablation(summary)
    fig_trials_violin(trials, summary, config_name="standard")

    fig_real_model_speedup_bar(real_model)
    fig_real_model_speedup_heatmap(real_model)
    fig_real_model_latency_comparison(real_model)
    fig_real_model_by_scenario(real_model)


if __name__ == "__main__":
    main()
