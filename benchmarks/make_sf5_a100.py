#!/usr/bin/env python3
"""Regenerate Supplementary Figure 5 (A100 sustained throughput) with
clean legend placement so the speedup labels do not collide with the
legend, and so the y-axis has headroom for the annotation."""
import csv
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path

ROOT = Path("/home/niktabel/workspace/sync/ANU/DNAtok")

HF_TOK   = "#0072B2"   # blue
DT_TOK   = "#E69F00"   # orange
HF_FWD   = "#56B4E9"   # skyblue
DT_FWD   = "#F0E442"   # yellow

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans",
                        "Nimbus Sans", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

rows = list(csv.DictReader(
    open(ROOT/"results_local/figure_data/figure_supp_a100_sustained.csv")))

# Slightly taller layout to make room for the legend below the panel
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(5.2, 2.3),
    gridspec_kw={"width_ratios": [1.5, 1.0]},
)
fig.subplots_adjust(bottom=0.30)  # space for the legend below

families = [r["family"] for r in rows]
n = len(families)
x = list(range(n))
bar_w = 0.35

hf_tok = [float(r["tok_s_hf"]) / float(r["total_s_hf"]) for r in rows]
hf_fwd = [float(r["fwd_s_hf"]) / float(r["total_s_hf"]) for r in rows]
dt_tok = [float(r["tok_s_dnatok"]) / float(r["total_s_hf"]) for r in rows]
dt_fwd = [float(r["fwd_s_dnatok"]) / float(r["total_s_hf"]) for r in rows]

# Panel a — stacked bars; legend placed BELOW the axes
b1 = ax1.bar([xi - bar_w/2 for xi in x], hf_tok, width=bar_w,
             color=HF_TOK, label="HF tokenisation")
b2 = ax1.bar([xi - bar_w/2 for xi in x], hf_fwd, width=bar_w,
             bottom=hf_tok, color=HF_FWD, label="HF forward")
b3 = ax1.bar([xi + bar_w/2 for xi in x], dt_tok, width=bar_w,
             color=DT_TOK, label="DNAtok tokenisation")
b4 = ax1.bar([xi + bar_w/2 for xi in x], dt_fwd, width=bar_w,
             bottom=dt_tok, color=DT_FWD, label="DNAtok forward")

# Speedup annotations — sit just above the tallest HF bar
for xi, r in zip(x, rows):
    spd = float(r["speedup_total"])
    top = max(1, hf_tok[xi] + hf_fwd[xi])
    ax1.annotate(f"{spd:.1f}x",
                 xy=(xi, top + 0.04),
                 ha="center", va="bottom",
                 fontsize=7.5, fontweight="bold",
                 color="0.15")

ax1.set_xticks(x)
ax1.set_xticklabels([f"{r['family']}\n@ {int(r['window_bp'])} bp" for r in rows])
ax1.set_ylabel("Wall-clock (normalised to HF total)")
ax1.set_ylim(0, 1.35)
ax1.set_title("A100 sustained: wall-clock breakdown",
              fontsize=7, loc="left", pad=2)
for s in ["top", "right"]:
    ax1.spines[s].set_visible(False)
ax1.tick_params(axis="x", length=0)

# Legend below panel a — horizontal, single row
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
           ncol=4, frameon=False, fontsize=6, handletextpad=0.4,
           columnspacing=1.2)

# Panel b — GPU utilisation
gu_hf = [float(r["gpu_util_hf"])     for r in rows]
gu_dt = [float(r["gpu_util_dnatok"]) for r in rows]
bw = 0.4

ax2.bar([xi - bw/2 for xi in x], gu_hf, width=bw, color="#888888",
        label="HF")
ax2.bar([xi + bw/2 for xi in x], gu_dt, width=bw, color=DT_TOK,
        label="DNAtok")

for xi, h, d in zip(x, gu_hf, gu_dt):
    ax2.annotate(f"{h:.0f}%", xy=(xi - bw/2, h + 2),
                 ha="center", va="bottom", fontsize=6)
    ax2.annotate(f"{d:.0f}%", xy=(xi + bw/2, d + 2),
                 ha="center", va="bottom", fontsize=6)

ax2.set_xticks(x)
ax2.set_xticklabels([r["family"] for r in rows])
ax2.set_ylabel("Mean GPU utilisation (%)")
ax2.set_ylim(0, 115)
ax2.axhline(100, ls=":", color="#cccccc", lw=0.5)
ax2.set_title("A100: GPU utilisation",
              fontsize=7, loc="left", pad=2)
ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 1.00),
           frameon=False, fontsize=6)
for s in ["top", "right"]:
    ax2.spines[s].set_visible(False)
ax2.tick_params(axis="x", length=0)

# Panel labels
for ax, lbl in [(ax1, "a"), (ax2, "b")]:
    ax.text(-0.10, 1.08, lbl, transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top", ha="left")

plt.tight_layout(pad=0.5)
fig.subplots_adjust(bottom=0.26)  # re-apply after tight_layout

out = ROOT/"overleaf_pkg/imgs/sup/SF5_a100_sustained.pdf"
plt.savefig(out, bbox_inches="tight", pad_inches=0.02)
print(f"wrote {out}")
plt.close()
