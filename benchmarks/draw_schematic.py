#!/usr/bin/env python3
"""Generate the F1a schematic of the DNAtok pipeline.

Renders a matplotlib-only diagram that can be combined with the data panels
as part of Figure 1. Five labelled boxes (CPU sequences, pinned ASCII, H2D,
GPU LUT lookup, embedding gather) plus annotation arrows showing where each
of the four opt-in optimisations slots into the flow.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from make_publication_figures import nature_style


def draw_pipeline(ax: mpl.axes.Axes) -> None:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.set_aspect("equal")
    ax.axis("off")

    cpu_color = "#dde8f5"
    pcie_color = "#ffe6cc"
    gpu_color = "#d6efd6"
    opt_color = "#fff2a8"

    # Boxes
    boxes = [
        (0.4, 2.0, 1.6, 1.0, "DNA strings\n(host)", cpu_color),
        (2.4, 2.0, 1.6, 1.0, "pinned\nASCII bytes", cpu_color),
        (4.4, 2.0, 1.4, 1.0, "PCIe H2D", pcie_color),
        (6.2, 2.0, 1.6, 1.0, "device LUT\n(256 / k-mer)", gpu_color),
        (8.2, 2.0, 1.6, 1.0, "embedding\ngather", gpu_color),
    ]
    for x, y, w, h, txt, color in boxes:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05", linewidth=0.6,
            facecolor=color, edgecolor="#555555"))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=7, weight="bold")

    # Arrows between boxes
    arrow_kwargs = dict(arrowstyle="->", color="#444444", linewidth=0.7,
                        mutation_scale=8)
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2]
        x2 = boxes[i + 1][0]
        y = boxes[i][1] + boxes[i][3] / 2
        ax.annotate("", xy=(x2 - 0.02, y), xytext=(x1 + 0.02, y),
                    arrowprops=arrow_kwargs)

    # CPU / GPU regions
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.2, 1.85), 3.9, 1.30, boxstyle="round,pad=0.05",
        linewidth=0.4, facecolor="none", edgecolor="#7a7a7a", linestyle="--"))
    ax.text(2.15, 3.2, "host (CPU)", ha="center", va="bottom",
            fontsize=6, color="#7a7a7a")
    ax.add_patch(mpatches.FancyBboxPatch(
        (6.0, 1.85), 4.0, 1.30, boxstyle="round,pad=0.05",
        linewidth=0.4, facecolor="none", edgecolor="#7a7a7a", linestyle="--"))
    ax.text(8.0, 3.2, "device (GPU)", ha="center", va="bottom",
            fontsize=6, color="#7a7a7a")

    # Optimisation annotations (where each opt slots in)
    opts = [
        # (slot_x, slot_y, label, target_x, target_y)
        (3.2, 1.5, "+ 2-bit pack\n(4 bp / byte)", 4.0, 2.5),
        (3.2, 0.7, "+ uint8 IDs\n(vocab ≤ 256)", 5.1, 2.0),
        (7.0, 0.7, "+ CUDA graph\nstatic capture", 7.2, 2.0),
        (8.2, 1.5, "+ Triton fused\nbyte→id→gather", 8.6, 2.5),
    ]
    for ox, oy, label, tx, ty in opts:
        ax.add_patch(mpatches.FancyBboxPatch(
            (ox, oy - 0.35), 1.7, 0.7, boxstyle="round,pad=0.04",
            linewidth=0.5, facecolor=opt_color, edgecolor="#a08000"))
        ax.text(ox + 0.85, oy, label, ha="center", va="center",
                fontsize=6, weight="bold")
        ax.annotate("", xy=(tx, ty), xytext=(ox + 0.85, oy + 0.35),
                    arrowprops=dict(arrowstyle="->", color="#a08000",
                                    linewidth=0.6, linestyle="--",
                                    mutation_scale=6))

    # Title above
    ax.text(5.0, 4.5, "DNAtok pipeline (and its four opt-in fast paths)",
            ha="center", va="center", fontsize=9, weight="bold")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("results_hpc/figures_pub"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    nature_style()
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 3.6))
    draw_pipeline(ax)
    plt.tight_layout()
    fig.savefig(args.out_dir / "F1a_schematic.pdf")
    fig.savefig(args.out_dir / "F1a_schematic.png", dpi=300)
    plt.close(fig)
    print(f"Wrote schematic to {args.out_dir}/F1a_schematic.pdf")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
