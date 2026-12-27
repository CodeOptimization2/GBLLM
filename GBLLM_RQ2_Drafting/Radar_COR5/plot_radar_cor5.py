# -*- coding: utf-8 -*-
"""Plot Paper v5 Fig. 10: Dual-panel COR@5 radar chart (GBLLM vs. SBLLM).

Reads dataset,model,method,cor5_pct from CSV (default: results/cor5_radar_data.csv).
By default uses distinct radial scales matching Paper v5 Fig. 10:
  - PIE-C++(O3): 20..100 (ticks 20, 40, 60, 80, 100)
  - PIE-Python:  60..100 (ticks 60, 70, 80, 90, 100)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ("CodeLlama-13B", "CodeLlama-34B", "Gemini", "ChatGPT", "DeepSeek")
DISPLAY_LABELS = ("CodeLlama\n13B", "CodeLlama\n34B", "Gemini", "ChatGPT", "DeepSeek")
METHODS = ("SBLLM", "GBLLM")
COLORS = {"SBLLM": "#1f77b4", "GBLLM": "#ff7f0e"}
MARKERS = {"SBLLM": "s", "GBLLM": "o"}


def load_radar_data(csv_path: Path) -> dict:
    df = pd.read_csv(csv_path)
    required = {"dataset", "model", "method", "cor5_pct"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")

    indexed = df.set_index(["dataset", "model", "method"])
    data = {}
    for dataset in ("PIE-C++", "PIE-Python"):
        data[dataset] = {}
        for method in METHODS:
            vals = []
            for model in MODELS:
                key = (dataset, model, method)
                if key not in indexed.index:
                    raise ValueError(f"Missing row in {csv_path}: {key}")
                val = float(indexed.loc[key, "cor5_pct"])
                if not 0.0 <= val <= 100.0:
                    raise ValueError(f"COR@5 value out of [0, 100] for {key}: {val}")
                vals.append(val)
            data[dataset][method] = vals
    return data


def draw_panel(ax, values: dict, caption: str, rlim: tuple, ticks: list[int]):
    angles = np.linspace(0, 2 * np.pi, len(MODELS), endpoint=False).tolist()
    angles_closed = angles + angles[:1]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles)
    ax.set_xticklabels(DISPLAY_LABELS)
    ax.set_ylim(*rlim)
    ax.yaxis.grid(False)
    ax.xaxis.grid(False)

    for tick in ticks:
        ax.plot(angles_closed, [tick] * len(angles_closed), color="0.77", linewidth=0.65, zorder=0)
    for angle in angles:
        ax.plot([angle, angle], [rlim[0], rlim[1]], color="0.82", linewidth=0.6, zorder=0)

    for method in METHODS:
        vals = values[method] + values[method][:1]
        ax.plot(
            angles_closed,
            vals,
            color=COLORS[method],
            marker=MARKERS[method],
            linewidth=1.9,
            markersize=4.8,
            linestyle="--" if method == "SBLLM" else "-",
            label=method,
            zorder=3,
        )
        ax.fill(angles_closed, vals, color=COLORS[method], alpha=0.075, zorder=2)

    ax.set_rlabel_position(0)
    ax.tick_params(axis="x", pad=10, labelsize=12)
    ax.set_yticklabels([])
    for tick in ticks:
        ax.annotate(
            str(tick),
            xy=(0, tick),
            xytext=(8, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=9,
            color="0.4",
            zorder=4,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.08),
        )
    ax.text(0.5, -0.27, caption, transform=ax.transAxes, ha="center", va="center", fontsize=12)
    for label, angle in zip(ax.get_xticklabels(), angles):
        x = np.sin(angle)
        label.set_horizontalalignment("center" if abs(x) < 0.1 else "left" if x > 0 else "right")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path(__file__).parent / "results" / "cor5_radar_data.csv",
    )
    parser.add_argument("--output-path", type=Path)
    parser.add_argument("--uniform-scale", action="store_true", help="Use [0, 100] on both panels.")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    if args.no_show:
        plt.switch_backend("Agg")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })

    data = load_radar_data(args.dataset_path.expanduser())
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), subplot_kw=dict(polar=True))
    fig.subplots_adjust(left=0.075, right=0.925, bottom=0.22, top=0.76, wspace=0.66)

    if args.uniform_scale:
        configs = (
            ("PIE-C++", "(a) C++ (O3).", (0, 100), [20, 40, 60, 80, 100]),
            ("PIE-Python", "(b) Python.", (0, 100), [20, 40, 60, 80, 100]),
        )
    else:
        configs = (
            ("PIE-C++", "(a) C++ (O3).", (0, 100), [20, 40, 60, 80, 100]),
            ("PIE-Python", "(b) Python.", (50, 100), [60, 70, 80, 90, 100]),
        )

    for ax, (ds, caption, rlim, ticks) in zip(axes, configs):
        draw_panel(ax, data[ds], caption, rlim, ticks)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.64, 0.985),
        fontsize=12,
        columnspacing=2.2,
        handlelength=2.5,
    )
    fig.text(0.065, 0.935, "Top-5 I/O correctness (%)", ha="left", fontsize=12)

    if args.output_path:
        out = args.output_path.expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
        print(f"Saved Fig. 10 to: {out}")
    elif not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
