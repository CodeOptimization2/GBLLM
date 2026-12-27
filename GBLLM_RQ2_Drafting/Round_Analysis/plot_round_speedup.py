# -*- coding: utf-8 -*-
"""Plot Paper v5 Fig. 9: Top-1/3/5 SP across guided rounds 1-4 (DeepSeek-V3.2-Exp).

Reads dataset,round,top_k,opt_pct,sp_pct from a CSV file (default:
results/round_speedup_data.csv) and renders a side-by-side two-panel line chart.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

LINE_STYLES = {
    1: {"label": "Top-1", "color": "#D62728", "linestyle": "-.", "marker": "s", "linewidth": 2},
    3: {"label": "Top-3", "color": "#1F77B4", "linestyle": "--", "marker": "D", "linewidth": 2},
    5: {"label": "Top-5", "color": "#FF7F0E", "linestyle": "-", "marker": "o", "linewidth": 2},
}
PANELS = (
    ("PIE-C++", "(a) C++ (O3).", (570, 750)),
    ("PIE-Python", "(b) Python.", (295, 317)),
)


def load_round_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"dataset", "round", "top_k", "sp_pct"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")
    return df


def plot_panel(ax, sub_df: pd.DataFrame, caption: str, ylabel: str):
    lines = []
    rounds = sorted(sub_df["round"].unique())
    for k in (1, 3, 5):
        k_df = sub_df.loc[sub_df["top_k"] == k].sort_values("round")
        if k_df.empty:
            raise ValueError(f"Missing top_k={k} rows for panel {caption}")
        style = LINE_STYLES[k]
        line, = ax.plot(
            k_df["round"],
            k_df["sp_pct"],
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            linewidth=style["linewidth"],
            markersize=8,
            markerfacecolor="white",
            markeredgecolor=style["color"],
            markeredgewidth=1.5,
            label=style["label"],
        )
        lines.append(line)

    ax.set_xlim(min(rounds) - 0.2, max(rounds) + 0.2)
    ax.set_xticks(rounds)
    ax.set_xlabel("Round", fontweight="bold")
    ax.set_ylabel(ylabel, fontweight="bold")
    ax.text(0.5, -0.38, caption, transform=ax.transAxes, ha="center", fontsize=16)
    ax.grid(True, linestyle="--", alpha=0.3, which="both")
    ax.tick_params(which="both", direction="in", top=True, right=True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path(__file__).parent / "results" / "round_speedup_data.csv",
    )
    parser.add_argument("--output-path", type=Path)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    if args.no_show:
        plt.switch_backend("Agg")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 12,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })

    df = load_round_data(args.dataset_path.expanduser())
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=False)

    legend_lines = None
    for ax, (dataset, caption, ylim) in zip(axes, PANELS):
        sub = df.loc[df["dataset"] == dataset]
        if sub.empty:
            raise ValueError(f"No rows for dataset '{dataset}' in {args.dataset_path}")
        legend_lines = plot_panel(ax, sub, caption, "Speedup Ratio (%)")
        ax.set_ylim(*ylim)

    fig.legend(
        legend_lines,
        ["Top-1", "Top-3", "Top-5"],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.34),
        ncol=3,
        frameon=True,
        fancybox=True,
        borderpad=0.4,
    )
    plt.tight_layout()
    plt.subplots_adjust(top=0.88, wspace=0.28)

    if args.output_path:
        out = args.output_path.expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved Fig. 9 to: {out}")
    elif not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
