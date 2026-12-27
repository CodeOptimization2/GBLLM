# -*- coding: utf-8 -*-
"""Plot Paper v5 Fig. 13: n@k OPT (%) line chart across six backbone models.

Reads dataset,model,strategy,table_opt_percent from CSV (default: results/opt_summary.csv).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

STRATEGIES = ("1@1", "3@1", "3@3", "5@1", "20@1", "20@3", "20@5")
DATASETS = (("PIE-C++", "(a) C++ (O3)"), ("PIE-Python", "(b) Python"))
MODEL_STYLES = (
    ("CodeLlama-13B", "CodeLlama-13B", "#0072B2", "o", "-"),
    ("CodeLlama-34B", "CodeLlama-34B", "#D55E00", "s", "--"),
    ("GPT3", "GPT-3", "#009E73", "^", "-."),
    ("Gemini", "Gemini", "#AA4499", "D", ":"),
    ("DeepSeekV32Exp", "DeepSeek V3.2-EXP", "#B27900", "v", "--"),
    ("DeepSeekV32", "DeepSeek V3.2", "#333333", "P", "-"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path(__file__).parent / "results" / "opt_summary.csv",
    )
    parser.add_argument("--output-path", type=Path)
    parser.add_argument("--wspace", type=float, default=0.12)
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
    })

    df = pd.read_csv(args.dataset_path.expanduser())
    required = {"dataset", "model", "strategy", "table_opt_percent"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {args.dataset_path}: {sorted(missing)}")

    indexed = df.set_index(["dataset", "model", "strategy"])
    x = np.arange(len(STRATEGIES))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=True)
    for ax, (dataset, caption) in zip(axes, DATASETS):
        for model_key, label, color, marker, linestyle in MODEL_STYLES:
            vals = []
            for strat in STRATEGIES:
                key = (dataset, model_key, strat)
                if key not in indexed.index:
                    raise ValueError(f"Missing point {key} in {args.dataset_path}")
                vals.append(float(indexed.loc[key, "table_opt_percent"]))
            ax.plot(
                x,
                vals,
                label=label,
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=1.8,
                markersize=6.2,
                markerfacecolor="white",
                markeredgewidth=1.4,
            )
        ax.axvline(3.5, color="0.65", linestyle=":", linewidth=1.1)
        ax.set_xticks(x)
        ax.set_xticklabels(STRATEGIES, fontsize=10.5)
        ax.set_ylim(0, 102)
        ax.yaxis.set_major_locator(MultipleLocator(10))
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.tick_params(direction="in", top=True, right=True)
        ax.set_title(caption, y=-0.24, fontsize=12)

    axes[0].set_ylabel("OPT (%)", fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=6,
        frameon=False,
        bbox_to_anchor=(0.5, 0.99),
        fontsize=10,
        columnspacing=1.2,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.92])
    plt.subplots_adjust(wspace=args.wspace)

    if args.output_path:
        out = args.output_path.expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
        print(f"Saved Fig. 13 to: {out}")
    elif not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
