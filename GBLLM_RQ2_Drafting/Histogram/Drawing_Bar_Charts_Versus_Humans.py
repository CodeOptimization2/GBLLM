# -*- coding: utf-8 -*-
"""Plot Paper v5 Fig. 11: Top-1 NC/NO/NH/FH distribution for GBLLM and all baselines.

Backward-compatible with both:
  - Paper v5 full-baseline CSV (default: results/optimization_levels_summary.csv),
    plotting all 8 applicable baselines + GBLLM per language in stacked subplots.
  - Legacy 6-method CSV (Instruction, ICL, RAG, COT, SBLLM, GBLLM).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = ("NC", "NO", "NH", "FH")
BAR_STYLE = {
    "NC": {"color": "#FE7E0D", "hatch": "\\\\\\\\"},
    "NO": {"color": "#1BA1E2", "hatch": "||||"},
    "NH": {"color": "#8C564B", "hatch": "*"},
    "FH": {"color": "#66CC66", "hatch": "/////"},
}
PREFERRED_ORDER = (
    "Instruction",
    "ICL",
    "RAG",
    "COT",
    "AutoPatch",
    "FasterPy",
    "EffiSkill",
    "Effi-Learner",
    "SBLLM",
    "GBLLM",
)
DATASET_ALIASES = {
    "PIE_Cpp": "PIE_Cpp",
    "PIE-C++": "PIE_Cpp",
    "PIE-C++(O3)": "PIE_Cpp",
    "PIE_Py": "PIE_Py",
    "PIE-Python": "PIE_Py",
}


def load_plot_data(dataset_path: Path) -> dict:
    df = pd.read_csv(dataset_path)
    required = {"dataset", "method", *METRICS}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {dataset_path}: {', '.join(sorted(missing))}")

    df = df.copy()
    df["dataset"] = df["dataset"].map(lambda v: DATASET_ALIASES.get(str(v).strip(), str(v).strip()))
    duplicated = df.duplicated(subset=["dataset", "method"], keep=False)
    if duplicated.any():
        dup_pairs = df.loc[duplicated, ["dataset", "method"]].to_dict("records")
        raise ValueError(f"Duplicate dataset/method rows: {dup_pairs}")

    order_rank = {m: i for i, m in enumerate(PREFERRED_ORDER)}
    plot_data = {}
    for dataset in ("PIE_Cpp", "PIE_Py"):
        sub = df.loc[df["dataset"] == dataset].copy()
        if sub.empty:
            raise ValueError(f"No rows found for dataset '{dataset}' in {dataset_path}")
        sub["_rank"] = sub["method"].map(lambda m: order_rank.get(str(m), len(order_rank)))
        sub = sub.sort_values(["_rank", "method"], kind="stable")
        methods = sub["method"].astype(str).tolist()
        plot_data[dataset] = {
            "methods": methods,
            **{metric: sub[metric].astype(float).tolist() for metric in METRICS},
        }
    return plot_data


def plot_chart(dataset_path: Path, output_path: Path | None = None, no_show: bool = False):
    plot_data = load_plot_data(dataset_path)
    max_val = max(
        max(plot_data[ds][metric])
        for ds in ("PIE_Cpp", "PIE_Py")
        for metric in METRICS
    )
    ylim_top = max(75.0, float(np.ceil((max_val + 6.0) / 10.0) * 10.0))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 7.6), sharey=True)
    panels = (
        (ax1, "PIE_Cpp", "(a) Proportions of optimization levels on C++ (O3)."),
        (ax2, "PIE_Py", "(b) Proportions of optimization levels on Python."),
    )
    width = 0.19
    offsets = (-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width)

    for ax, ds_key, caption in panels:
        pdata = plot_data[ds_key]
        methods = pdata["methods"]
        x = np.arange(len(methods))
        for offset, metric in zip(offsets, METRICS):
            style = BAR_STYLE[metric]
            ax.bar(
                x + offset,
                pdata[metric],
                width,
                label=metric,
                color=style["color"],
                hatch=style["hatch"],
                edgecolor="white",
                linewidth=0.4,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=12)
        ax.set_ylim(0, ylim_top)
        ax.set_ylabel("Percentage (%)", fontsize=13)
        ax.yaxis.grid(True, linestyle="--", alpha=0.45)
        ax.set_axisbelow(True)
        ax.text(0.5, -0.22, caption, transform=ax.transAxes, ha="center", fontsize=13)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 0.99))
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    plt.subplots_adjust(hspace=0.38)

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved Fig. 11 to: {output_path}")
    elif not no_show:
        plt.show()
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path(__file__).parent / "results" / "optimization_levels_summary.csv",
        help="CSV with columns: dataset, method, NC, NO, NH, FH.",
    )
    parser.add_argument("--output-path", type=Path, help="Optional output image path.")
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.no_show:
        plt.switch_backend("Agg")
    dataset_path = args.dataset_path.expanduser()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"RQ2 histogram CSV not found: {dataset_path}")
    plot_chart(dataset_path, args.output_path.expanduser() if args.output_path else None, no_show=args.no_show)
