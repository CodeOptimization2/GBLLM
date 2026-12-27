# -*- coding: utf-8 -*-
"""Plot Paper v5 Fig. 12: Five-set Venn diagram of faster-than-human (FH) cases.

Five-set configuration:
  - PIE_Cpp: ICL, RAG, AutoPatch, SBLLM, GBLLM
  - PIE_Py:  ICL, RAG, Effi-Learner, SBLLM, GBLLM
Corner labels are derived directly from the plotted dictionary keys.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from venn import venn

V5_ORDER = {
    "PIE_Cpp": ("ICL", "RAG", "AutoPatch", "SBLLM", "GBLLM"),
    "PIE_Py": ("ICL", "RAG", "Effi-Learner", "SBLLM", "GBLLM"),
}
METHOD_ALIASES = {
    "icl": "ICL",
    "rag": "RAG",
    "cot": "COT",
    "direct": "Instruction",
    "instruction": "Instruction",
    "autopatch": "AutoPatch",
    "effilearner": "Effi-Learner",
    "effi-learner": "Effi-Learner",
    "fasterpy": "FasterPy",
    "effiskill": "EffiSkill",
    "sbllm": "SBLLM",
    "gbllm": "GBLLM",
}
DATASET_ALIASES = {
    "PIE_Cpp": "PIE_Cpp",
    "PIE-C++": "PIE_Cpp",
    "PIE-C++(O3)": "PIE_Cpp",
    "PIE_Py": "PIE_Py",
    "PIE-Python": "PIE_Py",
}
# Corner positions matching the 5-set layout produced by the `venn` library.
CORNER_POSITIONS = [
    (0.09, 0.69),  # Set 0 (left)
    (0.51, 0.95),  # Set 1 (top center)
    (0.99, 0.70),  # Set 2 (right)
    (0.80, 0.06),  # Set 3 (bottom right)
    (0.20, 0.06),  # Set 4 (bottom left)
]


def load_venn_sets(dataset_path: Path) -> tuple[dict, dict]:
    df = pd.read_csv(dataset_path)
    required = {"dataset", "method", "case_id"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {dataset_path}: {', '.join(sorted(missing))}")

    df = df.copy()
    df["dataset"] = df["dataset"].map(lambda v: DATASET_ALIASES.get(str(v).strip(), str(v).strip()))

    plot_sets = {}
    display_labels = {}
    for dataset in ("PIE_Cpp", "PIE_Py"):
        sub = df.loc[df["dataset"] == dataset].copy()
        ordered_keys = V5_ORDER[dataset]
        grouped = {k: set() for k in ordered_keys}
        for method, grp in sub.groupby("method"):
            canonical = METHOD_ALIASES.get(str(method).strip().lower(), str(method).strip())
            if canonical not in grouped:
                raise ValueError(
                    f"Unexpected method '{method}' (canonical '{canonical}') for {dataset}. "
                    f"Expected one of {ordered_keys}."
                )
            grouped[canonical] = set(grp["case_id"].tolist())
        plot_sets[dataset] = {k: grouped[k] for k in ordered_keys}
        display_labels[dataset] = list(ordered_keys)
    return plot_sets, display_labels


def main(dataset_path: Path, output_path: Path | None = None, no_show: bool = False):
    plot_sets, display_labels = load_venn_sets(dataset_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

    for ax, dataset, subtitle in (
        (ax1, "PIE_Cpp", "(a) C++ (O3)."),
        (ax2, "PIE_Py", "(b) Python."),
    ):
        venn(plot_sets[dataset], ax=ax, fontsize=22)
        for (x, y), label in zip(CORNER_POSITIONS, display_labels[dataset]):
            ax.text(x, y, label, transform=ax.transAxes, ha="center", va="center", fontsize=22, fontweight="bold")
        ax.text(0.5, -0.02, subtitle, transform=ax.transAxes, ha="center", fontsize=24)
        if ax.legend_ is not None:
            ax.legend_.remove()
        for text in ax.texts:
            if text.get_position() == (0.5, 0.15) and len(text.get_text()) >= 2:
                text.set_position((0.485, 0.165))

    plt.tight_layout()
    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none"})
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
        print(f"Saved Fig. 12 to: {output_path}")
    elif not no_show:
        plt.show()
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", required=True, type=Path, help="CSV with columns: dataset, method, case_id.")
    parser.add_argument("--output-path", type=Path, help="Optional output image path.")
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.no_show:
        plt.switch_backend("Agg")
    dataset_path = args.dataset_path.expanduser()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"RQ2 Venn CSV not found: {dataset_path}")
    main(dataset_path, args.output_path.expanduser() if args.output_path else None, no_show=args.no_show)
