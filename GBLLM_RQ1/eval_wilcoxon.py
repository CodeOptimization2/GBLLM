# -*- coding: utf-8 -*-
"""Paired one-sided Wilcoxon signed-rank test for GBLLM vs. baselines (Paper v5 Table 2).

Compares GBLLM against each applicable baseline on paired per-problem metrics
(SP and OPT indicator SP > 1.1) using scipy.stats.wilcoxon(alternative='less').

Features:
  - Supports both English-normalized CSVs (e.g., cot, epoch1..3, direct, icl, rag,
    sbllm_epoch4, EffiLearner, FasterPy, AutoPatch, EffiSkill) and legacy CSVs
    with explicit prefixes.
  - Uses the exact Paper v5 Sec. 4.5 early stopping and Sec. 6.7 nested Top-k
    selection (Top-3 <= Top-5) with lexical deduplication and 1.0 -> 0.05 -> 0.0001
    pass-rate fallback.
  - Outputs BOTH raw p-values (p_raw) and Holm-corrected p-values (p_holm), plus
    rank-biserial effect size and win/tie/loss counts.
  - Table 2 star rule uses p_raw < alpha (default 0.05) across ALL applicable
    baselines (an unstarred result fails against at least one baseline).

Example:
  python eval_wilcoxon.py \\
    --gbllm-csv /path/to/PIE_Py_DeepSeekV32.csv \\
    --baseline-csv sbllm=/path/to/PIE_Py_DeepSeekV32_SBLLM.csv \\
    --baseline-csv EffiLearner=/path/to/PIE_Py_DeepSeekV32__EffiLearner.csv \\
    --baseline-csv FasterPy=/path/to/PIE_Py_DeepSeekV32__FasterPy.csv \\
    --baseline-csv EffiSkill=/path/to/PIE_Py_DeepSeekV32__EffiSkill.csv \\
    --key-column PIE_idx \\
    --language python \\
    --output-csv wilcoxon_results.csv \\
    --summary-json wilcoxon_summary.json
"""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from Statistical_Generation_Code_Data_RQ1 import (
    INVALID_TIME,
    PREDICTED_CORRECT_IO_THRESHOLD,
    STANDARD_CORRECT_IO_THRESHOLD,
    early_stop_pool_size,
    lexical_dedup_key,
    select_nested_dual_cot_sets,
)

ALPHA = 0.05
PROMPT_METHODS = ("direct", "icl", "rag", "cot")


def normalize_id(value):
    x = Decimal(str(value).strip())
    if not x.is_finite() or x != x.to_integral_value():
        raise ValueError(f"Invalid problem index: {value!r}")
    return int(x)


def detect_language(path_str, explicit="auto"):
    if explicit in ("python", "cpp"):
        return explicit
    lower = path_str.lower()
    return "cpp" if ("cpp" in lower or "c++" in lower) else "python"


def read_header(csv_path: Path):
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f))


def detect_gbllm_prefixes(header):
    """Detect (cot_prefix, round1_prefix, round2_prefix, round3_prefix)."""
    if all(f"{p}__Predict_Fast_code_1__Public_IO_pass_rate_(%)" in header for p in ("cot", "epoch1", "epoch2", "epoch3")):
        return ["cot", "epoch1", "epoch2", "epoch3"]
    legacy = [
        "SBLLM_cot_G5",
        "Cot_NL_CFG_SlowMidFastTime_Round1_G5",
        "Cot_NL_CFG_SlowMidFastTime_Round2_G5",
        "Cot_NL_CFG_SlowMidFastTime_Round3_G5",
    ]
    if all(f"{p}__Predict_Fast_code_1__Public_IO_pass_rate_(%)" in header for p in legacy):
        return legacy
    raise ValueError(
        "Could not auto-detect GBLLM prefixes. Pass --gbllm-prefixes cot,epoch1,epoch2,epoch3 explicitly."
    )


def detect_baseline_methods(header, label):
    """Map baseline CSV to {method_name: column_prefix}."""
    prefixes = sorted({
        c.split("__Predict_Fast_code_")[0]
        for c in header
        if re.search(r"__Predict_Fast_code_[1-5]__IO_pass_rate_", c)
    })
    if label.lower() in ("sbllm_bundle", "sbllm", "five_baselines"):
        methods = {}
        for m in PROMPT_METHODS:
            for cand in (m, f"SBLLM_{m}_G5"):
                if cand in prefixes:
                    methods[m.upper() if m != "direct" else "Instruction"] = cand
                    break
        sbllm_rounds = [p for p in prefixes if re.fullmatch(r"(?:sbllm_epoch|SBLLM_sbllm_轮|SBLLM_sbllm_Round)\d+(?:_G5)?", p)]
        if sbllm_rounds:
            last = max(sbllm_rounds, key=lambda p: int(re.findall(r"\d+", p)[0]))
            methods["SBLLM"] = last
        if methods:
            return methods
    # Single specialized baseline (EffiLearner, FasterPy, AutoPatch, EffiSkill)
    matched = [p for p in prefixes if p.lower().startswith(label.lower())]
    if len(matched) == 1:
        return {label: matched[0]}
    if len(prefixes) == 1:
        return {label: prefixes[0]}
    raise ValueError(f"Could not uniquely detect baseline prefixes for '{label}'. Found: {prefixes}")


def load_indexed_frame(csv_path: Path, required_cols, key_column: str):
    header = read_header(csv_path)
    missing = [c for c in required_cols if c not in header]
    if missing:
        raise ValueError(f"{csv_path.name} missing columns: {missing[:10]}")
    df = pd.read_csv(csv_path, usecols=required_cols, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df[key_column] = df[key_column].map(normalize_id)
    for col in required_cols:
        if col == key_column or re.search(r"__Predict_Fast_code_[1-5]$", col):
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df = df.drop_duplicates(key_column, keep="first").set_index(key_column).sort_index()
    return df


def compute_gbllm_speedups(df, prefixes, top_k, language, early_stop=True):
    round_num = len(prefixes) - 1
    code_cols = [f"{p}__Predict_Fast_code_{i}" for p in prefixes for i in range(1, 6)]
    pub_io_cols = [c + "__Public_IO_pass_rate_(%)" for c in code_cols]
    pub_time_cols = [c + "__Public_time(ms)" for c in code_cols]
    priv_io_cols = [c + "__IO_pass_rate_(%)" for c in code_cols]
    priv_time_cols = [c + "__time(ms)" for c in code_cols]

    code_mat = df[code_cols].to_numpy()
    pub_io_mat = df[pub_io_cols].to_numpy(dtype=float)
    pub_time_mat = df[pub_time_cols].to_numpy(dtype=float)
    priv_io_mat = df[priv_io_cols].to_numpy(dtype=float)
    priv_time_mat = df[priv_time_cols].to_numpy(dtype=float)
    slow_io = df["input__IO_pass_rate_(%)"].to_numpy(dtype=float)
    slow_time = df["input__time(ms)"].to_numpy(dtype=float)

    cache = {}

    def _key(code):
        raw = code if isinstance(code, str) else ""
        if raw not in cache:
            cache[raw] = lexical_dedup_key(raw, language)
        return cache[raw]

    out = np.full(len(df), np.nan, dtype=float)
    for row_idx in range(len(df)):
        if not (math.isfinite(slow_io[row_idx]) and math.isfinite(slow_time[row_idx])):
            continue
        if slow_io[row_idx] < STANDARD_CORRECT_IO_THRESHOLD or slow_time[row_idx] <= 0 or slow_time[row_idx] > INVALID_TIME:
            continue
        pub_io_full = pub_io_mat[row_idx].tolist()
        pub_time_full = pub_time_mat[row_idx].tolist()
        pool_size, _ = early_stop_pool_size(pub_io_full, pub_time_full, round_num) if early_stop else (len(pub_io_full), False)

        pub_io = pub_io_full[:pool_size]
        pub_time = pub_time_full[:pool_size]
        keys = [_key(code_mat[row_idx, c]) for c in range(pool_size)]
        submitted = select_nested_dual_cot_sets(pub_io, pub_time, keys)[top_k]

        private_cands = []
        for threshold in (PREDICTED_CORRECT_IO_THRESHOLD, 0.05, 0.0001):
            private_cands = [
                idx for idx in submitted
                if math.isfinite(priv_io_mat[row_idx, idx]) and priv_io_mat[row_idx, idx] >= threshold
            ]
            if private_cands:
                break
        if not private_cands:
            out[row_idx] = 1.0
            continue
        chosen = min(private_cands, key=lambda idx: priv_time_mat[row_idx, idx])
        c_io = priv_io_mat[row_idx, chosen]
        c_time = priv_time_mat[row_idx, chosen]
        if not (math.isfinite(c_io) and math.isfinite(c_time)):
            out[row_idx] = 1.0
        elif c_io < PREDICTED_CORRECT_IO_THRESHOLD or c_time <= 0 or c_time > INVALID_TIME or c_time >= slow_time[row_idx]:
            out[row_idx] = 1.0
        else:
            out[row_idx] = round(float(slow_time[row_idx]) / float(c_time), 2)
    return pd.Series(out, index=df.index)


def compute_baseline_speedups(df, prefix, top_k):
    """For baselines, evaluate Top-k over the first k generated candidates."""
    priv_io_cols = [f"{prefix}__Predict_Fast_code_{i}__IO_pass_rate_(%)" for i in range(1, top_k + 1)]
    priv_time_cols = [f"{prefix}__Predict_Fast_code_{i}__time(ms)" for i in range(1, top_k + 1)]
    priv_io_mat = df[priv_io_cols].to_numpy(dtype=float)
    priv_time_mat = df[priv_time_cols].to_numpy(dtype=float)
    slow_io = df["input__IO_pass_rate_(%)"].to_numpy(dtype=float)
    slow_time = df["input__time(ms)"].to_numpy(dtype=float)

    out = np.full(len(df), np.nan, dtype=float)
    for row_idx in range(len(df)):
        if not (math.isfinite(slow_io[row_idx]) and math.isfinite(slow_time[row_idx])):
            continue
        if slow_io[row_idx] < STANDARD_CORRECT_IO_THRESHOLD or slow_time[row_idx] <= 0 or slow_time[row_idx] > INVALID_TIME:
            continue
        cands = []
        for threshold in (PREDICTED_CORRECT_IO_THRESHOLD, 0.05, 0.0001):
            cands = [
                idx for idx in range(top_k)
                if math.isfinite(priv_io_mat[row_idx, idx]) and priv_io_mat[row_idx, idx] >= threshold
            ]
            if cands:
                break
        chosen = min(cands, key=lambda idx: priv_time_mat[row_idx, idx]) if cands else 0
        c_io = priv_io_mat[row_idx, chosen]
        c_time = priv_time_mat[row_idx, chosen]
        if not (math.isfinite(c_io) and math.isfinite(c_time)):
            out[row_idx] = 1.0
        elif c_io < PREDICTED_CORRECT_IO_THRESHOLD or c_time <= 0 or c_time > INVALID_TIME or c_time >= slow_time[row_idx]:
            out[row_idx] = 1.0
        else:
            out[row_idx] = round(float(slow_time[row_idx]) / float(c_time), 2)
    return pd.Series(out, index=df.index)


def run_wilcoxon_pair(baseline_series: pd.Series, gbllm_series: pd.Series, metric: str):
    aligned = pd.concat([baseline_series.rename("b"), gbllm_series.rename("g")], axis=1).dropna()
    if aligned.empty:
        raise ValueError("No valid paired tasks remain for Wilcoxon test.")
    a = aligned["b"].to_numpy(dtype=float)
    b = aligned["g"].to_numpy(dtype=float)
    if metric == "OPT":
        a = (a > 1.1).astype(int)
        b = (b > 1.1).astype(int)
        diff = a - b
    else:
        diff = np.rint(a * 100).astype(np.int64) - np.rint(b * 100).astype(np.int64)

    nonzero = int(np.count_nonzero(diff))
    if nonzero:
        stat, p_raw = wilcoxon(diff, alternative="less", zero_method="wilcox", correction=False, method="auto")
        effect = 1.0 - 2.0 * float(stat) / (nonzero * (nonzero + 1) / 2.0)
    else:
        stat, p_raw, effect = 0.0, 1.0, 0.0
    return {
        "n_paired": int(len(aligned)),
        "nonzero_pairs": nonzero,
        "baseline_mean": float(a.mean()),
        "gbllm_mean": float(b.mean()),
        "mean_delta": float(b.mean() - a.mean()),
        "statistic": float(stat),
        "p_raw": float(p_raw),
        "rank_biserial": float(effect),
        "gbllm_wins": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
        "gbllm_losses": int((diff > 0).sum()),
    }


def apply_holm(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["top_k"], r["metric"])].append(r)
    for group in groups.values():
        m = len(group)
        running_max = 0.0
        for rank, r in enumerate(sorted(group, key=lambda x: x["p_raw"])):
            running_max = min(1.0, max(running_max, (m - rank) * r["p_raw"]))
            r["p_holm"] = running_max
            r["significant_raw"] = r["p_raw"] < ALPHA
            r["significant_holm"] = running_max < ALPHA


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run paired one-sided Wilcoxon tests for GBLLM vs. applicable baselines (Paper v5 Table 2)."
    )
    parser.add_argument("--gbllm-csv", type=Path, required=True, help="GBLLM result CSV path.")
    parser.add_argument(
        "--gbllm-prefixes",
        help="Optional comma-separated COT + guided round prefixes (default: auto-detect).",
    )
    parser.add_argument(
        "--baseline-csv",
        action="append",
        required=True,
        help="LABEL=PATH for each baseline CSV (e.g., sbllm=/path/to/sbllm.csv). Repeat for multiple files.",
    )
    parser.add_argument("--key-column", default="PIE_idx", help="Shared problem-ID column (default: PIE_idx).")
    parser.add_argument("--language", choices=["auto", "python", "cpp"], default="auto")
    parser.add_argument(
        "--early-stop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply Paper v5 Sec. 4.5 early stopping to GBLLM (default: True).",
    )
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance threshold (default: 0.05).")
    parser.add_argument("--output-csv", type=Path, help="Optional output CSV path for pairwise results.")
    parser.add_argument("--summary-json", type=Path, help="Optional output JSON path including Table 2 star flags.")
    return parser.parse_args()


def main():
    global ALPHA
    args = parse_args()
    ALPHA = args.alpha
    language = detect_language(str(args.gbllm_csv), args.language)

    gb_header = read_header(args.gbllm_csv)
    gb_prefixes = (
        [p.strip() for p in args.gbllm_prefixes.split(",") if p.strip()]
        if args.gbllm_prefixes
        else detect_gbllm_prefixes(gb_header)
    )
    gb_req = [args.key_column, "input__IO_pass_rate_(%)", "input__time(ms)"]
    for p in gb_prefixes:
        for i in range(1, 6):
            base = f"{p}__Predict_Fast_code_{i}"
            gb_req.extend([
                base,
                base + "__Public_IO_pass_rate_(%)",
                base + "__Public_time(ms)",
                base + "__IO_pass_rate_(%)",
                base + "__time(ms)",
            ])
    gb_df = load_indexed_frame(args.gbllm_csv, gb_req, args.key_column)

    gb_sp = {k: compute_gbllm_speedups(gb_df, gb_prefixes, k, language, early_stop=args.early_stop) for k in (1, 3, 5)}

    pairwise_rows = []
    for spec in args.baseline_csv:
        if "=" not in spec:
            raise ValueError(f"Expected LABEL=PATH for --baseline-csv, got: {spec}")
        label, path_str = spec.split("=", 1)
        b_path = Path(path_str).expanduser()
        b_header = read_header(b_path)
        methods = detect_baseline_methods(b_header, label.strip())
        for method_name, prefix in methods.items():
            # EffiLearner may have only G1 or up to G5; cap cleanly at available columns.
            available_k = [
                k for k in (1, 3, 5)
                if all(f"{prefix}__Predict_Fast_code_{i}__IO_pass_rate_(%)" in b_header for i in range(1, k + 1))
            ]
            max_i = max(available_k) if available_k else 1
            b_req = [args.key_column, "input__IO_pass_rate_(%)", "input__time(ms)"]
            for i in range(1, max_i + 1):
                base = f"{prefix}__Predict_Fast_code_{i}"
                b_req.extend([base + "__IO_pass_rate_(%)", base + "__time(ms)"])
            b_df = load_indexed_frame(b_path, b_req, args.key_column)
            for top_k in (1, 3, 5):
                eff_k = top_k if top_k in available_k else max_i
                b_sp = compute_baseline_speedups(b_df, prefix, eff_k)
                for metric in ("OPT", "SP"):
                    stats = run_wilcoxon_pair(b_sp, gb_sp[top_k], metric)
                    pairwise_rows.append({
                        "baseline": method_name,
                        "top_k": top_k,
                        "baseline_effective_k": eff_k,
                        "metric": metric,
                        **stats,
                    })

    apply_holm(pairwise_rows)

    # Paper v5 Table 2 star rule: p_raw < alpha against EVERY applicable baseline.
    star_summary = []
    for top_k in (1, 3, 5):
        for metric in ("OPT", "SP"):
            sub = [r for r in pairwise_rows if r["top_k"] == top_k and r["metric"] == metric]
            star_raw = bool(sub) and all(r["significant_raw"] for r in sub)
            star_holm = bool(sub) and all(r["significant_holm"] for r in sub)
            max_p_raw = max((r["p_raw"] for r in sub), default=1.0)
            max_p_holm = max((r["p_holm"] for r in sub), default=1.0)
            star_summary.append({
                "top_k": top_k,
                "metric": metric,
                "num_baselines": len(sub),
                "star_p_raw": star_raw,
                "max_p_raw": max_p_raw,
                "star_p_holm": star_holm,
                "max_p_holm": max_p_holm,
            })

    print(f"Table 2 star summary (criterion: p_raw < {ALPHA} vs. every applicable baseline):")
    for item in star_summary:
        mark = "*" if item["star_p_raw"] else ""
        print(
            f"  Top-{item['top_k']} {item['metric']:3s} | baselines={item['num_baselines']} "
            f"| star(p_raw)={'YES (*)' if mark else 'NO ':7s} (max p_raw={item['max_p_raw']:.4g}) "
            f"| max p_holm={item['max_p_holm']:.4g}"
        )

    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(pairwise_rows).to_csv(args.output_csv, index=False, encoding="utf-8")
        print(f"Saved pairwise results to: {args.output_csv}")

    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "gbllm_csv": str(args.gbllm_csv),
            "language": language,
            "early_stop": args.early_stop,
            "alpha": ALPHA,
            "star_criterion": "p_raw < alpha vs. every applicable baseline",
            "star_summary": star_summary,
            "pairwise": pairwise_rows,
        }
        args.summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved summary JSON to: {args.summary_json}")


if __name__ == "__main__":
    main()
