# -*- coding: utf-8 -*-
"""Evaluate GBLLM n@k candidate/submission budgets (Paper v5 Sec. 7.2.2, Figs. 13-15).

Supports:
  - First-round budgets:  1@1, 3@1, 3@3, 5@1  (candidates from guided round 1)
  - Multi-round budgets: 20@1, 20@3, 20@5    (COT + rounds 1-3, Paper v5 Sec. 4.5
    early stopping and Sec. 6.7 nested Top-k selection with lexical deduplication)

Reuses early_stop_pool_size, lexical_dedup_key, and select_nested_dual_cot_sets
from GBLLM_RQ1/Statistical_Generation_Code_Data_RQ1.py (IO threshold = 1.0 with
legacy 1.0 -> 0.05 -> 0.0001 fallbacks). Supports both English-normalized headers
(`cot`, `epoch1..3`) and legacy headers (`SBLLM_cot_G5`, `Cot_*_Round1..3_G5`).

Outputs:
  - opt_summary.csv        (dataset, model, strategy, opt_count, n, table_opt_percent)
  - violin_summary.csv     (mean, median, Q1, Q3, p95, max, early_stop_count, OPT, COR)
  - violin_per_problem.csv (per-problem SP values for violin plotting)
"""

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "GBLLM_RQ1"))
from Statistical_Generation_Code_Data_RQ1 import (  # noqa: E402
    INVALID_TIME,
    PREDICTED_CORRECT_IO_THRESHOLD,
    STANDARD_CORRECT_IO_THRESHOLD,
    early_stop_pool_size,
    lexical_dedup_key,
    select_nested_dual_cot_sets,
)

STRATEGIES = {
    "1@1": (1, 1),
    "3@1": (3, 1),
    "3@3": (3, 3),
    "5@1": (5, 1),
    "20@1": (20, 1),
    "20@3": (20, 3),
    "20@5": (20, 5),
}
MODEL_ORDER = (
    "CodeLlama-13B",
    "CodeLlama-34B",
    "GPT3",
    "Gemini",
    "DeepSeekV32Exp",
    "DeepSeekV32",
)


def detect_prefixes(csv_path: Path) -> list[str]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    if all(f"{p}__Predict_Fast_code_1__Public_IO_pass_rate_(%)" in header for p in ("cot", "epoch1", "epoch2", "epoch3")):
        return ["cot", "epoch1", "epoch2", "epoch3"]
    for temp_tag in ("温13", "温1"):
        cand = ["SBLLM_cot_G5"] + [f"Cot_短NL_CFG_慢中快时间_{temp_tag}_轮{r}_G5" for r in (1, 2, 3)]
        if all(f"{p}__Predict_Fast_code_1__Public_IO_pass_rate_(%)" in header for p in cand):
            return cand
    legacy = ["SBLLM_cot_G5"] + [f"Cot_NL_CFG_SlowMidFastTime_Round{r}_G5" for r in (1, 2, 3)]
    if all(f"{p}__Predict_Fast_code_1__Public_IO_pass_rate_(%)" in header for p in legacy):
        return legacy
    raise ValueError(f"Could not detect COT + 3-round prefixes in {csv_path.name}")


def detect_key_column(header: list[str]) -> str:
    for col in ("PIE_idx", "SBLLM_idx", "1000_idx", "122029_idx", "submission_id_v0"):
        if col in header:
            return col
    return ""


def score_submission(submitted: list[int], priv_io: list[float], priv_tm: list[float], slow_tm: float):
    private_cands = []
    for threshold in (PREDICTED_CORRECT_IO_THRESHOLD, 0.05, 0.0001):
        private_cands = [
            idx for idx in submitted
            if math.isfinite(priv_io[idx]) and priv_io[idx] >= threshold
        ]
        if private_cands:
            break
    chosen = min(private_cands, key=lambda idx: priv_tm[idx] if math.isfinite(priv_tm[idx]) else math.inf) if private_cands else submitted[0]
    c_io, c_tm = priv_io[chosen], priv_tm[chosen]
    io_ok = math.isfinite(c_io) and c_io >= PREDICTED_CORRECT_IO_THRESHOLD
    if not (io_ok and math.isfinite(c_tm) and 0 < c_tm <= INVALID_TIME and c_tm < slow_tm):
        return 1.0, 0, int(io_ok)
    sp = round(float(slow_tm) / float(c_tm), 2)
    opt_rate = round((float(slow_tm) - float(c_tm)) / float(c_tm) * 100.0, 2)
    return sp, int(opt_rate > 10.0), 1


def select_first_round(pub_io: list[float], pub_tm: list[float], n_cand: int, k_sub: int) -> list[int]:
    if n_cand == k_sub:
        return list(range(n_cand))
    eligible = [i for i in range(n_cand) if math.isfinite(pub_io[i]) and pub_io[i] >= PREDICTED_CORRECT_IO_THRESHOLD]
    if not eligible:
        eligible = [i for i in range(n_cand) if math.isfinite(pub_io[i]) and pub_io[i] >= 0.05]
    if not eligible:
        return [0]
    ordered = sorted(eligible, key=lambda i: pub_tm[i] if math.isfinite(pub_tm[i]) else math.inf)
    return ordered[:k_sub]


def evaluate_file(dataset: str, model: str, csv_path: Path, language: str, early_stop: bool):
    prefixes = detect_prefixes(csv_path)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    key_col = detect_key_column(header)

    code_cols = [f"{p}__Predict_Fast_code_{i}" for p in prefixes for i in range(1, 6)]
    req = (["input__IO_pass_rate_(%)", "input__time(ms)"] + ([key_col] if key_col else []))
    for c in code_cols:
        req.extend([
            c,
            c + "__Public_IO_pass_rate_(%)",
            c + "__Public_time(ms)",
            c + "__IO_pass_rate_(%)",
            c + "__time(ms)",
        ])
    df = pd.read_csv(csv_path, usecols=req, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for c in req:
        if c == key_col or c in code_cols:
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

    slow_io = df["input__IO_pass_rate_(%)"].to_numpy(dtype=float)
    slow_tm = df["input__time(ms)"].to_numpy(dtype=float)
    pub_io_mat = df[[c + "__Public_IO_pass_rate_(%)" for c in code_cols]].to_numpy(dtype=float)
    pub_tm_mat = df[[c + "__Public_time(ms)" for c in code_cols]].to_numpy(dtype=float)
    priv_io_mat = df[[c + "__IO_pass_rate_(%)" for c in code_cols]].to_numpy(dtype=float)
    priv_tm_mat = df[[c + "__time(ms)" for c in code_cols]].to_numpy(dtype=float)
    code_mat = df[code_cols].to_numpy()
    pids = df[key_col].tolist() if key_col else list(range(len(df)))

    dedup_cache = {}

    def _key(raw):
        s = raw if isinstance(raw, str) else ""
        if s not in dedup_cache:
            dedup_cache[s] = lexical_dedup_key(s, language)
        return dedup_cache[s]

    sp_by_strat = {s: [] for s in STRATEGIES}
    opt_by_strat = {s: [] for s in STRATEGIES}
    cor_by_strat = {s: [] for s in STRATEGIES}
    stopped_by_strat = {s: 0 for s in STRATEGIES}
    per_problem_rows = []
    valid_n = 0

    for row_idx in range(len(df)):
        if not (math.isfinite(slow_io[row_idx]) and math.isfinite(slow_tm[row_idx])):
            continue
        if slow_io[row_idx] < STANDARD_CORRECT_IO_THRESHOLD or slow_tm[row_idx] <= 0 or slow_tm[row_idx] > INVALID_TIME:
            continue
        valid_n += 1
        pub_io_full = pub_io_mat[row_idx].tolist()
        pub_tm_full = pub_tm_mat[row_idx].tolist()
        priv_io_full = priv_io_mat[row_idx].tolist()
        priv_tm_full = priv_tm_mat[row_idx].tolist()

        # Round-1 candidates are indices 5..9
        r1_pub_io = pub_io_full[5:10]
        r1_pub_tm = pub_tm_full[5:10]
        r1_priv_io = priv_io_full[5:10]
        r1_priv_tm = priv_tm_full[5:10]

        # Multi-round cumulative pool with optional early stopping
        if early_stop:
            pool_size, stopped = early_stop_pool_size(pub_io_full, pub_tm_full, 3)
        else:
            pool_size, stopped = 20, False
        keys = [_key(code_mat[row_idx, c]) for c in range(pool_size)]
        nested_sets = select_nested_dual_cot_sets(pub_io_full[:pool_size], pub_tm_full[:pool_size], keys)

        for strat, (n_cand, k_sub) in STRATEGIES.items():
            if n_cand <= 5:
                submitted = select_first_round(r1_pub_io, r1_pub_tm, n_cand, k_sub)
                sp, opt, cor = score_submission(submitted, r1_priv_io, r1_priv_tm, slow_tm[row_idx])
                is_stopped = False
            else:
                submitted = nested_sets[k_sub]
                sp, opt, cor = score_submission(submitted, priv_io_full, priv_tm_full, slow_tm[row_idx])
                is_stopped = stopped
                stopped_by_strat[strat] += int(stopped)
            sp_by_strat[strat].append(sp)
            opt_by_strat[strat].append(opt)
            cor_by_strat[strat].append(cor)
            per_problem_rows.append({
                "dataset": dataset,
                "model": model,
                "strategy": strat,
                "problem_id": pids[row_idx],
                "sp": sp,
                "opt": opt,
                "io_correct": cor,
                "early_stopped": int(is_stopped),
            })

    opt_rows = []
    violin_rows = []
    for strat in STRATEGIES:
        sps = np.asarray(sp_by_strat[strat], dtype=float)
        opts = opt_by_strat[strat]
        cors = cor_by_strat[strat]
        opt_pct = round(sum(opts) / valid_n * 100.0, 2)
        cor_pct = round(sum(cors) / valid_n * 100.0, 2)
        mean_sp = float(statistics.mean(sps.tolist()))
        q1, med, q3, p95 = np.percentile(sps, [25, 50, 75, 95])
        opt_rows.append({
            "dataset": dataset,
            "model": model,
            "strategy": strat,
            "opt_count": int(sum(opts)),
            "n": valid_n,
            "table_opt_percent": opt_pct,
        })
        violin_rows.append({
            "dataset": dataset,
            "model": model,
            "strategy": strat,
            "n": valid_n,
            "mean_sp": mean_sp,
            "median_sp": float(med),
            "q1_sp": float(q1),
            "q3_sp": float(q3),
            "p95_sp": float(p95),
            "max_sp": float(np.max(sps)),
            "table_scaled_mean_sp": round(mean_sp * 100.0, 2),
            "io_correct_percent": cor_pct,
            "table_opt_percent": opt_pct,
            "early_stop_count": stopped_by_strat[strat],
        })
    return opt_rows, violin_rows, per_problem_rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="DATASET:MODEL=CSV_PATH (e.g., PIE-C++:DeepSeekV32=/path/to/PIE_Cpp_DeepSeekV32.csv). Repeat per model.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--early-stop", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main():
    args = parse_args()
    opt_all, violin_all, per_all = [], [], []
    for spec in args.input:
        if ":" not in spec or "=" not in spec:
            raise ValueError(f"Expected DATASET:MODEL=CSV_PATH, got: {spec}")
        left, path_str = spec.split("=", 1)
        dataset, model = left.split(":", 1)
        language = "cpp" if ("cpp" in dataset.lower() or "c++" in dataset.lower()) else "python"
        opt_r, vio_r, per_r = evaluate_file(
            dataset.strip(), model.strip(), Path(path_str).expanduser(), language, early_stop=args.early_stop
        )
        opt_all.extend(opt_r)
        violin_all.extend(vio_r)
        per_all.extend(per_r)
        print(f"[OK] {dataset.strip()} | {model.strip()} | early_stop={args.early_stop}")

    out_dir = args.output_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(opt_all).to_csv(out_dir / "opt_summary.csv", index=False, encoding="utf-8")
    pd.DataFrame(violin_all).to_csv(out_dir / "violin_summary.csv", index=False, encoding="utf-8")
    pd.DataFrame(per_all).to_csv(out_dir / "violin_per_problem.csv", index=False, encoding="utf-8")
    print(f"Saved OPT, violin summary, and per-problem CSVs to: {out_dir}")


if __name__ == "__main__":
    main()
