# -*- coding: utf-8 -*-
"""Analyze DeepSeek-V3.2 token usage for Paper v5 Tables 4 and 5 (pure stdlib).

Reads the released English-normalized DeepSeek-V3.2 CSV files (main experiments,
specialized baselines, and merged 8-variant RQ3 ablation CSVs) and reproduces:
  1. table4_token_usage_deepseek_v32.csv  (51 dataset x method/variant rows)
  2. table5_gbllm_stage_usage_deepseek_v32.csv  (3 datasets x 5 stages + Total)
  3. usage_missing_records_deepseek_v32.csv  (missing/partial per-call usage rows)

Accounting Protocol (Paper v5 Sec. 7.4):
  - Parses per-call JSON `usage` metadata returned by the LLM API.
  - Validates numeric fields recursively (including nested cache/reasoning details)
    without adding nested subfields back to parent prompt/completion/total counts.
  - Verifies prompt_tokens + completion_tokens == total_tokens whenever all three
    fields are present, and reconciles summed per-call usages against `*_usage_total`.
  - Charges shared initial COT independently to COT, SBLLM, GBLLM, and all 8 ablations.
  - Counts only actually executed iterations for SBLLM.
  - Uses the full 3-round GBLLM budget (21 calls/task: 5 COT + 1 functional desc +
    3 x 5 guided generations) without subtracting hypothetical early-stopping savings.
  - Reports EffiSkill as aggregate-only (`EffiSkill__usage_total`).

Example:
  python analyze_token_usage.py \\
    --data-root /path/to/downloaded_deepseek_v32_csvs \\
    --output-dir results
"""

import argparse
import csv
import json
import math
from decimal import Decimal
from pathlib import Path

csv.field_size_limit(2147483647)

METRICS = ("prompt_tokens", "completion_tokens", "total_tokens")
DATASET_ORDER = ("PIE-Python", "PIE-C++(O3)", "PPIE-Python")
DATASET_KEY_CANDIDATES = {
    "PIE-Python": ("PIE_idx", "SBLLM_idx"),
    "PIE-C++(O3)": ("SBLLM_idx", "PIE_idx"),
    "PPIE-Python": ("1000_idx", "122029_idx"),
}

ABLATIONS = (
    ("ablation_delete_nl", "w/o Functional NL Guidance", False, "Code_Function_Description__usage_1"),
    ("ablation_delete_io", "w/o Functional I/O Guidance", True, "ablation_delete_io_Code_Function_Description__usage_1"),
    ("ablation_delete_cfg", "w/o Efficiency Guidance", True, "Code_Function_Description__usage_1"),
    ("ablation_full_cfg", "Replace Effi-CFG with CFG", True, "Code_Function_Description__usage_1"),
    ("ablation_random_cfg", "Replace with Random Effi-CFG", True, "Code_Function_Description__usage_1"),
    ("ablation_delete_time", "w/o Target & Historical Runtimes", True, "Code_Function_Description__usage_1"),
    ("ablation_delete_trajectory", "w/o Dynamic Trajectory", True, "Code_Function_Description__usage_1"),
    ("ablation_delete_all", "w/o All Guidance", False, None),
)

METHOD_ORDER = [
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
    *(label for _, label, _, _ in ABLATIONS),
]


def normalize_id(value: str) -> int:
    num = Decimal(value.strip())
    if not num.is_finite() or num != num.to_integral_value():
        raise ValueError(f"Problem index must be an integer, got: {value!r}")
    return int(num)


def merge_usage(total: dict, usage: dict) -> None:
    """Recursively accumulate numeric fields without double-counting nested details."""
    for key, value in usage.items():
        current = total.get(key)
        if value is None:
            total.setdefault(key, None)
        elif isinstance(value, dict):
            if current is None:
                total[key] = {}
            elif not isinstance(current, dict):
                raise ValueError(f"Inconsistent usage field type for {key!r}")
            merge_usage(total[key], value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Usage field {key!r} must be a finite non-negative number")
            if current is not None and (not isinstance(current, (int, float)) or isinstance(current, bool)):
                raise ValueError(f"Inconsistent usage field type for {key!r}")
            total[key] = (current or 0) + value
        else:
            raise ValueError(f"Non-accumulable usage field {key!r}: {type(value).__name__}")


def parse_usage(text: str, context: str):
    stripped = text.strip()
    if not stripped:
        return None
    try:
        obj = json.loads(stripped)
        if obj is None:
            return None
        if not isinstance(obj, dict):
            raise ValueError("usage JSON must be an object")
        merge_usage({}, obj)
        return obj or None
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{context}: {exc}") from exc


def core_tuple(usage):
    if not usage:
        return (None, None, None)
    return tuple(usage.get(k) for k in METRICS)


def infer_dataset(path: Path) -> str:
    name = path.name
    if name.startswith("PIE_Py_"):
        return "PIE-Python"
    if name.startswith("PIE_Cpp_"):
        return "PIE-C++(O3)"
    if name.startswith("DB_Py_") or name.startswith("PPIE_"):
        return "PPIE-Python"
    raise ValueError(f"Cannot infer dataset from filename: {path.name}")


def infer_role(header: list[str]) -> str:
    hset = set(header)
    if "ablation_delete_nl__usage_total" in hset and "ablation_delete_all__usage_total" in hset:
        return "ablation"
    if "GBLLM__usage_total" in hset and "epoch1__usage_1" in hset:
        return "gbllm"
    if "sbllm__usage_total" in hset and "direct__usage_total" in hset:
        return "sbllm"
    if "EffiLearner__usage_total" in hset:
        return "EffiLearner"
    if "EffiSkill__usage_total" in hset:
        return "EffiSkill"
    if "FasterPy__usage_total" in hset:
        return "FasterPy"
    if "AutoPatch__usage_total" in hset:
        return "AutoPatch"
    return ""


def discover_sources(data_root: Path) -> dict[tuple[str, str], Path]:
    """Scan data_root recursively and classify the 18 English-normalized DeepSeek-V3.2 CSVs."""
    found: dict[tuple[str, str], Path] = {}
    for path in sorted(data_root.rglob("*.csv")):
        if "DeepSeekV32" not in path.name:
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f), [])
        role = infer_role(header)
        if not role:
            continue
        ds = infer_dataset(path)
        key = (ds, role)
        if key in found:
            raise ValueError(
                f"Multiple CSVs matched {key}: {found[key]} and {path}. "
                "Point --data-root to a folder containing one copy of each exported CSV."
            )
        found[key] = path

    expected_keys = []
    for ds in DATASET_ORDER:
        special = "AutoPatch" if ds == "PIE-C++(O3)" else "FasterPy"
        for role in ("sbllm", "EffiLearner", "EffiSkill", special, "gbllm", "ablation"):
            expected_keys.append((ds, role))
    missing = [k for k in expected_keys if k not in found]
    if missing:
        raise FileNotFoundError(f"Missing expected exported DeepSeek-V3.2 CSVs: {missing}")
    return {k: found[k] for k in expected_keys}


def usage_cols(prefix: str, n: int = 5) -> list[str]:
    return [f"{prefix}__usage_{i}" for i in range(1, n + 1)]


def build_tasks(sources: dict[tuple[str, str], Path]) -> list[dict]:
    tasks = []
    for ds in DATASET_ORDER:
        cot = usage_cols("cot")
        nl = ["Code_Function_Description__usage_1"]

        # 4 prompt baselines + SBLLM
        sbllm_path = sources[(ds, "sbllm")]
        for method, stem in (
            ("Instruction", "direct"),
            ("ICL", "icl"),
            ("RAG", "rag"),
            ("COT", "cot"),
        ):
            tasks.append({
                "dataset": ds,
                "path": sbllm_path,
                "method": method,
                "total_col": f"{stem}__usage_total",
                "stages": [("candidate_generation", usage_cols(stem))],
                "expected_calls_per_task": 5,
                "fixed_5_call_scaling": True,
                "aggregate_only": False,
            })

        sbllm_stages = [("initial_cot", cot)] + [
            (f"sbllm_round_{r}", [f"sbllm_epoch{r}__round_gen_usage_{i}" for i in range(1, 6)])
            for r in range(1, 5)
        ]
        tasks.append({
            "dataset": ds,
            "path": sbllm_path,
            "method": "SBLLM",
            "total_col": "sbllm__usage_total",
            "stages": sbllm_stages,
            "expected_calls_per_task": None,
            "fixed_5_call_scaling": False,
            "aggregate_only": False,
        })

        # Specialized baselines
        special = "AutoPatch" if ds == "PIE-C++(O3)" else "FasterPy"
        for role, label in (
            ("EffiLearner", "Effi-Learner"),
            ("EffiSkill", "EffiSkill"),
            (special, special),
        ):
            path = sources[(ds, role)]
            if role == "EffiSkill":
                stages = [("full_pipeline_aggregate_only", [f"{role}__usage_total"])]
                exp_calls = None
                scale5 = False
                agg_only = True
            elif role == "EffiLearner":
                stages = [(f"iteration_{i}", [f"{role}__usage_{i}"]) for i in range(1, 6)]
                exp_calls = 5
                scale5 = True
                agg_only = False
            else:
                stages = [("candidate_generation", usage_cols(role))]
                exp_calls = 5
                scale5 = True
                agg_only = False
            tasks.append({
                "dataset": ds,
                "path": path,
                "method": label,
                "total_col": f"{role}__usage_total",
                "stages": stages,
                "expected_calls_per_task": exp_calls,
                "fixed_5_call_scaling": scale5,
                "aggregate_only": agg_only,
            })

        # GBLLM (full 3-round budget = 21 calls/task)
        gbllm_stages = [
            ("Initial COT", cot),
            ("Functional description", nl),
            ("Guided generation: round 1", usage_cols("epoch1")),
            ("Guided generation: round 2", usage_cols("epoch2")),
            ("Guided generation: round 3", usage_cols("epoch3")),
        ]
        tasks.append({
            "dataset": ds,
            "path": sources[(ds, "gbllm")],
            "method": "GBLLM",
            "total_col": "GBLLM__usage_total",
            "stages": gbllm_stages,
            "expected_calls_per_task": 21,
            "fixed_5_call_scaling": False,
            "aggregate_only": False,
        })

        # 8 RQ3 ablation variants
        abl_path = sources[(ds, "ablation")]
        for stem, label, has_nl, nl_col in ABLATIONS:
            stages = [("initial_cot", cot)]
            exp_calls = 20
            if has_nl and nl_col:
                stages.append(("functional_description", [nl_col]))
                exp_calls = 21
            for r in range(1, 4):
                stages.append((f"guided_round_{r}", usage_cols(f"{stem}_epoch{r}")))
            tasks.append({
                "dataset": ds,
                "path": abl_path,
                "method": label,
                "total_col": f"{stem}__usage_total",
                "stages": stages,
                "expected_calls_per_task": exp_calls,
                "fixed_5_call_scaling": False,
                "aggregate_only": False,
            })

    assert len(tasks) == 51, f"Expected 51 tasks, got {len(tasks)}"
    return tasks


def fmt_k(value):
    return "" if value is None else f"{value / 1000.0:.2f}"


def fmt_pct(value):
    return "" if value is None else f"{value:.2f}"


def analyze(data_root: Path, output_dir: Path) -> None:
    sources = discover_sources(data_root)
    tasks = build_tasks(sources)

    table4_rows = []
    table5_rows = []
    missing_rows = []
    dataset_ids: dict[str, set[int]] = {}
    reconciled_rows = 0

    by_path: dict[Path, list[dict]] = {}
    for t in tasks:
        by_path.setdefault(t["path"], []).append(t)

    for path, path_tasks in by_path.items():
        ds = path_tasks[0]["dataset"]
        with path.open("r", encoding="utf-8-sig", newline="") as fin:
            reader = csv.reader(fin)
            header = next(reader)
            if len(header) != len(set(header)):
                raise ValueError(f"Duplicate column names in {path}")
            col_idx = {c: i for i, c in enumerate(header)}

            key_col = next((c for c in DATASET_KEY_CANDIDATES[ds] if c in col_idx), None)
            if key_col is None:
                raise ValueError(f"Missing problem-index column in {path.name}; tried {DATASET_KEY_CANDIDATES[ds]}")

            needed = list(dict.fromkeys(
                [c for t in path_tasks for _, cols in t["stages"] for c in cols]
                + [t["total_col"] for t in path_tasks]
            ))
            missing_cols = [c for c in needed if c not in col_idx]
            if missing_cols:
                raise ValueError(f"{path.name} missing required usage columns: {missing_cols[:10]}")

            ids = []
            parsed = {c: [] for c in needed}
            key_i = col_idx[key_col]
            for row in reader:
                pid = normalize_id(row[key_i])
                ids.append(pid)
                for c in needed:
                    ci = col_idx[c]
                    raw = row[ci] if ci < len(row) else ""
                    parsed[c].append(parse_usage(raw, f"{path.name}:{c}:id={pid}"))

        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"{path.name} has empty or duplicate IDs in {key_col}")
        id_set = set(ids)
        if ds in dataset_ids and dataset_ids[ds] != id_set:
            raise ValueError(f"Problem-ID mismatch across files for {ds}")
        dataset_ids[ds] = id_set
        n = len(ids)

        for task in path_tasks:
            method = task["method"]
            agg_only = task["aggregate_only"]
            merged_per_task = [{} for _ in range(n)]
            valid_calls_per_task = [0] * n
            expected_calls_per_task = [0] * n
            has_field_gap = [False] * n
            total_valid_calls = 0

            stage_records = []
            for stage_name, cols in task["stages"]:
                s_sums = [0, 0, 0]
                s_any = [False, False, False]
                s_valid_calls = 0
                for i in range(n):
                    row_stage = {}
                    present_calls = 0
                    row_missing_cols = []
                    row_field_gaps = []
                    for c in cols:
                        u = parsed[c][i]
                        if u is not None:
                            merge_usage(row_stage, u)
                            merge_usage(merged_per_task[i], u)
                            present_calls += 1
                            gaps = [k for k in METRICS if u.get(k) is None]
                            if gaps:
                                row_field_gaps.append(f"{c}:{','.join(gaps)}")
                            vals = core_tuple(u)
                            if all(v is not None for v in vals) and vals[0] + vals[1] != vals[2]:
                                raise ValueError(f"prompt+completion != total at {path.name} id={ids[i]} col={c}: {vals}")
                        else:
                            row_missing_cols.append(c)

                    for m_idx, k in enumerate(METRICS):
                        v = row_stage.get(k)
                        if isinstance(v, (int, float)):
                            s_sums[m_idx] += v
                            s_any[m_idx] = True

                    s_valid_calls += present_calls
                    valid_calls_per_task[i] += present_calls
                    skipped = method == "SBLLM" and stage_name.startswith("sbllm_round_") and present_calls == 0
                    expected_calls_per_task[i] += 0 if skipped else len(cols)
                    has_field_gap[i] |= bool(row_field_gaps)
                    if not skipped and (row_missing_cols or row_field_gaps):
                        missing_rows.append({
                            "dataset": ds,
                            "model": "DeepSeek-V3.2",
                            "method": method,
                            "index_column": key_col,
                            "problem_id": ids[i],
                            "stage": stage_name,
                            "missing_calls": len(row_missing_cols),
                            "missing_columns": "; ".join(row_missing_cols),
                            "missing_fields": "; ".join(row_field_gaps),
                        })
                total_valid_calls += s_valid_calls
                stage_records.append((stage_name, len(cols), s_valid_calls, s_sums, s_any))

            # Reconcile per-call sums against existing aggregate column
            totals = parsed[task["total_col"]]
            m_sums = [0, 0, 0]
            m_any = [False, False, False]
            present_rows = 0
            partial_rows = 0
            for i in range(n):
                t_val = totals[i]
                if core_tuple(t_val) != core_tuple(merged_per_task[i]):
                    raise ValueError(
                        f"Total mismatch for {ds}/{method} id={ids[i]}: "
                        f"total_col={core_tuple(t_val)} vs merged={core_tuple(merged_per_task[i])}"
                    )
                vals = core_tuple(t_val)
                if all(v is not None for v in vals) and vals[0] + vals[1] != vals[2]:
                    raise ValueError(f"prompt+completion != total in aggregate {ds}/{method} id={ids[i]}: {vals}")
                if t_val is not None:
                    present_rows += 1
                    for m_idx, v in enumerate(vals):
                        if isinstance(v, (int, float)):
                            m_sums[m_idx] += v
                            m_any[m_idx] = True
                is_partial = (
                    (0 < valid_calls_per_task[i] < expected_calls_per_task[i])
                    or has_field_gap[i]
                    or (t_val is not None and any(v is None for v in vals))
                )
                partial_rows += int(is_partial)

            reconciled_rows += n
            p_sum, c_sum, t_sum = (m_sums[idx] if m_any[idx] else None for idx in range(3))
            scale5_ok = task["fixed_5_call_scaling"] and total_valid_calls > 0

            table4_rows.append({
                "dataset": ds,
                "model": "DeepSeek-V3.2",
                "method": method,
                "n": n,
                "present_rows": present_rows,
                "empty_rows": n - present_rows,
                "partial_rows": partial_rows,
                "valid_calls": "" if agg_only else total_valid_calls,
                "expected_calls_per_task": "" if task["expected_calls_per_task"] is None else task["expected_calls_per_task"],
                "prompt_tokens_sum": p_sum,
                "completion_tokens_sum": c_sum,
                "total_tokens_sum": t_sum,
                "mean_input_all_tasks_K": fmt_k(p_sum / n if p_sum is not None else None),
                "mean_output_all_tasks_K": fmt_k(c_sum / n if c_sum is not None else None),
                "mean_total_all_tasks_K": fmt_k(t_sum / n if t_sum is not None else None),
                "mean_input_present_tasks_K": fmt_k(p_sum / present_rows if (p_sum is not None and present_rows) else None),
                "mean_output_present_tasks_K": fmt_k(c_sum / present_rows if (c_sum is not None and present_rows) else None),
                "mean_total_present_tasks_K": fmt_k(t_sum / present_rows if (t_sum is not None and present_rows) else None),
                "mean_input_per_valid_call_x5_K": fmt_k(p_sum / total_valid_calls * 5 if (scale5_ok and p_sum is not None) else None),
                "mean_output_per_valid_call_x5_K": fmt_k(c_sum / total_valid_calls * 5 if (scale5_ok and c_sum is not None) else None),
                "mean_total_per_valid_call_x5_K": fmt_k(t_sum / total_valid_calls * 5 if (scale5_ok and t_sum is not None) else None),
                "aggregate_only": agg_only,
            })

            if method == "GBLLM":
                assert t_sum is not None and t_sum > 0
                for stage_name, calls_per_prob, s_valid, s_sums, _ in stage_records:
                    table5_rows.append({
                        "dataset": ds,
                        "stage": stage_name,
                        "calls_per_problem": calls_per_prob,
                        "n": n,
                        "valid_calls": s_valid,
                        "prompt_tokens_sum": s_sums[0],
                        "completion_tokens_sum": s_sums[1],
                        "total_tokens_sum": s_sums[2],
                        "avg_input_K": fmt_k(s_sums[0] / n),
                        "avg_output_K": fmt_k(s_sums[1] / n),
                        "avg_total_K": fmt_k(s_sums[2] / n),
                        "share_pct": fmt_pct(s_sums[2] / t_sum * 100.0),
                    })
                table5_rows.append({
                    "dataset": ds,
                    "stage": "Total",
                    "calls_per_problem": sum(r[1] for r in stage_records),
                    "n": n,
                    "valid_calls": total_valid_calls,
                    "prompt_tokens_sum": p_sum,
                    "completion_tokens_sum": c_sum,
                    "total_tokens_sum": t_sum,
                    "avg_input_K": fmt_k(p_sum / n),
                    "avg_output_K": fmt_k(c_sum / n),
                    "avg_total_K": fmt_k(t_sum / n),
                    "share_pct": "100.00",
                })

        print(f"[OK] {ds:12s} | {path.name} | n={n} | tasks={len(path_tasks)}", flush=True)

    ds_rank = {d: i for i, d in enumerate(DATASET_ORDER)}
    m_rank = {m: i for i, m in enumerate(METHOD_ORDER)}
    table4_rows.sort(key=lambda r: (ds_rank[r["dataset"]], m_rank[r["method"]]))
    table5_rows.sort(key=lambda r: ds_rank[r["dataset"]])

    output_dir.mkdir(parents=True, exist_ok=True)
    t4_path = output_dir / "table4_token_usage_deepseek_v32.csv"
    t5_path = output_dir / "table5_gbllm_stage_usage_deepseek_v32.csv"
    miss_path = output_dir / "usage_missing_records_deepseek_v32.csv"

    t4_cols = list(table4_rows[0].keys())
    with t4_path.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=t4_cols, lineterminator="\n")
        w.writeheader()
        w.writerows(table4_rows)

    t5_cols = list(table5_rows[0].keys())
    with t5_path.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=t5_cols, lineterminator="\n")
        w.writeheader()
        w.writerows(table5_rows)

    miss_cols = [
        "dataset", "model", "method", "index_column", "problem_id",
        "stage", "missing_calls", "missing_columns", "missing_fields",
    ]
    with miss_path.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=miss_cols, lineterminator="\n")
        w.writeheader()
        w.writerows(missing_rows)

    print(
        f"\nCompleted: {len(table4_rows)} Table 4 rows, {len(table5_rows)} Table 5 rows, "
        f"{len(missing_rows)} missing/partial records, {reconciled_rows} problem-method rows reconciled."
    )
    print(f"Outputs written to: {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root directory containing the 18 English-normalized DeepSeek-V3.2 CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "results",
        help="Directory to write table4, table5, and missing-usage CSV files (default: ./results).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    analyze(args.data_root.expanduser().resolve(), args.output_dir.expanduser().resolve())
