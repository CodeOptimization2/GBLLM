import argparse
from pathlib import Path

import pandas as pd


def first_existing_column(dataframe, candidates, description):
    for column in candidates:
        if column in dataframe.columns:
            return column
    raise ValueError(f"Could not find {description}. Tried: {', '.join(candidates)}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Report the repository-level RQ4 optimization cases."
    )
    parser.add_argument(
        "--dataset-path",
        required=True,
        help="Path to the downloaded/generated PEACEXEC result CSV file.",
    )
    parser.add_argument(
        "--minimum-improvement",
        type=float,
        default=0.10,
        help="Minimum (T_orig - T_selected) / T_selected threshold for OPT (default: 0.10).",
    )
    return parser.parse_args()


def _parse_bool_series(series):
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def main():
    args = parse_args()
    dataset_path = Path(args.dataset_path).expanduser()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: {dataset_path}")

    full_dataframe = pd.read_csv(dataset_path)
    excluded_dataframe = full_dataframe.iloc[0:0]
    if "included_in_evaluation" in full_dataframe.columns:
        included_mask = _parse_bool_series(full_dataframe["included_in_evaluation"])
        excluded_dataframe = full_dataframe.loc[~included_mask].copy()
        dataframe = full_dataframe.loc[included_mask].copy()
    else:
        dataframe = full_dataframe.copy()

    id_column = first_existing_column(
        dataframe, ["case_id", "repo_unique_id", "Repo_Unique_ID"], "repository case-ID column"
    )
    repository_column = first_existing_column(
        dataframe, ["reponame", "repo_path", "repository"], "repository-name column"
    )
    original_time_column = first_existing_column(
        dataframe, ["input__time(us)"], "original execution-time column"
    )
    medium_time_column = first_existing_column(
        dataframe,
        ["epoch4__mid_time", "Cot_NL_CFG_SlowMidFast_Round4_Sorted_MidTime"],
        "medium-candidate execution-time column",
    )
    fast_time_column = first_existing_column(
        dataframe,
        ["epoch4__fast_time", "Cot_NL_CFG_SlowMidFast_Round4_Sorted_FastTime"],
        "fast-candidate execution-time column",
    )

    original_times = pd.to_numeric(dataframe[original_time_column], errors="coerce")
    candidate_times = pd.concat(
        [
            pd.to_numeric(dataframe[medium_time_column], errors="coerce"),
            pd.to_numeric(dataframe[fast_time_column], errors="coerce"),
        ],
        axis=1,
    )
    fastest_times = candidate_times.min(axis=1, skipna=True)
    valid = original_times.notna() & fastest_times.notna() & (original_times > 0) & (fastest_times > 0)
    improvement = (original_times - fastest_times) / fastest_times
    improved = valid & (improvement > args.minimum_improvement)
    faster_or_equal = valid & (fastest_times <= original_times)
    sp_pct = pd.Series(100.0, index=dataframe.index, dtype=float)
    sp_pct.loc[faster_or_equal] = (
        100.0 * original_times.loc[faster_or_equal] / fastest_times.loc[faster_or_equal]
    )

    summary = (
        dataframe.assign(_valid=valid, _improved=improved, _sp_pct=sp_pct)
        .groupby(repository_column, dropna=False)
        .agg(
            Cases=(id_column, "size"),
            Valid_cases=("_valid", "sum"),
            OPT_cases=("_improved", "sum"),
            SP_pct=("_sp_pct", "mean"),
        )
        .reset_index()
        .sort_values(repository_column)
    )
    summary["SP_pct"] = summary["SP_pct"].round(2)

    total_included = len(dataframe)
    total_opt = int(improved.sum())
    opt_pct = (100.0 * total_opt / total_included) if total_included else 0.0
    overall_sp = float(sp_pct.mean()) if total_included else 0.0

    print(f"Total CSV rows: {len(full_dataframe)}")
    if "included_in_evaluation" in full_dataframe.columns:
        print(f"Included cases: {total_included}")
        print(f"Excluded cases: {len(excluded_dataframe)}")
    print(f"Cases with measurable candidate times: {int(valid.sum())}")
    print(
        f"OPT cases ((T_orig - T_selected) / T_selected > {args.minimum_improvement:.2f}): "
        f"{total_opt} ({opt_pct:.2f}%)"
    )
    print(f"Overall SP (%): {overall_sp:.2f}")
    print("\nPer-repository summary:")
    print(summary.to_string(index=False))

    if not excluded_dataframe.empty:
        excl_cols = [
            col
            for col in [id_column, repository_column, "target_file", "target_func", "exclusion_reason"]
            if col in excluded_dataframe.columns
        ]
        print("\nExcluded cases (not counted in denominator):")
        print(excluded_dataframe[excl_cols].to_string(index=False))

    if improved.any():
        details = dataframe.loc[improved, [id_column, repository_column]].copy()
        details["Original_time_us"] = original_times.loc[improved]
        details["Best_candidate_time_us"] = fastest_times.loc[improved]
        details["Speedup_x"] = (original_times.loc[improved] / fastest_times.loc[improved]).round(2)
        details["SP_pct"] = sp_pct.loc[improved].round(2)
        print("\nOPT cases:")
        print(details.to_string(index=False))


if __name__ == "__main__":
    main()
