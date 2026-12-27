"""Build RQ1/RQ3 start tables from a released GBLLM CSV, without reusing guided outputs."""
import argparse
import csv
from pathlib import Path


def prepare(source, output, ablation=False):
    csv.field_size_limit(100_000_000)
    fields = {}
    for prefix in ("PIE_Py", "PIE_Cpp", "DB_Py"):
        if output.name.startswith(prefix + "_"):
            break
    else:
        raise ValueError("Start the output filename with PIE_Py_, PIE_Cpp_ or DB_Py_ (PPIE).")
    source_name = source.name.replace("PPIE_", "DB_Py_", 1)
    if not source_name.startswith(prefix + "_"):
        raise ValueError(f"Input and output dataset prefixes disagree: {source.name}, {output.name}")

    with source.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        header = reader.fieldnames or []
        if not header or len(header) != len(set(header)):
            raise ValueError("Missing or duplicate input headers.")
        for key in ("task_id", "PIE_idx", "submission_id_v0", "problem_id", "1000_idx", "Match_index"):
            if key in header:
                fields[key] = key
        cfg = "Refer_Fast_CFG_1144" if prefix == "PIE_Py" else "Match_Fast_CFG"
        for key in ("Slow_Code", cfg, "Public_IO_unit_tests__Dedup", "Hide_IO_unit_tests__Dedup"):
            fields[key] = key
        if ablation:
            fields["Code_Function_Description_G1"] = "Code_Function_Description"
            full_cfg = "Full__Refer_Fast_CFG_1144" if prefix == "PIE_Py" else "Match_Full_Fast_CFG"
            fields[full_cfg] = full_cfg

        metrics = ("Public_IO_pass_rate_(%)", "Public_time(ms)", "IO_pass_rate_(%)", "time(ms)")
        for key in ("input", "target"):
            for metric in metrics:
                fields[f"{key}__{metric}"] = f"{key}__{metric}"
        for i in range(1, 6):
            code = f"Predict_Fast_code_{i}"
            for item in [code] + [f"{code}__{metric}" for metric in metrics]:
                fields[f"SBLLM_cot_G5__{item}"] = f"cot__{item}"

        missing = sorted(set(fields.values()) - set(header))
        if missing:
            raise ValueError(f"Use a released GBLLM {'ablation' if ablation else 'RQ1'} CSV. Missing: {missing}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="") as dst:
            writer = csv.writer(dst)
            writer.writerow(fields)
            count = 0
            for row in reader:
                writer.writerow(row[key] for key in fields.values())
                count += 1
    print(f"Prepared {count} tasks with five evaluated COT candidates each: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--ablation", action="store_true", help="Also keep the description and full CFG for RQ3.")
    args = parser.parse_args()
    prepare(args.dataset_path, args.output_path, args.ablation)
