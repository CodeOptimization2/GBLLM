# -*- coding: utf-8 -*-
# print(f"### :\n{}")
# #####################################################################################################################🔖💡✅🟨

import sys
import re
import os
import argparse
import hashlib
import json
import math
from pathlib import Path
from tqdm import tqdm
import io
import tokenize
import pandas as pd
import pprint
import statistics
from collections import Counter

print('\033[0:33m=======================Go, Go, Go! You can do it! ==============================\033[m')

# #####################################################################################################################🔖💡✅🟨
DEBUG = False
PRINT_ERROR_INFO = False
SAVE_DICT = False
DATASET_PATH = ""
OUTPUT_PATH = None
INVALID_TIME = 1234567890 - 1


# --------------------------------------
COLUMN_PREFIX = ""


# --------------------------------------+
HISTORY_EDIT_COLUMN_PREFIXES = [
    'SBLLM_cot_G5',
    'Cot_NL_CFG_SlowMidFastTime_Round1_G5',
    'Cot_NL_CFG_SlowMidFastTime_Round2_G5',
    'Cot_NL_CFG_SlowMidFastTime_Round3_G5',
    'Cot_NL_CFG_SlowMidFastTime_Round4_G5',
    ]






# --------------------------------------
STANDARD_CORRECT_IO_THRESHOLD = 1.0
PREDICTED_CORRECT_IO_THRESHOLD = 1.0

# Version 5 defaults (switch back via --selection-strategy original --no-early-stop)
SELECTION_STRATEGY = "nested_dual_cot"
EARLY_STOP = True
LANGUAGE = "auto"

SLOW_CODE_NAME = "input"


def _detect_language(dataset_path, explicit_language="auto"):
    if explicit_language in ("python", "cpp"):
        return explicit_language
    name = str(dataset_path).lower()
    if "cpp" in name or "c++" in name:
        return "cpp"
    return "python"


def _parse_round_number(column_prefix):
    if "_Round" in column_prefix:
        return int(column_prefix.split("_Round")[1].split("_G5")[0].split("_")[0])
    match = re.search(r"epoch(\d+)", column_prefix)
    if match:
        return int(match.group(1))
    raise ValueError(f"Could not parse round number from column prefix: {column_prefix}")


def _is_multi_round_prefix(column_prefix):
    return (
        ("Cot_NL_CFG_SlowMidFast" in column_prefix)
        or ("Ablation" in column_prefix)
        or bool(re.fullmatch(r"epoch\d+(?:_G\d+)?", column_prefix))
    )



# #####################################################################################################################🔖💡✅🟨
def main(mode = 0):
    correct_ratio_list = []
    optimization_ratio_list = []
    speedup_ratio_list = []

    # Comprehensive evaluation, 9 types of results   
    if mode == 0:
        for i in range(1, 6):
            correct_ratio, optimization_ratio, speedup_ratio = evaluate_generate1_top_1_func(i)
            correct_ratio_list.append(str(correct_ratio))
            optimization_ratio_list.append(str(optimization_ratio))
            speedup_ratio_list.append(str(speedup_ratio))
        for (index, (generation_count, submission_count)) in enumerate([(3, 3), (5, 5), (3, 1), (5, 1), (5, 3)]):
            correct_ratio, optimization_ratio, speedup_ratio = statistics_generate_n_top_k_func(generation_count, submission_count)
            correct_ratio_list.append(str(correct_ratio))
            optimization_ratio_list.append(str(optimization_ratio))
            speedup_ratio_list.append(str(speedup_ratio))
            if index == 1:
                correct_ratio_list.append("")
                optimization_ratio_list.append("")
                speedup_ratio_list.append("")
        
        # ------------------------------------------------------------------------------
        if _is_multi_round_prefix(COLUMN_PREFIX):
            round_num = _parse_round_number(COLUMN_PREFIX)
            correct_ratio_list.append("")
            optimization_ratio_list.append("")
            speedup_ratio_list.append("")
            if ("Ablation" in COLUMN_PREFIX):
                HISTORY_EDIT_COLUMN_PREFIXES.append(COLUMN_PREFIX)
            for submission_count in [1, 3, 5]:
                correct_ratio, optimization_ratio, speedup_ratio = statistics_history_edit_library_generate_n_top_k_func(submission_count, round_num)
                correct_ratio_list.append(str(correct_ratio))
                optimization_ratio_list.append(str(optimization_ratio))
                speedup_ratio_list.append(str(speedup_ratio))

    # Evaluate Repository Level
    elif mode == 3:
        round_num = int(COLUMN_PREFIX.split("_Round")[1].split("_G5")[0])
        correct_ratio, optimization_ratio, speedup_ratio = statistics_repo_level_history_edit_library_generate_n_top_k_func(submission_count=1, round_num=round_num)
        correct_ratio_list.append(str(correct_ratio))
        optimization_ratio_list.append(str(optimization_ratio))
        speedup_ratio_list.append(str(speedup_ratio))

    # Evaluate original efficient code from dataset, i.e., "target" "Fast_code"
    elif mode == 4:
        correct_ratio, optimization_ratio, speedup_ratio = evaluate_generate1_top_1_func(-2)
        correct_ratio_list.append(str(correct_ratio))
        optimization_ratio_list.append(str(optimization_ratio))
        speedup_ratio_list.append(str(speedup_ratio))

    # Single result
    elif mode == 5:
        correct_ratio, optimization_ratio, speedup_ratio = evaluate_generate1_top_1_func()
        correct_ratio_list.append(str(correct_ratio))
        optimization_ratio_list.append(str(optimization_ratio))
        speedup_ratio_list.append(str(speedup_ratio))

    # Evaluate results for each n
    elif mode == 6:
        for i in range(1, 6):
            correct_ratio, optimization_ratio, speedup_ratio = evaluate_generate1_top_1_func(i)
            correct_ratio_list.append(str(correct_ratio))
            optimization_ratio_list.append(str(optimization_ratio))
            speedup_ratio_list.append(str(speedup_ratio))

    # Use Public I/O method, Evaluate Top_k results    
    elif mode == 7:
        for i in [1, 3, 5]:
            correct_ratio, optimization_ratio, speedup_ratio = statistics_generate_n_top_k_func(generation_count, submission_count = i)
            correct_ratio_list.append(str(correct_ratio))
            optimization_ratio_list.append(str(optimization_ratio))
            speedup_ratio_list.append(str(speedup_ratio))

    # Use Generated I/O method, Evaluate Top_k results    
    elif mode == 8:
        for i in [1, 3, 5]:
            correct_ratio, optimization_ratio, speedup_ratio = statistics_generate_io_filtering_top_k_func(Top_k = i)
            correct_ratio_list.append(str(correct_ratio))
            optimization_ratio_list.append(str(optimization_ratio))
            speedup_ratio_list.append(str(speedup_ratio))

    
    # Based on max probability. When generating n models, ChatGPT saves sorted by probability.
    elif mode == 10:
        evaluate_generate1_top_1_func(1)
        statistics_generate_n_top_k_probability_filtering_func(Top_k = 3)

    # Filter Top_k probability filtering
    elif mode == 21:
        evaluate_generate1_top_1_func(1)
        statistics_generate_n_top_k_probability_filtering_func(Top_k = 3)

    
    # ======================================================================================
    print(f"\n======================= ### Correct Ratio List, Optimization Ratio List, Speedup Ratio List: ")
    # print('\n'.join(correct_ratio_list))
    # print('\n'.join(optimization_ratio_list))
    # print('\n'.join(speedup_ratio_list))
    result_lines = [
        f"{correct_ratio_list[i]}\t{optimization_ratio_list[i]}\t{speedup_ratio_list[i]}"
        for i in range(len(correct_ratio_list))
    ]
    for line in result_lines:
        print(line)

    if OUTPUT_PATH:
        output_path = Path(OUTPUT_PATH)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(result_lines) + "\n", encoding="utf-8")





# #####################################################################################################################🔖💡✅🟨
def evaluate_generate1_top_1_func(i = -1):
    # Read CSV file  
    df = pd.read_csv(f'{DATASET_PATH}')

    if '_Py39' in COLUMN_PREFIX:
        original_slow_code_io_list = df['input_Py39__IO_pass_rate_(%)'].tolist()
        original_slow_code_time_list = df['input_Py39__time(ms)'].tolist()
    elif '_Py310' in COLUMN_PREFIX:
        original_slow_code_io_list = df['input_Py310__IO_pass_rate_(%)'].tolist()
        original_slow_code_time_list = df['input_Py310__time(ms)'].tolist()
    else:
        original_slow_code_io_list = df['input__IO_pass_rate_(%)'].tolist()
        original_slow_code_time_list = df['input__time(ms)'].tolist()

    if i > 0:
        generated_code_io_rate_list = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{i}__IO_pass_rate_(%)'].tolist()
        generated_code_time_list = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{i}__time(ms)'].tolist()
    elif i == -1:
        generated_code_io_rate_list = df[f'{COLUMN_PREFIX}__Predict_Fast_code__IO_pass_rate_(%)'].tolist()
        generated_code_time_list = df[f'{COLUMN_PREFIX}__Predict_Fast_code__time(ms)'].tolist()
    elif i == -2 and ('_Py39' in COLUMN_PREFIX):
        generated_code_io_rate_list = df[f'target_Py39__IO_pass_rate_(%)'].tolist()
        generated_code_time_list = df[f'target_Py39__time(ms)'].tolist()
    elif i == -2 and ('_Py310' in COLUMN_PREFIX):
        generated_code_io_rate_list = df[f'target_Py310__IO_pass_rate_(%)'].tolist()
        generated_code_time_list = df[f'target_Py310__time(ms)'].tolist()
    elif i == -2:
        generated_code_io_rate_list = df[f'target__IO_pass_rate_(%)'].tolist()
        generated_code_time_list = df[f'target__time(ms)'].tolist()

    if "DB_Py_" not in DATASET_PATH:
        assert average_io_accuracy_func(original_slow_code_io_list) == 100, "### Original slow code IO pass rate is not 100! "
    average_io_accuracy = average_io_accuracy_func(generated_code_io_rate_list)
    print(f"\n### {COLUMN_PREFIX}_list, Average IO Pass Rate: {average_io_accuracy}")

    print(f"### Original Slow Code Time List, {COLUMN_PREFIX}_list")
    optimization_ratio, speedup_ratio = output_optimization_metrics(original_slow_code_io_list, generated_code_io_rate_list, original_slow_code_time_list, generated_code_time_list)


    if PRINT_ERROR_INFO:
        if i > 0:
            analyze_code_error_types_func(df[f'{COLUMN_PREFIX}__Predict_Fast_code_{i}__Eval_Result'].tolist())
        elif i == -1:
            analyze_code_error_types_func(df[f'{COLUMN_PREFIX}__Predict_Fast_code__Eval_Result'].tolist())
        elif i == -2:
            analyze_code_error_types_func(df[f'input__Eval_Result'].tolist())
            analyze_code_error_types_func(df[f'target__Eval_Result'].tolist())

    # -------------------------------------------------------------------------
    if (SAVE_DICT) and (i == 1) and ('GBLLM' not in DATASET_PATH):
        human_io_pass_rate_list   = df[f'target__IO_pass_rate_(%)'].tolist()
        human_io_execution_time_list = df[f'target__time(ms)'].tolist()
        save_result_dict = { "original_slow_code_pass_io_list": original_slow_code_io_list,
                        "original_slow_code_time_list": original_slow_code_time_list,
                        "human_io_pass_rate_list": human_io_pass_rate_list,
                        "human_execution_time_list": human_io_execution_time_list,
                        "fast_code_io_pass_list": generated_code_io_rate_list,
                        "fast_code_time_list": generated_code_time_list, }
        method_name = COLUMN_PREFIX.split("SBLLM_")[-1].split("_")[0]
        save_path = DATASET_PATH.split("\\")[-1].split("__")[0] + "_" + method_name + f"_submit1.txt"
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(str(save_result_dict))
        print(f"\n✅✅✅ Result dictionary saved to: {save_path}")

    return average_io_accuracy, optimization_ratio, speedup_ratio






# #####################################################################################################################🔖💡✅🟨
def statistics_generate_n_top_k_func(generation_count, submission_count, ablation_use_max_probability=False):

    """
    4 double lists. First, I use the public IO pass rate greater than 0.99, then I select the index with the minimum public IO execution time,
    and then collect the private IO pass rate and execution time at the corresponding index:
    """
    # Read CSV file  
    df = pd.read_csv(f'{DATASET_PATH}')
    
    public_io_pass_double_list = [[] for _ in range(generation_count)]
    public_io_time_double_list = [[] for _ in range(generation_count)]
    private_io_pass_double_list = [[] for _ in range(generation_count)]
    private_io_time_double_list = [[] for _ in range(generation_count)]
    for code_idx in range(generation_count):
        public_io_pass_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__Public_IO_pass_rate_(%)'].tolist()
        public_io_time_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__Public_time(ms)'].tolist()
        private_io_pass_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__IO_pass_rate_(%)'].tolist()
        private_io_time_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__time(ms)'].tolist()
        
    assert type(public_io_pass_double_list[0][0]) == type(public_io_time_double_list[0][0]) == type(private_io_pass_double_list[0][0]) == type(private_io_time_double_list[0][0]) == float, "### Not float type! "

    # -----------------------------------------------------------------------------------------------------------------------------------------------------------
    if generation_count == submission_count:
        selected_extreme_io_pass_rate_list, selected_min_execution_time_list = use_private_io_evaluate_top_generate_n_submit_n_func(generation_count, submission_count, private_io_pass_double_list, private_io_time_double_list)
    elif submission_count == 1:
        selected_extreme_io_pass_rate_list, selected_min_execution_time_list = use_public_io_evaluate_top_submit_1_func(generation_count, public_io_pass_double_list, public_io_time_double_list, private_io_pass_double_list, private_io_time_double_list)
    elif generation_count == 5 and submission_count == 3:
        selected_extreme_io_pass_rate_list, selected_min_execution_time_list = use_public_io_evaluate_top_5_select_3_func(public_io_pass_double_list, public_io_time_double_list, private_io_pass_double_list, private_io_time_double_list)
    else:
        raise ValueError("### Generation count must be greater than or equal to submission count! ")
    


    # -----------------------------------------------------------------------------------------------------------------------------------------------------------
    original_slow_code_io_list = df[f'{SLOW_CODE_NAME}__IO_pass_rate_(%)'].tolist()
    original_slow_code_time_list = df[f'{SLOW_CODE_NAME}__time(ms)'].tolist()
    assert len(original_slow_code_io_list) == len(selected_extreme_io_pass_rate_list) == len(original_slow_code_time_list) == len(selected_min_execution_time_list), "### Length mismatch! "
    if "DB_Py_" not in DATASET_PATH:
        assert average_io_accuracy_func(original_slow_code_io_list) == 100, "### Original slow code IO pass rate is not 100! "

    # --------------------------------------------------------------------------------------------------------------------------------
    average_io_accuracy = average_io_accuracy_func(selected_extreme_io_pass_rate_list)
    print(f"\n### {COLUMN_PREFIX}, 5 @ {submission_count}, Average IO Pass Rate: {average_io_accuracy}")

    print(f"### Original Slow Code Time List, {COLUMN_PREFIX}_list, 5 @ {submission_count}:")
    optimization_ratio, speedup_ratio = output_optimization_metrics(original_slow_code_io_list, selected_extreme_io_pass_rate_list, original_slow_code_time_list, selected_min_execution_time_list)

    return average_io_accuracy, optimization_ratio, speedup_ratio





# #####################################################################################################################🔖💡✅🟨
def statistics_history_edit_library_generate_n_top_k_func(submission_count, round_num):

    """
    4 double lists. First, I use the public IO pass rate greater than 0.99, then I select the index with the minimum public IO execution time,
    and then collect the private IO pass rate and execution time at the corresponding index:
    """
    # Read CSV file
    df = pd.read_csv(f'{DATASET_PATH}')
    use_nested_v5 = (SELECTION_STRATEGY == "nested_dual_cot")
    generation_count = (round_num + 1) * 5
    used_code_count_n = 5
    public_io_pass_double_list = []
    public_io_time_double_list = []
    private_io_pass_double_list = []
    private_io_time_double_list = []
    candidate_code_columns = []
    for code_idx in range(5):
        base = f'{HISTORY_EDIT_COLUMN_PREFIXES[0]}__Predict_Fast_code_{code_idx+1}'
        candidate_code_columns.append(base)
        public_io_pass_double_list.append(df[f'{base}__Public_IO_pass_rate_(%)'].tolist())
        public_io_time_double_list.append(df[f'{base}__Public_time(ms)'].tolist())
        private_io_pass_double_list.append(df[f'{base}__IO_pass_rate_(%)'].tolist())
        private_io_time_double_list.append(df[f'{base}__time(ms)'].tolist())
    for current_round in range(1, round_num+1):
        # Version 5 (Sec. 6.7): keep all 5 candidates in the final round (15 if early-stopped after R2, 20 if R3 completes).
        if current_round == round_num and not use_nested_v5:
            used_code_count_n = submission_count
            generation_count = generation_count - (5 - submission_count)
        for code_idx in range(used_code_count_n):
            base = f'{HISTORY_EDIT_COLUMN_PREFIXES[current_round]}__Predict_Fast_code_{code_idx+1}'
            candidate_code_columns.append(base)
            public_io_pass_double_list.append(df[f'{base}__Public_IO_pass_rate_(%)'].tolist())
            public_io_time_double_list.append(df[f'{base}__Public_time(ms)'].tolist())
            private_io_pass_double_list.append(df[f'{base}__IO_pass_rate_(%)'].tolist())
            private_io_time_double_list.append(df[f'{base}__time(ms)'].tolist())

    assert len(public_io_pass_double_list) == len(public_io_time_double_list) == len(private_io_pass_double_list) == len(private_io_time_double_list) == generation_count, "### Length mismatch! "

    # -----------------------------------------------------------------------------------------------------------------------------------------------------------
    early_stop_count = 0
    if use_nested_v5:
        language = _detect_language(DATASET_PATH, LANGUAGE)
        selected_extreme_io_pass_rate_list, selected_min_execution_time_list, early_stop_count = evaluate_nested_dual_cot_func(
            df,
            candidate_code_columns,
            public_io_pass_double_list,
            public_io_time_double_list,
            private_io_pass_double_list,
            private_io_time_double_list,
            submission_count=submission_count,
            language=language,
            early_stop=EARLY_STOP,
            round_num=round_num,
        )
    elif submission_count == 1:
        selected_extreme_io_pass_rate_list, selected_min_execution_time_list = use_public_io_evaluate_top_submit_1_func(generation_count, public_io_pass_double_list, public_io_time_double_list, private_io_pass_double_list, private_io_time_double_list)
    elif (submission_count == 3):
        selected_extreme_io_pass_rate_list, selected_min_execution_time_list = use_public_io_evaluate_top_5_select_3_func(public_io_pass_double_list, public_io_time_double_list, private_io_pass_double_list, private_io_time_double_list, generation_count=generation_count, submission_count=submission_count)
    elif (submission_count == 5):
        selected_extreme_io_pass_rate_list, selected_min_execution_time_list = use_public_io_evaluate_top_5_select_3_func(public_io_pass_double_list, public_io_time_double_list, private_io_pass_double_list, private_io_time_double_list, generation_count=generation_count, submission_count=submission_count)
    else:
        raise ValueError("### Generation count must be greater than or equal to submission count! ")
    


    # -----------------------------------------------------------------------------------------------------------------------------------------------------------
    original_slow_code_io_list = df[f'{SLOW_CODE_NAME}__IO_pass_rate_(%)'].tolist()
    original_slow_code_time_list = df[f'{SLOW_CODE_NAME}__time(ms)'].tolist()
    assert len(original_slow_code_io_list) == len(selected_extreme_io_pass_rate_list) == len(original_slow_code_time_list) == len(selected_min_execution_time_list), "### Length mismatch! "
    if "DB_Py_" not in DATASET_PATH:
        assert average_io_accuracy_func(original_slow_code_io_list) == 100, "### Original slow code IO pass rate is not 100! "

    # --------------------------------------------------------------------------------------------------------------------------------
    average_io_accuracy = average_io_accuracy_func(selected_extreme_io_pass_rate_list)
    pool_label = f"{generation_count} (early_stop={EARLY_STOP}, stopped={early_stop_count}/{len(df)})" if use_nested_v5 else "5"
    print(f"\n### {COLUMN_PREFIX}, {pool_label} @ {submission_count}, Average IO Pass Rate: {average_io_accuracy}")

    print(f"### Original Slow Code Time List, {COLUMN_PREFIX}_list, {generation_count} @ {submission_count}:")
    optimization_ratio, speedup_ratio = output_optimization_metrics(original_slow_code_io_list, selected_extreme_io_pass_rate_list, original_slow_code_time_list, selected_min_execution_time_list)

    # -------------------------------------------------------------------------
    if SAVE_DICT and submission_count == 1:
        human_io_pass_rate_list   = df[f'target__IO_pass_rate_(%)'].tolist()
        human_io_execution_time_list = df[f'target__time(ms)'].tolist()
        save_result_dict = { "original_slow_code_pass_io_list": original_slow_code_io_list,
                        "original_slow_code_time_list": original_slow_code_time_list,
                        "human_io_pass_rate_list": human_io_pass_rate_list,
                        "human_execution_time_list": human_io_execution_time_list,
                        "fast_code_io_pass_list": selected_extreme_io_pass_rate_list,
                        "fast_code_time_list": selected_min_execution_time_list, }
        save_path = DATASET_PATH.split("\\")[-1].split("__")[0] + f"_GBLLM_submit{submission_count}.txt"
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(str(save_result_dict))
        print(f"\n✅✅✅ Result dictionary saved to: {save_path}")


    return average_io_accuracy, optimization_ratio, speedup_ratio




# #####################################################################################################################🔖💡✅🟨
def statistics_repo_level_history_edit_library_generate_n_top_k_func(submission_count, round_num):
    """
    4 double lists. First, I use the public IO pass rate greater than 0.99, then I select the index with the minimum public IO execution time,
    and then collect the private IO pass rate and execution time at the corresponding index:
    """
    # Read CSV file  
    df = pd.read_csv(f'{DATASET_PATH}')
    generation_count = (round_num+1) * 5
    used_code_count_n = 5
    private_io_pass_double_list = []
    private_io_time_double_list = []
    for current_round in range(1, round_num+1):
        if current_round == round_num:
            used_code_count_n = submission_count
            generation_count = generation_count - (5 - submission_count)
        for code_idx in range(used_code_count_n):
            private_io_pass_double_list.append(df[f'{HISTORY_EDIT_COLUMN_PREFIXES[current_round]}__Predict_Fast_code_{code_idx+1}__IO_pass_rate_(%)'].tolist())
            private_io_time_double_list.append(df[f'{HISTORY_EDIT_COLUMN_PREFIXES[current_round]}__Predict_Fast_code_{code_idx+1}__time(us)'].tolist())

    assert type(private_io_pass_double_list[0][0]) == type(private_io_time_double_list[0][0]) == float, "### Not float type! "
    assert len(private_io_pass_double_list) == len(private_io_time_double_list) == generation_count, "### Length mismatch! "

    # -----------------------------------------------------------------------------------------------------------------------------------------------------------
    selected_extreme_io_pass_rate_list, selected_min_execution_time_list = use_private_io_evaluate_top_generate_n_submit_n_func(generation_count, submission_count, private_io_pass_double_list, private_io_time_double_list)
    
    # -----------------------------------------------------------------------------------------------------------------------------------------------------------
    original_slow_code_io_list = df[f'{SLOW_CODE_NAME}__IO_pass_rate_(%)'].tolist()
    original_slow_code_time_list = df[f'{SLOW_CODE_NAME}__time(us)'].tolist()
    assert len(original_slow_code_io_list) == len(selected_extreme_io_pass_rate_list) == len(original_slow_code_time_list) == len(selected_min_execution_time_list), "### Length mismatch! "
    if "DB_Py_" not in DATASET_PATH:
        assert average_io_accuracy_func(original_slow_code_io_list) == 100, "### Original slow code IO pass rate is not 100! "

    # --------------------------------------------------------------------------------------------------------------------------------
    average_io_accuracy = average_io_accuracy_func(selected_extreme_io_pass_rate_list)
    print(f"\n### {COLUMN_PREFIX}, 5 @ {submission_count}, Average IO Pass Rate: {average_io_accuracy}")

    print(f"### Original Slow Code Time List, {COLUMN_PREFIX}_list, 5 @ {submission_count}:")
    optimization_ratio, speedup_ratio = output_optimization_metrics(original_slow_code_io_list, selected_extreme_io_pass_rate_list, original_slow_code_time_list, selected_min_execution_time_list)

    return average_io_accuracy, optimization_ratio, speedup_ratio




# #####################################################################################################################🔖💡✅🟨
def lexical_dedup_key(code, language="python"):
    """Lexical code signature for Top-3/Top-5 deduplication (Paper v5 Sec. 6.7).

    Ignores comments and irrelevant whitespace while preserving string contents,
    token boundaries, Python semantic indentation/newlines, and C++ preprocessor
    line boundaries. Falls back to exact-text hash when tokenization fails.
    """
    if not isinstance(code, str):
        code = ""
    try:
        tokens = []
        if language == "python":
            ignored = {tokenize.ENCODING, tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER}
            for tok in tokenize.generate_tokens(io.StringIO(code).readline):
                if tok.type in ignored:
                    continue
                if tok.type in {tokenize.INDENT, tokenize.DEDENT, tokenize.NEWLINE}:
                    tokens.append((tok.type, ""))
                else:
                    tokens.append((tok.type, tok.string))
        else:
            pos = 0
            line_start = True
            directive = False
            while pos < len(code):
                if code.startswith("\\\n", pos):
                    pos += 2
                    continue
                if code[pos].isspace():
                    if code[pos] == "\n":
                        if directive:
                            tokens.append(("directive_end", ""))
                        line_start, directive = True, False
                    pos += 1
                    continue
                if code.startswith("//", pos):
                    end = code.find("\n", pos + 2)
                    pos = len(code) if end < 0 else end
                    continue
                if code.startswith("/*", pos):
                    end = code.find("*/", pos + 2)
                    if end < 0 or (directive and "\n" in code[pos:end + 2]):
                        raise ValueError("Unterminated or multiline-directive block comment")
                    pos = end + 2
                    continue
                raw = re.match(r'(?:u8|u|U|L)?R"([^ ()\\\t\r\n]{0,16})\(', code[pos:])
                if raw:
                    end = code.find(")" + raw.group(1) + '"', pos + raw.end())
                    if end < 0:
                        raise ValueError("Unterminated raw string literal")
                    end += len(raw.group(1)) + 2
                    tokens.append(("literal", code[pos:end]))
                    pos, line_start = end, False
                    continue
                lit = re.match(r'''(?:u8|u|U|L)?(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')''', code[pos:], re.S)
                if lit:
                    tokens.append(("literal", lit.group(0)))
                    pos, line_start = pos + lit.end(), False
                    continue
                word = re.match(r"[A-Za-z_$][\w$]*|(?:\d|\.\d)(?:[eEpP][+-]|[0-9A-Za-z_'.])*", code[pos:])
                if word:
                    tokens.append(("word", word.group(0)))
                    pos, line_start = pos + word.end(), False
                    continue
                op = re.match(
                    r"<=>|>>=|<<=|->\*|\.\.\.|::|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|/=|%=|&=|\|=|\^=|##|\.\*|.",
                    code[pos:],
                ).group(0)
                if op == "#" and line_start:
                    directive = True
                    define = re.match(r"#[ \t]*define[ \t]+[A-Za-z_]\w*([ \t]*)\(", code[pos:])
                    if define:
                        tokens.append(("define_kind", "function" if not define.group(1) else "object"))
                tokens.append(("punct", op))
                pos, line_start = pos + len(op), False
        normalized = json.dumps(tokens, ensure_ascii=False)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    except (tokenize.TokenError, IndentationError, SyntaxError, ValueError):
        return "raw:" + hashlib.sha256(code.encode("utf-8")).hexdigest()


def early_stop_pool_size(public_io_row, public_time_row, round_num, candidates_per_round=5, failed_time=INVALID_TIME):
    """Apply Paper v5 Sec. 4.5 early stopping to one task's cumulative candidate pool.

    For each guided round (1..round_num), compute the shortest runtime among its
    new candidates passing all public tests (pass rate >= 1.0); infinity if none pass.
    If a preceding guided round exists and the current round's best runtime is strictly
    longer than the preceding round's, stop after the current round. Ties do not stop.
    Returns (pool_size, early_stopped).
    """
    full_size = (round_num + 1) * candidates_per_round
    if round_num < 2:
        return full_size, False

    def _round_best(r):
        start = r * candidates_per_round
        end = start + candidates_per_round
        best = math.inf
        for j in range(start, min(end, len(public_io_row))):
            p_io = public_io_row[j]
            p_time = public_time_row[j]
            if (
                p_io is not None
                and p_time is not None
                and math.isfinite(p_io)
                and math.isfinite(p_time)
                and p_io >= STANDARD_CORRECT_IO_THRESHOLD
                and 0 < p_time < failed_time
            ):
                if p_time < best:
                    best = p_time
        return best

    prev_best = _round_best(1)
    for r in range(2, round_num + 1):
        curr_best = _round_best(r)
        if curr_best > prev_best:
            return (r + 1) * candidates_per_round, (r < round_num)
        prev_best = curr_best
    return full_size, False


def _eligible_public_indices(public_io_row, public_time_row, threshold=PREDICTED_CORRECT_IO_THRESHOLD):
    """Filter eligible public-test indices with legacy 1.0 -> 0.05 fallback."""
    eligible = [
        i for i, p in enumerate(public_io_row)
        if p is not None and math.isfinite(p) and p >= threshold
    ]
    if not eligible:
        eligible = [
            i for i, p in enumerate(public_io_row)
            if p is not None and math.isfinite(p) and p >= 0.05
        ]
    return sorted(
        eligible,
        key=lambda i: public_time_row[i] if (public_time_row[i] is not None and math.isfinite(public_time_row[i])) else math.inf,
    )


def select_nested_dual_cot_sets(public_io_row, public_time_row, code_keys, candidates_per_round=5):
    """Nested Top-1/Top-3/Top-5 public-test selection (Paper v5 Sec. 6.7).

    - Top-1: fastest eligible candidate (no COT-retention or round-coverage constraint).
    - Top-3: retain 1 fastest public-passing initial COT candidate, then cover distinct
             unrepresented rounds, then fill by global public-runtime order.
    - Top-5: retain the actual Top-3 set unchanged (Top-3 <= Top-5), preferentially add
             a 2nd distinct public-passing initial COT candidate, then cover remaining
             unrepresented rounds, then fill by global public-runtime order.
    Uses only public-test outcomes and lexical code signatures.
    """
    ordered = _eligible_public_indices(public_io_row, public_time_row, PREDICTED_CORRECT_IO_THRESHOLD)
    if not ordered:
        return {1: [0], 3: [0], 5: [0]}

    top1 = ordered[:1]

    unique_ordered = []
    seen_all = set()
    for i in ordered:
        if code_keys[i] not in seen_all:
            unique_ordered.append(i)
            seen_all.add(code_keys[i])

    cot_passing = []
    seen_cot = set()
    for i in ordered:
        if (
            i < candidates_per_round
            and public_io_row[i] is not None
            and math.isfinite(public_io_row[i])
            and public_io_row[i] >= PREDICTED_CORRECT_IO_THRESHOLD
            and code_keys[i] not in seen_cot
        ):
            cot_passing.append(i)
            seen_cot.add(code_keys[i])

    # Top-3: 1 COT anchor (or fastest deduplicated candidate if none passes) + round coverage + fill
    top3 = cot_passing[:1] or unique_ordered[:1]
    seen3 = {code_keys[i] for i in top3}
    while len(top3) < 3:
        covered_rounds = {i // candidates_per_round for i in top3}
        available = [
            i for i in unique_ordered
            if (i // candidates_per_round) not in covered_rounds and code_keys[i] not in seen3
        ]
        if not available:
            break
        top3.append(available[0])
        seen3.add(code_keys[available[0]])
    for i in unique_ordered:
        if len(top3) >= 3:
            break
        if code_keys[i] not in seen3:
            top3.append(i)
            seen3.add(code_keys[i])

    # Top-5: preserve actual Top-3 unchanged, then add 2nd distinct COT, unrepresented rounds, then fill
    top5 = list(top3)
    seen5 = {code_keys[i] for i in top5}

    def _add_to_top5(idx):
        if len(top5) < 5 and code_keys[idx] not in seen5:
            top5.append(idx)
            seen5.add(code_keys[idx])

    for i in ordered:
        if sum(idx < candidates_per_round for idx in top5) >= 2:
            break
        if (
            i < candidates_per_round
            and public_io_row[i] is not None
            and math.isfinite(public_io_row[i])
            and public_io_row[i] >= PREDICTED_CORRECT_IO_THRESHOLD
        ):
            _add_to_top5(i)

    while len(top5) < 5:
        covered_rounds = {i // candidates_per_round for i in top5}
        available = [
            i for i in ordered
            if (i // candidates_per_round) not in covered_rounds and code_keys[i] not in seen5
        ]
        if not available:
            break
        _add_to_top5(available[0])

    for i in ordered:
        _add_to_top5(i)

    assert set(top3).issubset(set(top5)), "Top-3 must be a subset of Top-5."
    return {1: top1, 3: top3, 5: top5}


def evaluate_nested_dual_cot_func(
    df,
    candidate_code_columns,
    public_io_pass_double_list,
    public_io_time_double_list,
    private_io_pass_double_list,
    private_io_time_double_list,
    submission_count,
    language="python",
    early_stop=True,
    round_num=3,
):
    """Apply optional early stopping + nested public-test selection, then evaluate on private tests."""
    code_double_list = [df[col].tolist() for col in candidate_code_columns]
    dedup_cache = {}

    def _cached_key(code):
        raw = code if isinstance(code, str) else ""
        if raw not in dedup_cache:
            dedup_cache[raw] = lexical_dedup_key(raw, language)
        return dedup_cache[raw]

    selected_io_list = []
    selected_time_list = []
    early_stop_count = 0
    num_tasks = len(df)

    for row_idx in range(num_tasks):
        pub_io_full = [lst[row_idx] for lst in public_io_pass_double_list]
        pub_time_full = [lst[row_idx] for lst in public_io_time_double_list]
        if early_stop:
            pool_size, stopped = early_stop_pool_size(pub_io_full, pub_time_full, round_num)
            early_stop_count += int(stopped)
        else:
            pool_size = len(pub_io_full)

        pub_io = pub_io_full[:pool_size]
        pub_time = pub_time_full[:pool_size]
        code_keys = [_cached_key(code_double_list[c][row_idx]) for c in range(pool_size)]

        submission_sets = select_nested_dual_cot_sets(pub_io, pub_time, code_keys)
        submitted = submission_sets[submission_count]

        # Private tests evaluate only the fixed submission set (never guide selection).
        private_candidates = []
        for threshold in (PREDICTED_CORRECT_IO_THRESHOLD, 0.05, 0.0001):
            private_candidates = [
                idx for idx in submitted
                if private_io_pass_double_list[idx][row_idx] >= threshold
            ]
            if private_candidates:
                break
        if not private_candidates:
            selected_io_list.append(0.0)
            selected_time_list.append(INVALID_TIME)
            continue
        chosen = min(private_candidates, key=lambda idx: private_io_time_double_list[idx][row_idx])
        selected_io_list.append(private_io_pass_double_list[chosen][row_idx])
        selected_time_list.append(private_io_time_double_list[chosen][row_idx])

    return selected_io_list, selected_time_list, early_stop_count


# #####################################################################################################################🔖💡✅🟨
def use_public_io_evaluate_top_submit_1_func(generation_count, public_io_pass_double_list, public_io_time_double_list, private_io_pass_double_list, private_io_time_double_list):
    """
    4 double lists. First, I use the public IO pass rate greater than 0.99, then I select the index with the minimum public IO execution time,
    and then collect the private IO pass rate and execution time at the corresponding index:
    """

    selected_extreme_io_pass_rate_list = []
    selected_min_execution_time_list = []
    for pie_index in range(len(private_io_pass_double_list[0])):
        # Step 1: Find candidate indices in public IO pass rate greater than 0.99
        candidate_indices_list = [n for n in range(generation_count) if public_io_pass_double_list[n][pie_index] >= PREDICTED_CORRECT_IO_THRESHOLD]
        if candidate_indices_list == []:
            candidate_indices_list = [n for n in range(generation_count) if public_io_pass_double_list[n][pie_index] >= 0.05]
        
        # Step 2: If candidate indices list is not empty, select the index corresponding to the minimum public IO execution time
        if candidate_indices_list:
            extreme_index = min(candidate_indices_list, key=lambda idx: public_io_time_double_list[idx][pie_index])
        else:
            # If there are no candidate values (i.e., no public IO pass rate greater than 0.99), default to 0 or use other strategies as needed
            # print(f"### No candidate values (i.e., no public IO pass rate greater than 0.99), using default index: {chosen_index}")
            extreme_index = 0

        # Extract the corresponding IO pass rate and execution time based on the selected index
        selected_extreme_io_pass_rate_list.append(private_io_pass_double_list[extreme_index][pie_index])
        selected_min_execution_time_list.append(private_io_time_double_list[extreme_index][pie_index])

    return selected_extreme_io_pass_rate_list, selected_min_execution_time_list



# #####################################################################################################################🔖💡✅🟨
def repo_multi_submit_1_func(generation_count, private_io_pass_double_list, private_io_time_double_list):
    """
    4 double lists. First, I use the public IO pass rate greater than 0.99, then I select the index with the minimum public IO execution time,
    and then collect the private IO pass rate and execution time at the corresponding index:
    """

    selected_extreme_io_pass_rate_list = []
    selected_min_execution_time_list = []
    for pie_index in range(len(private_io_pass_double_list[0])):
        # Step 1: Find candidate indices in public IO pass rate greater than 0.99
        candidate_indices_list = [n for n in range(generation_count) if private_io_pass_double_list[n][pie_index] >= PREDICTED_CORRECT_IO_THRESHOLD]
        if candidate_indices_list == []:
            candidate_indices_list = [n for n in range(generation_count) if public_io_pass_double_list[n][pie_index] >= 0.05]
        
        # Step 2: If candidate indices list is not empty, select the index corresponding to the minimum public IO execution time
        if candidate_indices_list:
            extreme_index = min(candidate_indices_list, key=lambda idx: public_io_time_double_list[idx][pie_index])
        else:
            # If there are no candidate values (i.e., no public IO pass rate greater than 0.99), default to 0 or use other strategies as needed
            # print(f"### No candidate values (i.e., no public IO pass rate greater than 0.99), using default index: {chosen_index}")
            extreme_index = 0

        # Extract the corresponding IO pass rate and execution time based on the selected index
        selected_extreme_io_pass_rate_list.append(private_io_pass_double_list[extreme_index][pie_index])
        selected_min_execution_time_list.append(private_io_time_double_list[extreme_index][pie_index])

    return selected_extreme_io_pass_rate_list, selected_min_execution_time_list

    
 

# #####################################################################################################################🔖💡✅🟨
def use_public_io_evaluate_top_5_select_3_func(public_io_pass_double_list, public_io_time_double_list, private_io_pass_double_list, private_io_time_double_list, generation_count=5, submission_count=3):
    """
    4 double lists. First, I use the public IO pass rate greater than 0.99, then I select the index with the minimum public IO execution time,
    and then collect the private IO pass rate and execution time at the corresponding index:
    """

    selected_extreme_io_pass_rate_list = []
    selected_min_execution_time_list = []
    for pie_index in range(len(private_io_pass_double_list[0])):
        # Step 1: Find candidate indices where public IO pass rate is greater than 0.99
        candidate_indices_list = [n for n in range(generation_count) if public_io_pass_double_list[n][pie_index] >= PREDICTED_CORRECT_IO_THRESHOLD]
        if candidate_indices_list == []:
            candidate_indices_list = [n for n in range(generation_count) if public_io_pass_double_list[n][pie_index] >= 0.05]

        # Step 2: If there are candidate indices, select the top three with minimum execution time
        if candidate_indices_list:
            # Sort by public IO execution time, select top three indices
            sorted_candidate_indices = sorted(candidate_indices_list, key=lambda n: public_io_time_double_list[n][pie_index])
            min_time_top_three_indices = sorted_candidate_indices[:submission_count]  # Take top three indices with min time
        else:
            # If no candidate indices, use default values and output warning
            # print(f"### No candidate values (i.e., no public IO pass rate greater than 0.99), using default index: {min_time_top_three_indices}")
            min_time_top_three_indices = [0]  # Default to top three indices as 0


        # Step 3: Find candidate indices where private IO pass rate is greater than 0.99
        private_io_candidate_indices_list = [n for n in min_time_top_three_indices if private_io_pass_double_list[n][pie_index] >= PREDICTED_CORRECT_IO_THRESHOLD]
        if private_io_candidate_indices_list == []:
            private_io_candidate_indices_list = [n for n in min_time_top_three_indices if private_io_pass_double_list[n][pie_index] >= 0.05]
        if private_io_candidate_indices_list == []:
            private_io_candidate_indices_list = [n for n in min_time_top_three_indices if private_io_pass_double_list[n][pie_index] >= 0.0001]

        if private_io_candidate_indices_list:
            # Based on the selected top three indices, extract the corresponding private IO pass rate and execution time
            extreme_index = min(private_io_candidate_indices_list, key=lambda n: private_io_time_double_list[n][pie_index])
        else:
            extreme_index = min_time_top_three_indices[0]


        # Extract the corresponding IO pass rate and execution time based on the selected index
        selected_extreme_io_pass_rate_list.append(private_io_pass_double_list[extreme_index][pie_index])
        selected_min_execution_time_list.append(private_io_time_double_list[extreme_index][pie_index])

    return selected_extreme_io_pass_rate_list, selected_min_execution_time_list






# #####################################################################################################################🔖💡✅🟨
def use_private_io_evaluate_top_generate_n_submit_n_func(generation_count, submission_count, private_io_pass_double_list, private_io_time_double_list):

    selected_extreme_io_pass_rate_list = []
    selected_min_execution_time_list = []
    for pie_index in range(len(private_io_pass_double_list[0])):
        # Step 1: Find candidate indices where IO pass rate is greater than 0.99
        candidate_indices_list = [n for n in range(generation_count) if private_io_pass_double_list[n][pie_index] >= PREDICTED_CORRECT_IO_THRESHOLD]
        if candidate_indices_list == []:
            candidate_indices_list = [n for n in range(generation_count) if private_io_pass_double_list[n][pie_index] >= 0.05]
        if candidate_indices_list == []:
            candidate_indices_list = [n for n in range(generation_count) if private_io_pass_double_list[n][pie_index] >= 0.0001]

        # Step 2: If candidate indices list is not empty, select the index corresponding to the minimum IO execution time
        if candidate_indices_list:
            extreme_index = min(candidate_indices_list, key=lambda n: private_io_time_double_list[n][pie_index])
        else:
            # If there are no candidate values (i.e., no public IO pass rate greater than 0.99), default to 0 or use other strategies as needed
            extreme_index = 0

        # Extract the corresponding IO pass rate and execution time based on the selected index
        selected_extreme_io_pass_rate_list.append(private_io_pass_double_list[extreme_index][pie_index])
        selected_min_execution_time_list.append(private_io_time_double_list[extreme_index][pie_index])

    return selected_extreme_io_pass_rate_list, selected_min_execution_time_list
    





# #####################################################################################################################🔖💡✅🟨
def average_io_accuracy_func(lst, threshold=PREDICTED_CORRECT_IO_THRESHOLD):
    assert 1 >= lst[0] >= 0, "### IO Pass Rate not between 0-1! "
    passed_io_count = sum(1 for x in lst if x >= threshold)
    pass_rate = passed_io_count / len(lst)
    pass_rate = round(pass_rate * 100, 2)  # Convert to percentage
    return pass_rate




# #####################################################################################################################🔖💡✅🟨
def output_optimization_metrics(slow_io_list, fast_io_list, slow_time_list, fast_time_list):
    assert len(slow_io_list) == len(fast_io_list) == len(slow_time_list) == len(fast_time_list), "### Length mismatch between slow list and fast list! "
    error_dict = {
            "No IO Passed": 0, 
            "Partial IO Passed": 0, 
            "Slower than Slow Code": 0, 
            "Good Code": 0, 
        }
    time_optimization_rate_list = []
    speedup_ratio_list = []
    

    for i in tqdm(range(len(slow_time_list))):  # Iterate through each row
        if slow_io_list[i] < STANDARD_CORRECT_IO_THRESHOLD:
            print(f"### Error: slow_io_list[i] < STANDARD_CORRECT_IO_THRESHOLD")
            pass
        elif slow_time_list[i] > 12345678:
            print(f"### Error: slow_time_list[i] > 12345678")
            pass
        elif fast_io_list[i] == 0:
            error_dict["No IO Passed"] += 1 
            time_optimization_rate_list.append(0)
            speedup_ratio_list.append(1)
        elif fast_io_list[i] < PREDICTED_CORRECT_IO_THRESHOLD:
            error_dict["Partial IO Passed"] += 1 
            time_optimization_rate_list.append(0)
            speedup_ratio_list.append(1)
        elif fast_time_list[i] > 12345678:
            time_optimization_rate_list.append(0)
            speedup_ratio_list.append(1)
        else:
            slow_time = float(slow_time_list[i])
            fast_time = float(fast_time_list[i])
            if fast_time < slow_time:
                error_dict["Good Code"] += 1 
                time_optimization_rate = round(((slow_time - fast_time) / fast_time)*100, 2)
                speedup_ratio = round(slow_time / fast_time, 2)
                assert time_optimization_rate >= 0, "### Time Optimization Rate less than 0! "
                assert speedup_ratio >= 1, "### Speedup Ratio less than 1! "
                time_optimization_rate_list.append(time_optimization_rate)
                speedup_ratio_list.append(speedup_ratio)
            else:
                error_dict["Slower than Slow Code"] += 1 
                time_optimization_rate_list.append(0)
                speedup_ratio_list.append(1)

    # ---------------------------------------------------------------------------------------
    overall_optimization_percentage = round(sum(1 for x in time_optimization_rate_list if x > 10)/(len(time_optimization_rate_list))*100, 2)
    overall_speedup_ratio = round(statistics.mean(speedup_ratio_list)*100, 2)

    assert len(time_optimization_rate_list) == len(speedup_ratio_list), "### Length mismatch between Overall Optimization Percentage and Overall Speedup Ratio! "
    assert error_dict["No IO Passed"] + error_dict["Partial IO Passed"] + error_dict["Slower than Slow Code"] + error_dict["Good Code"] == len(time_optimization_rate_list), "### Length mismatch between Error Dictionary and Time Optimization Rate List! "

    print(f"### Total Evaluated: {len(time_optimization_rate_list)}")

    print(f"### Overall Optimization Percentage: {overall_optimization_percentage}")
    print(f"### Overall Speedup Ratio: {overall_speedup_ratio}")

    print(f"### Analysis Error Dictionary: {error_dict}")

    # ---------------------------------------------------------
    if DEBUG:
        print(f"\n💡💡💡 Speedup Ratio List: {speedup_ratio_list}")
        print("Indices where Speedup Ratio exceeds 200: ", [i for i, v in enumerate(speedup_ratio_list) if v > 200])

    return overall_optimization_percentage, overall_speedup_ratio


# #####################################################################################################################
def _rq2_selected_results(dataframe):
    """Return the Top-1 result used by the paper's fine-grained RQ2 analysis."""
    if '_Py39' in COLUMN_PREFIX:
        original_io_column, original_time_column = 'input_Py39__IO_pass_rate_(%)', 'input_Py39__time(ms)'
        human_io_column, human_time_column = 'target_Py39__IO_pass_rate_(%)', 'target_Py39__time(ms)'
    elif '_Py310' in COLUMN_PREFIX:
        original_io_column, original_time_column = 'input_Py310__IO_pass_rate_(%)', 'input_Py310__time(ms)'
        human_io_column, human_time_column = 'target_Py310__IO_pass_rate_(%)', 'target_Py310__time(ms)'
    else:
        original_io_column, original_time_column = 'input__IO_pass_rate_(%)', 'input__time(ms)'
        human_io_column, human_time_column = 'target__IO_pass_rate_(%)', 'target__time(ms)'

    if _is_multi_round_prefix(COLUMN_PREFIX):
        round_num = _parse_round_number(COLUMN_PREFIX)
        history_prefixes = HISTORY_EDIT_COLUMN_PREFIXES[:round_num + 1]
        if 'Ablation' in COLUMN_PREFIX:
            base_prefix = re.sub(r'_Round\d+_G5$', '', COLUMN_PREFIX)
            history_prefixes = ['SBLLM_cot_G5'] + [
                f'{base_prefix}_Round{current_round}_G5'
                for current_round in range(1, round_num + 1)
            ]
        elif re.fullmatch(r'epoch\d+(?:_G\d+)?', COLUMN_PREFIX):
            history_prefixes = ['cot'] + [f'epoch{r}' for r in range(1, round_num + 1)]

        use_nested_v5 = (SELECTION_STRATEGY == "nested_dual_cot")
        code_columns = []
        public_io_lists = []
        public_time_lists = []
        private_io_lists = []
        private_time_lists = []
        for current_round, prefix in enumerate(history_prefixes):
            code_count = 5 if (use_nested_v5 or current_round < round_num) else 1
            for code_index in range(1, code_count + 1):
                base = f'{prefix}__Predict_Fast_code_{code_index}'
                code_columns.append(base)
                public_io_lists.append(dataframe[f'{base}__Public_IO_pass_rate_(%)'].tolist())
                public_time_lists.append(dataframe[f'{base}__Public_time(ms)'].tolist())
                private_io_lists.append(dataframe[f'{base}__IO_pass_rate_(%)'].tolist())
                private_time_lists.append(dataframe[f'{base}__time(ms)'].tolist())
        if use_nested_v5:
            language = _detect_language(DATASET_PATH, LANGUAGE)
            generated_io, generated_time, _ = evaluate_nested_dual_cot_func(
                dataframe,
                code_columns,
                public_io_lists,
                public_time_lists,
                private_io_lists,
                private_time_lists,
                submission_count=1,
                language=language,
                early_stop=EARLY_STOP,
                round_num=round_num,
            )
        else:
            generated_io, generated_time = use_public_io_evaluate_top_submit_1_func(
                len(public_io_lists),
                public_io_lists,
                public_time_lists,
                private_io_lists,
                private_time_lists,
            )
    else:
        generated_base = f'{COLUMN_PREFIX}__Predict_Fast_code_1'
        generated_io = dataframe[f'{generated_base}__IO_pass_rate_(%)'].tolist()
        generated_time = dataframe[f'{generated_base}__time(ms)'].tolist()

    return {
        'original_io': dataframe[original_io_column].tolist(),
        'original_time': dataframe[original_time_column].tolist(),
        'human_io': dataframe[human_io_column].tolist(),
        'human_time': dataframe[human_time_column].tolist(),
        'generated_io': generated_io,
        'generated_time': generated_time,
    }


def _rq2_method_labels(method_label):
    normalized = method_label.strip().lower()
    labels = {
        'direct': ('Instruction', 'Instruction'),
        'instruction': ('Instruction', 'Instruction'),
        'icl': ('ICL', 'ICL'),
        'rag': ('RAG', 'RAG'),
        'cot': ('COT', 'COT'),
        'autopatch': ('AutoPatch', 'AutoPatch'),
        'fasterpy': ('FasterPy', 'FasterPy'),
        'effiskill': ('EffiSkill', 'EffiSkill'),
        'effilearner': ('Effi-Learner', 'Effi-Learner'),
        'effi-learner': ('Effi-Learner', 'Effi-Learner'),
        'sbllm': ('SBLLM', 'SBLLM'),
        'gbllm': ('GBLLM', 'GBLLM'),
    }
    if normalized not in labels:
        raise ValueError(f'Unsupported RQ2 method label: {method_label}')
    return labels[normalized]


def _upsert_csv(path, new_rows, key_columns, output_columns):
    output_path = Path(path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    new_dataframe = pd.DataFrame(new_rows, columns=output_columns)
    if output_path.is_file():
        existing = pd.read_csv(output_path)
        missing = set(output_columns) - set(existing.columns)
        if missing:
            raise ValueError(f'{output_path} is missing columns: {sorted(missing)}')
        if not new_dataframe.empty:
            key = tuple(str(new_dataframe.iloc[0][column]) for column in key_columns)
            matching_key = pd.Series(True, index=existing.index)
            for column, value in zip(key_columns, key):
                matching_key &= existing[column].astype(str) == value
            existing = existing.loc[~matching_key, output_columns]
        combined = pd.concat([existing, new_dataframe], ignore_index=True)
    else:
        combined = new_dataframe
    combined.to_csv(output_path, index=False)
    print(f'RQ2 input CSV updated: {output_path}')


def export_rq2_inputs(args):
    if not args.rq2_histogram_output and not args.rq2_venn_output:
        return
    if not args.rq2_dataset_label or not args.rq2_method_label:
        raise ValueError('--rq2-dataset-label and --rq2-method-label are required for RQ2 exports.')

    dataframe = pd.read_csv(DATASET_PATH)
    selected = _rq2_selected_results(dataframe)
    if args.case_id_column:
        case_id_column = args.case_id_column
    else:
        case_id_column = next(
            (name for name in ['submission_id_v0', 'case_id', 'problem_id', 'ID', 'id'] if name in dataframe.columns),
            None,
        )
    if args.rq2_venn_output and not case_id_column:
        raise ValueError('Use --case-id-column to identify cases for the Venn input CSV.')
    if case_id_column and case_id_column not in dataframe.columns:
        raise ValueError(f'Case ID column not found: {case_id_column}')

    counts = {'NC': 0, 'NO': 0, 'NH': 0, 'FH': 0}
    faster_than_human_case_ids = []
    for index in range(len(dataframe)):
        original_io = float(selected['original_io'][index])
        original_time = float(selected['original_time'][index])
        human_io = float(selected['human_io'][index])
        human_time = float(selected['human_time'][index])
        generated_io = float(selected['generated_io'][index])
        generated_time = float(selected['generated_time'][index])

        if original_io < STANDARD_CORRECT_IO_THRESHOLD or human_io < STANDARD_CORRECT_IO_THRESHOLD:
            continue
        if original_time >= INVALID_TIME or human_time >= INVALID_TIME:
            continue
        if generated_io < PREDICTED_CORRECT_IO_THRESHOLD or generated_time >= INVALID_TIME:
            category = 'NC'
        elif (human_time - generated_time) / generated_time > 0.1:
            category = 'FH'
        elif generated_time < original_time:
            category = 'NH'
        else:
            category = 'NO'
        counts[category] += 1
        if category == 'FH' and case_id_column:
            faster_than_human_case_ids.append(dataframe.iloc[index][case_id_column])

    total = sum(counts.values())
    if total == 0:
        raise ValueError('No valid rows remained for the RQ2 export.')
    histogram_method, venn_method = _rq2_method_labels(args.rq2_method_label)
    if args.rq2_histogram_output:
        row = {
            'dataset': args.rq2_dataset_label,
            'method': histogram_method,
            **{category: round(counts[category] * 100 / total, 2) for category in ['NC', 'NO', 'NH', 'FH']},
        }
        _upsert_csv(
            args.rq2_histogram_output,
            [row],
            ['dataset', 'method'],
            ['dataset', 'method', 'NC', 'NO', 'NH', 'FH'],
        )
    if args.rq2_venn_output:
        if venn_method is None:
            raise ValueError('ICL is included in the histogram but not in the five-set Venn plot.')
        rows = [
            {'dataset': args.rq2_dataset_label, 'method': venn_method, 'case_id': case_id}
            for case_id in faster_than_human_case_ids
        ]
        if rows:
            _upsert_csv(
                args.rq2_venn_output,
                rows,
                ['dataset', 'method'],
                ['dataset', 'method', 'case_id'],
            )
        else:
            output_path = Path(args.rq2_venn_output).expanduser()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if output_path.is_file():
                existing = pd.read_csv(output_path)
                existing = existing.loc[
                    ~((existing['dataset'].astype(str) == args.rq2_dataset_label) &
                      (existing['method'].astype(str) == venn_method))
                ]
                existing.to_csv(output_path, index=False)
            else:
                pd.DataFrame(columns=['dataset', 'method', 'case_id']).to_csv(output_path, index=False)
            print(f'RQ2 input CSV updated: {output_path}')




# #####################################################################################################################🔖💡✅🟨
def analyze_code_error_types_func(evaluation_result_list):

    error_type_list = []
    for evaluation_result_str in evaluation_result_list:
        evaluation_result_dict = eval(evaluation_result_str)
        single_error_type = evaluation_result_dict['Error_Type']
        if isinstance(single_error_type, list):
            error_type_list.extend(single_error_type)
        else:
            error_type_list.append(single_error_type)

    # Use Counter method
    counter_counts = Counter(error_type_list)
    # Only keep count >= 2
    # filtered = {err: cnt for err, cnt in counter_counts.items() if cnt >= 2}
    print("### Using Counter Error Type List Statistics Result: ",)
    pprint.pprint(counter_counts)
        




# #####################################################################################################################🔖💡✅🟨
def statistics_generate_io_filtering_top_k_func(Top_k):
    """
    4 double lists. First, I use the public IO pass rate greater than 0.99, then I select the index with the minimum public IO execution time,
    and then collect the private IO pass rate and execution time at the corresponding index:
    """
    # Read CSV file  
    df = pd.read_csv(f'{DATASET_PATH}')
    
    public_io_pass_double_list = [[], [], [], [], []]
    public_io_time_double_list = [[], [], [], [], []]
    generated_io_pass_double_list = [[], [], [], [], []]
    generated_io_time_double_list = [[], [], [], [], []]
    private_io_pass_double_list = [[], [], [], [], []]
    private_io_time_double_list = [[], [], [], [], []]
    for code_idx in range(5):
        public_io_pass_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__Public_IO_pass_rate_(%)'].tolist()
        public_io_time_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__Public_time(ms)'].tolist()
        generated_io_pass_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__Gen_IO_pass_rate_(%)'].tolist()
        generated_io_time_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__Gen_time(ms)'].tolist()
        private_io_pass_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__IO_pass_rate_(%)'].tolist()
        private_io_time_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__time(ms)'].tolist()

    assert type(public_io_pass_double_list[0][0]) == type(public_io_time_double_list[0][0]) == type(generated_io_pass_double_list[0][0]) == type(generated_io_time_double_list[0][0]) == type(private_io_pass_double_list[0][0]) == type(private_io_time_double_list[0][0]) == float, "### Not float type! "

    # -----------------------------------------------------------------------------------------------------------------------------------------------------------
    if Top_k == 1:
        selected_extreme_io_pass_rate_list, selected_min_execution_time_list = use_public_and_generated_io_evaluate_top_5_select_1_func(public_io_pass_double_list, public_io_time_double_list, generated_io_pass_double_list, generated_io_time_double_list, private_io_pass_double_list, private_io_time_double_list)
    elif Top_k == 3:
        selected_extreme_io_pass_rate_list, selected_min_execution_time_list = use_public_and_generated_io_evaluate_top_5_select_3_func(public_io_pass_double_list, public_io_time_double_list, generated_io_pass_double_list, generated_io_time_double_list, private_io_pass_double_list, private_io_time_double_list)
    elif Top_k == 5:
        selected_extreme_io_pass_rate_list, selected_min_execution_time_list = use_private_io_evaluate_top_generate_n_submit_n_func(private_io_pass_double_list, private_io_time_double_list)

    # -----------------------------------------------------------------------------------------------------------------------------------------------------------
    original_slow_code_io_list = df[f'{SLOW_CODE_NAME}__IO_pass_rate_(%)'].tolist()
    original_slow_code_time_list = df[f'{SLOW_CODE_NAME}__time(ms)'].tolist()
    assert len(original_slow_code_io_list) == len(selected_extreme_io_pass_rate_list) == len(original_slow_code_time_list) == len(selected_min_execution_time_list), "### Length mismatch! "
    assert average_io_accuracy_func(original_slow_code_io_list) == 100, "### Original slow code IO pass rate is not 100! "


    # -----------------------------------------------------------------------------------------------------------------------------------------------------------
    average_io_accuracy = average_io_accuracy_func(selected_extreme_io_pass_rate_list)
    print(f"\n### {COLUMN_PREFIX}, 5 @ {Top_k}, Average IO Pass Rate: {average_io_accuracy}")
    print(f"### Original Slow Code Time List, {COLUMN_PREFIX}_list, 5 @ {Top_k}:")
    optimization_ratio, speedup_ratio = output_optimization_metrics(original_slow_code_io_list, selected_extreme_io_pass_rate_list, original_slow_code_time_list, selected_min_execution_time_list)

    return average_io_accuracy, optimization_ratio, speedup_ratio





# ############################################################################################################################################################🔖💡✅🟨
def use_public_and_generated_io_evaluate_top_5_select_1_func(public_io_pass_double_list, public_io_time_double_list, generated_io_pass_double_list, generated_io_time_double_list, private_io_pass_double_list, private_io_time_double_list):
    """
    4 double lists. First, I use the public IO pass rate greater than 0.99, then I select the index with the minimum public IO execution time,
    and then collect the private IO pass rate and execution time at the corresponding index:
    """
    selected_extreme_io_pass_rate_list = []
    selected_min_execution_time_list = []
    for pie_index in range(len(private_io_pass_double_list[0])):
        # Step 1: Find candidate indices where public IO pass rate is greater than 0.99
        # core_candidate_list = [n for n in range(5) if public_io_pass_double_list[n][pie_index] >= PREDICTED_CORRECT_IO_THRESHOLD and generated_io_pass_double_list[n][pie_index] >= PREDICTED_CORRECT_IO_THRESHOLD]
        core_candidate_list = []  # Performance worse, deprecated
        all_candidate_list = [n for n in range(5) if public_io_pass_double_list[n][pie_index] >= PREDICTED_CORRECT_IO_THRESHOLD]
        if all_candidate_list == []:
            all_candidate_list = [n for n in range(5) if public_io_pass_double_list[n][pie_index] >= 0.05]

        # Step 2: If there are candidate indices, select the one with the minimum execution time
        if core_candidate_list:
            extreme_index = min(core_candidate_list, key=lambda n: (generated_io_time_double_list[n][pie_index]))
        elif all_candidate_list:
            extreme_index = min(all_candidate_list, key=lambda n: (generated_io_time_double_list[n][pie_index]))
        else:
            # If no candidate indices, use default value
            extreme_index = 0 
        
        # Extract the corresponding IO pass rate and execution time based on the selected index
        selected_extreme_io_pass_rate_list.append(private_io_pass_double_list[extreme_index][pie_index])
        selected_min_execution_time_list.append(private_io_time_double_list[extreme_index][pie_index])

    return selected_extreme_io_pass_rate_list, selected_min_execution_time_list


    
 

# ###########################################################################################################################################################################🔖💡✅🟨
def use_public_and_generated_io_evaluate_top_5_select_3_func(public_io_pass_double_list, public_io_time_double_list, generated_io_pass_double_list, generated_io_time_double_list, private_io_pass_double_list, private_io_time_double_list):
    """
    4 double lists. First, I use the public IO pass rate greater than 0.99, then I select the index with the minimum public IO execution time,
    and then collect the private IO pass rate and execution time at the corresponding index:
    """
    selected_extreme_io_pass_rate_list = []
    selected_min_execution_time_list = []
    for pie_index in range(len(private_io_pass_double_list[0])):
        # Step 1: Find candidate indices where public IO pass rate is greater than 0.99
        # core_candidate_list = [n for n in range(5) if public_io_pass_double_list[n][pie_index] >= PREDICTED_CORRECT_IO_THRESHOLD and generated_io_pass_double_list[n][pie_index] >= PREDICTED_CORRECT_IO_THRESHOLD]
        core_candidate_list = []  # Performance worse, deprecated
        all_candidate_list = [n for n in range(5) if public_io_pass_double_list[n][pie_index] >= PREDICTED_CORRECT_IO_THRESHOLD]
        if all_candidate_list == []:
            all_candidate_list = [n for n in range(5) if public_io_pass_double_list[n][pie_index] >= 0.05]

        # Step 2: If there are candidate indices, select the top three with minimum execution time
        if core_candidate_list:
            sorted_candidate_indices = sorted(core_candidate_list, key=lambda n: (generated_io_time_double_list[n][pie_index]))
            min_time_top_three_indices = sorted_candidate_indices[:3]  # Take top three indices with min time
        elif all_candidate_list:
            # Sort by public IO execution time, select top three indices
            sorted_candidate_indices = sorted(all_candidate_list, key=lambda n: (generated_io_time_double_list[n][pie_index]))
            min_time_top_three_indices = sorted_candidate_indices[:3]  # Take top three indices with min time
        else:
            # If no candidate indices, use default values and output warning
            min_time_top_three_indices = [0]

        # Step 3: Find candidate indices where private IO pass rate is greater than 0.99
        private_io_candidate_indices_list = [n for n in min_time_top_three_indices if private_io_pass_double_list[n][pie_index] >= PREDICTED_CORRECT_IO_THRESHOLD]
        if private_io_candidate_indices_list == []:
            private_io_candidate_indices_list = [n for n in min_time_top_three_indices if private_io_pass_double_list[n][pie_index] >= 0.05]
        if private_io_candidate_indices_list == []:
            private_io_candidate_indices_list = [n for n in min_time_top_three_indices if private_io_pass_double_list[n][pie_index] >= 0.0001]

        if private_io_candidate_indices_list:
            # Based on the selected top three indices, extract the corresponding private IO pass rate and execution time
            extreme_index = min(private_io_candidate_indices_list, key=lambda n: private_io_time_double_list[n][pie_index])
        else:
            extreme_index = min_time_top_three_indices[0]

        # Extract the corresponding IO pass rate and execution time based on the selected index
        selected_extreme_io_pass_rate_list.append(private_io_pass_double_list[extreme_index][pie_index])
        selected_min_execution_time_list.append(private_io_time_double_list[extreme_index][pie_index])

    return selected_extreme_io_pass_rate_list, selected_min_execution_time_list










# #####################################################################################################################🔖💡✅🟨
def statistics_generate_n_top_k_probability_filtering_func(Top_k):

    """
    4 double lists. First, I use the public IO pass rate greater than 0.99, then I select the index with the minimum public IO execution time,
    and then collect the private IO pass rate and execution time at the corresponding index:
    """
    # Read CSV file  
    df = pd.read_csv(f'{DATASET_PATH}')
    
    public_io_pass_double_list = [[], [], [], [], []]
    public_io_time_double_list = [[], [], [], [], []]
    generated_io_pass_double_list = [[], [], [], [], []]
    generated_io_time_double_list = [[], [], [], [], []]
    private_io_pass_double_list = [[], [], [], [], []]
    private_io_time_double_list = [[], [], [], [], []]
    for code_idx in range(5):
        public_io_pass_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__Public_IO_pass_rate_(%)'].tolist()
        public_io_time_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__Public_time(ms)'].tolist()
        generated_io_pass_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__Gen_IO_pass_rate_(%)'].tolist()
        generated_io_time_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__Gen_time(ms)'].tolist()
        private_io_pass_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__IO_pass_rate_(%)'].tolist()
        private_io_time_double_list[code_idx]     = df[f'{COLUMN_PREFIX}__Predict_Fast_code_{code_idx+1}__time(ms)'].tolist()
    
    assert type(public_io_pass_double_list[0][0]) == type(public_io_time_double_list[0][0]) == type(generated_io_pass_double_list[0][0]) == type(generated_io_time_double_list[0][0]) == type(private_io_pass_double_list[0][0]) == type(private_io_time_double_list[0][0]) == float, "### Not float type! "

    # if Top_k == 1:
    #     selected_extreme_io_pass_rate_list, selected_min_execution_time_list = use_max_probability_evaluate_top_5_select_1_func(private_io_pass_double_list, private_io_time_double_list, average_log_probability_double_list)
    # elif Top_k == 3:
    #     selected_extreme_io_pass_rate_list, selected_min_execution_time_list = use_max_probability_evaluate_top_5_select_3_func(private_io_pass_double_list, private_io_time_double_list, average_log_probability_double_list)

    if Top_k == 1:
        selected_extreme_io_pass_rate_list, selected_min_execution_time_list = use_public_and_generated_io_evaluate_top_5_select_1_func(public_io_pass_rate_double_list, public_io_execution_time_double_list, generated_io_pass_rate_double_list, generated_io_execution_time_double_list, private_io_pass_rate_double_list, private_io_execution_time_double_list)
    elif Top_k == 3:
        selected_extreme_io_pass_rate_list, selected_min_execution_time_list = use_public_and_generated_io_evaluate_top_5_select_3_func(public_io_pass_rate_double_list, public_io_execution_time_double_list, generated_io_pass_rate_double_list, generated_io_execution_time_double_list, private_io_pass_rate_double_list, private_io_execution_time_double_list)
    elif Top_k == 5:
        selected_extreme_io_pass_rate_list, selected_min_execution_time_list = use_private_io_evaluate_top_generate_n_submit_n_func(private_io_pass_rate_double_list, private_io_execution_time_double_list)
    

    # ------------------------------------------------------------------------------------------------------------------------
    original_slow_code_io_list = df['input__IO_pass_rate_(%)'].tolist()
    original_slow_code_time_list = df['input__time(ms)'].tolist()
    assert len(original_slow_code_io_list) == len(selected_extreme_io_pass_rate_list) == len(original_slow_code_time_list) == len(selected_min_execution_time_list), "### Length mismatch! "
    print(f"\n\n### Original Slow Code IO List, Average IO Pass Rate: {average_io_accuracy_func(original_slow_code_io_list)}")


    # -------------------------------------------------------------------------------------------------------------------------
    print(f"\n\n### {COLUMN_PREFIX}_list, 5 @ {Top_k} _Probability Filtering, Average IO Pass Rate: {average_io_accuracy_func(selected_extreme_io_pass_rate_list)}")
    print(f"\n\n### Original Slow Code Time List, {COLUMN_PREFIX}_list, 5 @ {Top_k} _Probability Filtering:")
    output_optimization_metrics(original_slow_code_io_list, selected_extreme_io_pass_rate_list, original_slow_code_time_list, selected_min_execution_time_list)




# #####################################################################################################################🔖💡✅🟨
def use_max_probability_evaluate_top_5_select_1_func(private_io_pass_rate_double_list, private_io_execution_time_double_list, average_log_probability_double_list):

    selected_max_io_pass_rate_list = []
    selected_max_execution_time_list = []
    for problem_index in range(len(private_io_pass_rate_double_list[0])):
        # Initialize: Assume the 0th index corresponds to the maximum log probability sum
        max_index = 0
        max_log = average_log_probability_double_list[0][problem_index]
        
        # Compare log probability sums of other code strips to find the max value and its index
        for i in range(1, 5):
            if average_log_probability_double_list[i][problem_index] > max_log:
                max_log = average_log_probability_double_list[i][problem_index]
                max_index = i

        # Extract the corresponding IO pass rate and execution time based on the selected index
        selected_max_io_pass_rate_list.append(private_io_pass_rate_double_list[max_index][problem_index])
        selected_max_execution_time_list.append(private_io_execution_time_double_list[max_index][problem_index])

    return selected_max_io_pass_rate_list, selected_max_execution_time_list






# #####################################################################################################################🔖💡✅🟨
def use_max_probability_evaluate_top_5_select_3_func(private_io_pass_rate_double_list, private_io_execution_time_double_list, average_log_probability_double_list):

    selected_max_io_pass_rate_list = []
    selected_max_execution_time_list = []
    for problem_index in range(len(private_io_pass_rate_double_list[0])):

        # Sort by average log probability, select top three indices
        sorted_candidate_indices = sorted([0, 1, 2, 3, 4], key=lambda idx: average_log_probability_double_list[idx][problem_index])
        max_avg_log_prob_top_three_indices = sorted_candidate_indices[2:] 

        # Find candidate indices where private IO pass rate is greater than 0.99
        private_io_candidate_indices_list = [idx for idx in max_avg_log_prob_top_three_indices if private_io_pass_rate_double_list[idx][problem_index] >= PREDICTED_CORRECT_IO_THRESHOLD]
        if private_io_candidate_indices_list == []:
            private_io_candidate_indices_list = [idx for idx in max_avg_log_prob_top_three_indices if private_io_pass_rate_double_list[idx][problem_index] >= 0.05]


        if private_io_candidate_indices_list:
            # Based on the selected top three indices, extract the corresponding private IO pass rate and execution time
            private_io_sorted_candidate_indices     = sorted(private_io_candidate_indices_list, key=lambda idx: private_io_execution_time_double_list[idx][problem_index])
            extreme_index   = private_io_sorted_candidate_indices[0]
        else:
            extreme_index = max_avg_log_prob_top_three_indices[0]


        # Extract the corresponding IO pass rate and execution time based on the selected index
        selected_max_io_pass_rate_list.append(private_io_pass_rate_double_list[extreme_index][problem_index])
        selected_max_execution_time_list.append(private_io_execution_time_double_list[extreme_index][problem_index])

    return selected_max_io_pass_rate_list, selected_max_execution_time_list







# #################################################################################################################################################
def parse_args():
    parser = argparse.ArgumentParser(
        description="Calculate RQ1 correctness, optimization, and speedup metrics."
    )
    parser.add_argument(
        "--dataset-path",
        required=True,
        help="Path to a downloaded/generated RQ1 CSV file.",
    )
    parser.add_argument(
        "--column-prefix",
        required=True,
        help="Column prefix for the method/round to evaluate.",
    )
    parser.add_argument(
        "--mode",
        type=int,
        default=0,
        choices=[0, 3, 4, 5, 6, 7, 8, 10, 21],
        help="Evaluation mode used by main(); the paper's aggregate report uses mode 0.",
    )
    parser.add_argument(
        "--output-path",
        help="Optional text file for the tab-separated metric summary.",
    )
    parser.add_argument(
        "--selection-strategy",
        choices=["nested_dual_cot", "original"],
        default="nested_dual_cot",
        help="Candidate selection protocol (default: nested_dual_cot, Paper v5 Sec. 6.7).",
    )
    parser.add_argument(
        "--early-stop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Paper v5 Sec. 4.5 early stopping on the cumulative pool (default: True; use --no-early-stop to disable).",
    )
    parser.add_argument(
        "--language",
        choices=["auto", "python", "cpp"],
        default="auto",
        help="Source language for lexical deduplication (default: auto).",
    )
    parser.add_argument(
        "--history-column-prefixes",
        help="Comma-separated candidate prefixes starting with COT (e.g., cot,epoch1,epoch2,epoch3).",
    )
    parser.add_argument("--rq2-histogram-output", help="Upsert this method's dataset,method,NC,NO,NH,FH row.")
    parser.add_argument("--rq2-venn-output", help="Upsert faster-than-human case IDs for the RQ2 Venn plot.")
    parser.add_argument("--rq2-dataset-label", choices=["PIE_Cpp", "PIE_Py"])
    parser.add_argument("--rq2-method-label", help="Instruction/direct, ICL, RAG, COT, SBLLM, or GBLLM.")
    parser.add_argument("--case-id-column", help="Stable case-ID column used by the Venn export.")
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    dataset_path = Path(args.dataset_path).expanduser()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: {dataset_path}")

    DATASET_PATH = str(dataset_path)
    COLUMN_PREFIX = args.column_prefix
    OUTPUT_PATH = args.output_path
    SELECTION_STRATEGY = args.selection_strategy
    EARLY_STOP = args.early_stop
    LANGUAGE = args.language
    if args.history_column_prefixes:
        HISTORY_EDIT_COLUMN_PREFIXES[:] = [
            p.strip() for p in args.history_column_prefixes.split(",") if p.strip()
        ]
    elif re.fullmatch(r"epoch\d+(?:_G\d+)?", COLUMN_PREFIX):
        r_num = _parse_round_number(COLUMN_PREFIX)
        HISTORY_EDIT_COLUMN_PREFIXES[:] = ["cot"] + [f"epoch{i}" for i in range(1, r_num + 1)]
    main(args.mode)
    export_rq2_inputs(args)
