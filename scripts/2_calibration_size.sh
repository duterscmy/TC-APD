#!/usr/bin/env bash
# =============================================================================
# 2 · Calibration-size ablation (Table 3)
# =============================================================================
#   bash scripts/2_calibration_size.sh
#
# How many calibration traces are needed? The full pipeline:
#   1. GPU: collect 5,000 Minerva-Math traces (skipped if already collected by
#      scripts/0_calibration.sh, or set TRACE_LOG=<path>);
#   2. CPU: build tables from random subsets of 100 / 200 / 500 / 1000 / 2000
#      traces, three independent subsets per size (seeds 2027 / 2028 / 2029);
#      5,000 traces = the shipped thresholds/llada-8b-instruct/minerva_math_5k.json;
#   3. GPU: evaluate TC-APD (0.90) with every table on GSM8K / MATH500 /
#      HumanEval, plus Standard and Fixed APD (0.90) as references.
# The summary reports each subset and the mean +- std over the three seeds.
#
# Output: ${OUT_ROOT}/calibration_size/{tables,<benchmark>/<run>}/
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

SIZES="${SIZES:-100 200 500 1000 2000}"
SEEDS="${SEEDS:-2027 2028 2029}"
BENCHMARKS="${BENCHMARKS:-gsm8k math500 humaneval}"
GROUP=calibration_size
TABLES="${OUT_ROOT}/${GROUP}/tables"

# --- 1. traces ---------------------------------------------------------------
TRACE_LOG="${TRACE_LOG:-$(trace_log minerva_math)}"
[[ -s "${TRACE_LOG}" ]] || collect_traces minerva_math

# --- 2. subset tables ----------------------------------------------------------
table_path() { echo "${TABLES}/seed$2/math_n$1_seed$2_token_threshold_grid_p99.5_mincount200_minaccepted100.json"; }
for seed in ${SEEDS}; do
  [[ -f "$(table_path "${SIZES##* }" "${seed}")" ]] && continue
  sizes_csv="$(echo "${SIZES}" | tr ' ' ',')"
  if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "${PYTHON} tools/calibrate_subsets.py ${TRACE_LOG} --seed ${seed} --sizes ${sizes_csv}"; continue; fi
  "${PYTHON}" tools/calibrate_subsets.py "${TRACE_LOG}" --output-dir "${TABLES}/seed${seed}" \
    --sizes "${sizes_csv}" --pool-size 5000 --seed "${seed}" \
    --rho 0.995 --min-count 200 --min-accepted 100 \
    --threshold-start 1.0 --threshold-end 0.01 --grid-step 0.005
done

# --- 3. evaluation -------------------------------------------------------------
for bench in ${BENCHMARKS}; do
  run_eval "${GROUP}" "${bench}" standard        "$(base_args),$(method_args standard "${bench}")"
  run_eval "${GROUP}" "${bench}" fixed_apd_t0.90 "$(base_args),$(method_args fixed_apd@0.90 "${bench}")"
  run_eval "${GROUP}" "${bench}" n5000 "$(base_args),$(TABLE="${TABLE_DIR}/minerva_math_5k.json" method_args tc_apd@0.90 "${bench}")"
  for size in ${SIZES}; do
    for seed in ${SEEDS}; do
      run_eval "${GROUP}" "${bench}" "n${size}_seed${seed}" \
        "$(base_args),$(TABLE="$(table_path "${size}" "${seed}")" method_args tc_apd@0.90 "${bench}")"
    done
  done
done

summarize "${OUT_ROOT}/${GROUP}"
