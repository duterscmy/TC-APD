#!/usr/bin/env bash
# Calibration-size ablation, step 2: evaluate TC-APD (max threshold 0.90) with
# tables built from 100 ... 5,000 calibration traces (Table 3).
# Standard decoding and Fixed APD (0.90) are run once as references.
#
# Usage: bash scripts/2_calibration_size/run.sh
#   SIZES="100 200 500 1000 2000"  SEEDS="2027 2028 2029"  BENCHMARKS="gsm8k math500 humaneval"
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

SIZES="${SIZES:-100 200 500 1000 2000}"
SEEDS="${SEEDS:-2027 2028 2029}"
BENCHMARKS="${BENCHMARKS:-gsm8k math500 humaneval}"
SUBSET_DIR="${SUBSET_DIR:-${TABLE_DIR}/calibration_size}"
GROUP=calibration_size

for bench in ${BENCHMARKS}; do
  run_eval "${GROUP}" "${bench}" standard "$(base_args),$(method_args standard "${bench}")"
  run_eval "${GROUP}" "${bench}" fixed_apd_t0.90 "$(base_args),$(method_args fixed_apd@0.90 "${bench}")"
  # 5,000 traces = the full calibration pool (the main-paper table).
  run_eval "${GROUP}" "${bench}" n5000 "$(base_args),$(TABLE="${TABLE_DIR}/minerva_math_5k.json" method_args tc_apd@0.90 "${bench}")"
  for size in ${SIZES}; do
    for seed in ${SEEDS}; do
      table="${SUBSET_DIR}/seed${seed}/math_n${size}_seed${seed}_token_threshold_grid_p99.5_mincount200_minaccepted100.json"
      [[ -f "${table}" || "${DRY_RUN:-0}" == 1 ]] || { echo "Missing ${table}; run build_tables.sh first" >&2; exit 1; }
      run_eval "${GROUP}" "${bench}" "n${size}_seed${seed}" "$(base_args),$(TABLE="${table}" method_args tc_apd@0.90 "${bench}")"
    done
  done
done

# Rows named n<size>_seed<k> are additionally reported as mean +- sample std.
summarize "${OUT_ROOT}/${GROUP}"
