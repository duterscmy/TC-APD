#!/usr/bin/env bash
# Accuracy-speedup trade-off over operating points (Figure 5; full numbers in
# Table A2): Fixed APD vs. TC-APD for maximum thresholds 0.70 ... 0.95.
#
# Usage: bash scripts/1_main/threshold_sweep.sh
#   THRESHOLDS="0.70 0.75 0.80 0.85 0.90 0.95"   BENCHMARKS="gsm8k math500 humaneval"
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

THRESHOLDS="${THRESHOLDS:-0.70 0.75 0.80 0.85 0.90 0.95}"
BENCHMARKS="${BENCHMARKS:-gsm8k math500 humaneval}"
GROUP=main_threshold_sweep
main_min_thr() { [[ "$1" == humaneval ]] && echo 0.01 || echo 0.05; }

for bench in ${BENCHMARKS}; do
  run_eval "${GROUP}" "${bench}" standard "$(base_args),$(method_args standard "${bench}")"
  for thr in ${THRESHOLDS}; do
    run_eval "${GROUP}" "${bench}" "fixed_apd_t${thr}" "$(base_args),$(method_args "fixed_apd@${thr}" "${bench}")"
    args="$(MIN_THR="$(main_min_thr "${bench}")" method_args "tc_apd@${thr}" "${bench}")"
    run_eval "${GROUP}" "${bench}" "tc_apd_t${thr}" "$(base_args),${args}"
  done
done

summarize "${OUT_ROOT}/${GROUP}"
