#!/usr/bin/env bash
# Few-shot transfer (Figure 6): apply the zero-shot Minerva-Math table to
# 3-shot MATH500 without recalibration, Fixed APD vs. TC-APD over thresholds.
#
# Usage: bash scripts/3_generalization/fewshot_math500.sh   [THRESHOLDS="0.75 0.80 0.85 0.90 0.95"]
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

THRESHOLDS="${THRESHOLDS:-0.75 0.80 0.85 0.90 0.95}"
# Our original 3-shot run used the pooled mixed-domain table (calibrated on
# zero-shot traces); set FEWSHOT_TABLE to try another table.
FEWSHOT_TABLE="${FEWSHOT_TABLE:-${TABLE_DIR}/mixed_15k.json}"
GROUP=generalization_fewshot
bench=math500_3shot

run_eval "${GROUP}" "${bench}" standard "$(base_args),$(method_args standard "${bench}")"
for thr in ${THRESHOLDS}; do
  run_eval "${GROUP}" "${bench}" "fixed_apd_t${thr}" "$(base_args),$(method_args "fixed_apd@${thr}" "${bench}")"
  run_eval "${GROUP}" "${bench}" "tc_apd_t${thr}"    "$(base_args),$(TABLE="${FEWSHOT_TABLE}" MIN_THR=0.05 method_args "tc_apd@${thr}" "${bench}")"
done

summarize "${OUT_ROOT}/${GROUP}"
