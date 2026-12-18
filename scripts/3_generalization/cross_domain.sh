#!/usr/bin/env bash
# Cross-domain / cross-lingual generalization without task-specific
# recalibration (Table 5): IFEval, ARC-Challenge, XSum (500), MGSM-Chinese.
# TC-APD reuses the Minerva-Math or the ACE-Code table unchanged.
#
# Usage: bash scripts/3_generalization/cross_domain.sh
#   BENCHMARKS="ifeval arc_challenge xsum mgsm_zh"
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

BENCHMARKS="${BENCHMARKS:-ifeval arc_challenge xsum mgsm_zh}"
GROUP=generalization_cross_domain

if [[ " ${BENCHMARKS} " == *" xsum "* && ! -f data/xsum_500/test.jsonl && "${DRY_RUN:-0}" != 1 ]]; then
  echo "[prep] building the fixed XSum-500 subset (seed 2027)"
  "${PYTHON}" tools/prepare_xsum_500.py --output-dir data/xsum_500 --model-path "${MODEL_PATH}"
fi

for bench in ${BENCHMARKS}; do
  run_eval "${GROUP}" "${bench}" standard          "$(base_args),$(method_args standard "${bench}")"
  run_eval "${GROUP}" "${bench}" fixed_apd_t0.90   "$(base_args),$(method_args fixed_apd@0.90 "${bench}")"
  run_eval "${GROUP}" "${bench}" tc_apd_acecode    "$(base_args),$(TABLE="${TABLE_DIR}/acecode_5k.json" method_args tc_apd@0.90 "${bench}")"
  run_eval "${GROUP}" "${bench}" tc_apd_minerva_math "$(base_args),$(TABLE="${TABLE_DIR}/minerva_math_5k.json" method_args tc_apd@0.90 "${bench}")"
done

summarize "${OUT_ROOT}/${GROUP}"
