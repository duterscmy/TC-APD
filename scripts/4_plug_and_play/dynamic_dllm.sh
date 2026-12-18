#!/usr/bin/env bash
# Plug-and-play integration with Dynamic-DLLM (Appendix B.3, Table A5): the
# TC-APD threshold is the per-position base threshold and Dynamic-DLLM's
# online correction (alpha = 0.001, beta = 0.0008) is added on top.
#
# Usage: bash scripts/4_plug_and_play/dynamic_dllm.sh   [BENCHMARKS="gsm8k math500 humaneval"]
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

BENCHMARKS="${BENCHMARKS:-gsm8k math500 humaneval}"
GROUP=plug_and_play_dynamic_dllm

for bench in ${BENCHMARKS}; do
  run_eval "${GROUP}" "${bench}" standard            "$(base_args),$(method_args standard "${bench}")"
  run_eval "${GROUP}" "${bench}" tc_apd_t0.90        "$(base_args),$(method_args tc_apd@0.90 "${bench}")"
  run_eval "${GROUP}" "${bench}" dynamic_dllm        "$(base_args),$(method_args dynamic_dllm "${bench}")"
  run_eval "${GROUP}" "${bench}" dynamic_dllm_tc_apd "$(base_args),$(method_args dynamic_dllm_tc_apd@0.90 "${bench}")"
done

summarize "${OUT_ROOT}/${GROUP}"
