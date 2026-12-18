#!/usr/bin/env bash
# =============================================================================
# 4 · Plug-and-play with other APD decoders (Tables A4, A5)
# =============================================================================
#   bash scripts/4_plug_and_play.sh                 # both
#   bash scripts/4_plug_and_play.sh soar            # or: dynamic_dllm
#
# TC-APD only changes which threshold a prediction is compared against:
#   soar          SOAR vs. SOAR + TC-APD: the global parallel-decoding threshold
#                 of SOAR is replaced by the token table (beam size 2).
#   dynamic_dllm  Dynamic-DLLM vs. Dynamic-DLLM + TC-APD: the token threshold is
#                 the base and Dynamic-DLLM's online correction is added,
#                 tau = tau_TC(x) + Delta,
#                 Delta <- Delta - alpha (1 - p_2nd) + beta (1 - cos(p_t, p_{t-1})),
#                 alpha = 0.001, beta = 0.0008.
# Benchmarks: GSM8K / MATH500 / HumanEval, Minerva-Math table, max threshold 0.90.
#
# Output: ${OUT_ROOT}/plug_and_play/<part>/...
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

PARTS="${*:-soar dynamic_dllm}"
BENCHMARKS="${BENCHMARKS:-gsm8k math500 humaneval}"

for part in ${PARTS}; do
  case "${part}" in
    soar)         methods="standard soar soar_tc_apd@0.90" ;;
    dynamic_dllm) methods="standard tc_apd@0.90 dynamic_dllm dynamic_dllm_tc_apd@0.90" ;;
    *) echo "Unknown part '${part}'" >&2; exit 1 ;;
  esac
  for bench in ${BENCHMARKS}; do
    for method in ${methods}; do
      run_eval "plug_and_play/${part}" "${bench}" "${method%@*}" "$(base_args),$(method_args "${method}" "${bench}")"
    done
  done
  summarize "${OUT_ROOT}/plug_and_play/${part}"
done
