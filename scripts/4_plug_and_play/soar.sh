#!/usr/bin/env bash
# Plug-and-play integration with SOAR (Appendix B.2, Table A4): only SOAR's
# global parallel-decoding threshold is replaced by the token-level table.
#
# Usage: bash scripts/4_plug_and_play/soar.sh   [BENCHMARKS="gsm8k math500 humaneval"]
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

BENCHMARKS="${BENCHMARKS:-gsm8k math500 humaneval}"
GROUP=plug_and_play_soar

for bench in ${BENCHMARKS}; do
  run_eval "${GROUP}" "${bench}" standard    "$(base_args),$(method_args standard "${bench}")"
  run_eval "${GROUP}" "${bench}" soar        "$(base_args),$(method_args soar "${bench}")"
  run_eval "${GROUP}" "${bench}" soar_tc_apd "$(base_args),$(method_args soar_tc_apd@0.90 "${bench}")"
done

summarize "${OUT_ROOT}/${GROUP}"
