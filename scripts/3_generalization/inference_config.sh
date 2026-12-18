#!/usr/bin/env bash
# Transfer across inference configurations (Table A16, upper part): the same
# Minerva-Math table is reused for block size 8, generation length 512 and the
# chat-template prompt format. Speedup is relative to Standard decoding under
# the same configuration.
#
# Usage: bash scripts/3_generalization/inference_config.sh [block8] [len512] [chat_template]
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

CONFIGS="${*:-block8 len512 chat_template}"
BENCHMARKS="${BENCHMARKS:-gsm8k math500 humaneval}"
GROUP=generalization_inference_config

for config in ${CONFIGS}; do
  gl=256; bl=32; extra=()
  case "${config}" in
    block8)        bl=8 ;;
    len512)        gl=512 ;;
    chat_template) extra=(--apply_chat_template) ;;
    *) echo "Unknown config '${config}'" >&2; exit 1 ;;
  esac
  for bench in ${BENCHMARKS}; do
    for method in standard fixed_apd@0.90 tc_apd@0.90; do
      run_eval "${GROUP}/${config}" "${bench}" "${method/@/_t}" \
        "$(base_args "${gl}" "${bl}"),$(method_args "${method}" "${bench}")" "${extra[@]}"
    done
  done
  summarize "${OUT_ROOT}/${GROUP}/${config}"
done
