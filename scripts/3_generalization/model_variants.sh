#!/usr/bin/env bash
# Transfer across model variants (Table A16, lower part): reuse the table
# calibrated on LLaDA-8B-Instruct for an INT8 GPTQ checkpoint and a
# GRPO-fine-tuned checkpoint, without recalibration.
#
# Usage: INT8_MODEL_PATH=... GRPO_MODEL_PATH=... bash scripts/3_generalization/model_variants.sh [int8] [grpo]
#
#   INT8_MODEL_PATH  8-bit GPTQ LLaDA-8B-Instruct checkpoint. Run once
#                    python tools/prepare_gptq_checkpoint.py --checkpoint $INT8_MODEL_PATH --base-model $MODEL_PATH
#                    and use an environment with auto-gptq/optimum installed.
#                    Following the paper, GSM8K and MATH500 use the first 300
#                    examples (INT8_LIMIT) and HumanEval is evaluated in full.
#   GRPO_MODEL_PATH  LLaDA-8B-Instruct fine-tuned with GRPO on GSM8K.
# Both variants reuse the tokenizer of MODEL_PATH.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

VARIANTS="${*:-int8 grpo}"
BENCHMARKS="${BENCHMARKS:-gsm8k math500 humaneval}"
INT8_LIMIT="${INT8_LIMIT:-300}"
GROUP=generalization_model_variant

for variant in ${VARIANTS}; do
  case "${variant}" in
    int8)
      : "${INT8_MODEL_PATH:?Set INT8_MODEL_PATH}"
      variant_args="model_path=${INT8_MODEL_PATH},tokenizer_path=${MODEL_PATH},quantized=true" ;;
    grpo)
      : "${GRPO_MODEL_PATH:?Set GRPO_MODEL_PATH}"
      variant_args="model_path=${GRPO_MODEL_PATH},tokenizer_path=${MODEL_PATH}" ;;
    *) echo "Unknown variant '${variant}'" >&2; exit 1 ;;
  esac
  for bench in ${BENCHMARKS}; do
    limit="${LIMIT:-}"
    [[ "${variant}" == int8 && "${bench}" != humaneval && -z "${limit}" ]] && limit="${INT8_LIMIT}"
    for method in standard fixed_apd@0.90 tc_apd@0.90; do
      LIMIT="${limit}" run_eval "${GROUP}/${variant}" "${bench}" "${method/@/_t}" \
        "${variant_args},gen_length=256,steps=256,block_length=32,$(method_args "${method}" "${bench}")"
    done
  done
  summarize "${OUT_ROOT}/${GROUP}/${variant}"
done
