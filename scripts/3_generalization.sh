#!/usr/bin/env bash
# =============================================================================
# 3 · Generalization without recalibration (Table 5, Figure 6, Table A16)
# =============================================================================
#   bash scripts/3_generalization.sh                   # all parts
#   bash scripts/3_generalization.sh cross_domain      # one or more parts
#
# Parts
#   cross_domain      Table 5: IFEval, ARC-Challenge, XSum (fixed 500-example
#                     subset, seed 2027, built on first use), MGSM-Chinese; chat
#                     template. Standard / Fixed APD (0.90) / TC-APD (0.90) with
#                     the ACE-Code table and with the Minerva-Math table.
#   fewshot           Figure 6: 3-shot MATH500, Fixed APD vs. TC-APD at
#                     0.75 ... 0.95, using a table calibrated on zero-shot traces
#                     (the pooled mixed-domain table; override with FEWSHOT_TABLE).
#   inference_config  Table A16 (top): block length 8, generation length 512 and
#                     the chat-template prompt format.
#   model_variants    Table A16 (bottom): an INT8 GPTQ checkpoint and a GRPO
#                     fine-tuned checkpoint, reusing the LLaDA-8B-Instruct table.
#                     Needs INT8_MODEL_PATH and/or GRPO_MODEL_PATH (skipped if
#                     unset); INT8 needs auto-gptq + optimum. As in the paper,
#                     INT8 GSM8K / MATH500 use the first 300 examples.
# SpeedUp is always relative to Standard decoding under the same setting.
#
# Output: ${OUT_ROOT}/generalization/<part>/...
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

PARTS="${*:-cross_domain fewshot inference_config model_variants}"
MATH_BENCHMARKS="gsm8k math500 humaneval"
GROUP=generalization

cross_domain() {
  local g="${GROUP}/cross_domain"
  if [[ ! -f data/xsum_500/test.jsonl && "${DRY_RUN:-0}" != 1 ]]; then
    "${PYTHON}" tools/prepare_xsum_500.py --output-dir data/xsum_500 --model-path "${MODEL_PATH}"
  fi
  for bench in ifeval arc_challenge xsum mgsm_zh; do
    run_eval "${g}" "${bench}" standard            "$(base_args),$(method_args standard "${bench}")"
    run_eval "${g}" "${bench}" fixed_apd_t0.90     "$(base_args),$(method_args fixed_apd@0.90 "${bench}")"
    run_eval "${g}" "${bench}" tc_apd_acecode      "$(base_args),$(TABLE="${TABLE_DIR}/acecode_5k.json" method_args tc_apd@0.90 "${bench}")"
    run_eval "${g}" "${bench}" tc_apd_minerva_math "$(base_args),$(TABLE="${TABLE_DIR}/minerva_math_5k.json" method_args tc_apd@0.90 "${bench}")"
  done
  summarize "${OUT_ROOT}/${g}"
}

fewshot() {
  local g="${GROUP}/fewshot" bench=math500_3shot table="${FEWSHOT_TABLE:-${TABLE_DIR}/mixed_15k.json}"
  run_eval "${g}" "${bench}" standard "$(base_args),$(method_args standard "${bench}")"
  for thr in 0.75 0.80 0.85 0.90 0.95; do
    run_eval "${g}" "${bench}" "fixed_apd_t${thr}" "$(base_args),$(method_args "fixed_apd@${thr}" "${bench}")"
    run_eval "${g}" "${bench}" "tc_apd_t${thr}"    "$(base_args),$(TABLE="${table}" MIN_THR=0.05 method_args "tc_apd@${thr}" "${bench}")"
  done
  summarize "${OUT_ROOT}/${g}"
}

inference_config() {
  local config gl bl extra
  for config in block8 len512 chat_template; do
    gl=256; bl=32; extra=()
    case "${config}" in
      block8)        bl=8 ;;
      len512)        gl=512 ;;
      chat_template) extra=(--apply_chat_template) ;;
    esac
    for bench in ${MATH_BENCHMARKS}; do
      for method in standard fixed_apd@0.90 tc_apd@0.90; do
        run_eval "${GROUP}/inference_config/${config}" "${bench}" "${method/@/_t}" \
          "$(base_args "${gl}" "${bl}"),$(method_args "${method}" "${bench}")" "${extra[@]}"
      done
    done
    summarize "${OUT_ROOT}/${GROUP}/inference_config/${config}"
  done
}

model_variants() {
  local variant path extra limit
  for variant in int8 grpo; do
    if [[ "${variant}" == int8 ]]; then path="${INT8_MODEL_PATH:-}"; extra=",quantized=true"
    else path="${GRPO_MODEL_PATH:-}"; extra=""; fi
    if [[ -z "${path}" ]]; then
      echo "[skip] model_variants/${variant}: set ${variant^^}_MODEL_PATH to run it"; continue
    fi
    if [[ "${variant}" == int8 && "${DRY_RUN:-0}" != 1 ]]; then
      "${PYTHON}" tools/prepare_gptq_checkpoint.py --checkpoint "${path}" --base-model "${MODEL_PATH}"
    fi
    for bench in ${MATH_BENCHMARKS}; do
      limit="${LIMIT:-}"
      [[ "${variant}" == int8 && "${bench}" != humaneval && -z "${limit}" ]] && limit=300
      for method in standard fixed_apd@0.90 tc_apd@0.90; do
        LIMIT="${limit}" run_eval "${GROUP}/model_variants/${variant}" "${bench}" "${method/@/_t}" \
          "model_path=${path},tokenizer_path=${MODEL_PATH}${extra},gen_length=256,steps=256,block_length=32,$(method_args "${method}" "${bench}")"
      done
    done
    summarize "${OUT_ROOT}/${GROUP}/model_variants/${variant}"
  done
}

for part in ${PARTS}; do
  case "${part}" in
    cross_domain|fewshot|inference_config|model_variants) "${part}" ;;
    *) echo "Unknown part '${part}'" >&2; exit 1 ;;
  esac
done
