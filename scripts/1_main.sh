#!/usr/bin/env bash
# =============================================================================
# 1 · Main results on LLaDA-8B-Instruct (Table 1, Table 2, Figure 5)
# =============================================================================
#   bash scripts/1_main.sh                       # everything below
#   bash scripts/1_main.sh tc_apd@0.90 standard  # only some methods
#
# Benchmarks: GSM8K (0-shot CoT), MATH500, HumanEval. Generation length 256,
# 256 steps, block 32, greedy.
#
# Methods (Table 1)
#   standard                 one token per step
#   fixed_apd@0.80 / @0.90   global confidence threshold
#   tc_apd@0.80 / @0.90      ours, Minerva-Math table, tau_max = tau_default = value
#   wino                     threshold 0.6, back-threshold 0.9
#   prophet                  answer-prefix constraints, early commit
#   dynamic_dllm             alpha 0.01, beta 0.15
#   osdt                     cap 0.75 / eps 0.20 (math), 0.80 / 0.10 (code)
#   learn2pd                 L2P filter, accept threshold 0.96
# Threshold sweep (Figure 5): fixed_apd and tc_apd at 0.70 0.75 0.85 0.95
#   (0.80 and 0.90 come from Table 1). Disable with SWEEP=0.
# Throughput (Table 2): every run.log contains per-sample decode times.
#
# WINO needs model files with position-id support; they are prepared
# automatically in ${OUT_ROOT}/models/llada_wino (weights are symlinked).
#
# Output: ${OUT_ROOT}/main/<benchmark>/<method>/ and a summary table.
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

BENCHMARKS="${BENCHMARKS:-gsm8k math500 humaneval}"
TABLE1_METHODS="standard fixed_apd@0.80 fixed_apd@0.90 tc_apd@0.80 tc_apd@0.90 wino prophet dynamic_dllm osdt learn2pd"
SWEEP_THRESHOLDS="${SWEEP_THRESHOLDS:-0.70 0.75 0.85 0.95}"
GROUP=main

if [[ $# -gt 0 ]]; then
  METHODS="$*"
else
  METHODS="${TABLE1_METHODS}"
  if [[ "${SWEEP:-1}" == 1 ]]; then
    for thr in ${SWEEP_THRESHOLDS}; do METHODS+=" fixed_apd@${thr} tc_apd@${thr}"; done
  fi
fi

# Table 1 clips TC-APD thresholds from below at 0.05 on GSM8K / MATH500 and at
# 0.01 on HumanEval (only one calibrated token lies in between).
main_min_thr() { [[ "$1" == humaneval ]] && echo 0.01 || echo 0.05; }

limit_args=(); [[ -n "${LIMIT:-}" ]] && limit_args=(--limit "${LIMIT}")

run_wino() {
  local bench="$1" model_dir="${WINO_MODEL_PATH:-${OUT_ROOT}/models/llada_wino}"
  if [[ ! -f "${model_dir}/modeling_llada.py" && "${DRY_RUN:-0}" != 1 ]]; then
    bash baselines/wino/prepare_wino_model.sh "${MODEL_PATH}" "${model_dir}"
  fi
  local run_dir="${OUT_ROOT}/${GROUP}/${bench}/wino"
  # shellcheck disable=SC2206,SC2207
  local cmd=(${LAUNCHER} baselines/wino/eval_llada_wino.py $(task_args "${bench}")
             --model llada_wino --batch_size 1 --log_samples --output_path "${run_dir}" "${limit_args[@]}"
             --model_args "model_path=${model_dir},gen_length=256,steps=256,block_length=32,threshold=0.6,threshold_back=0.9")
  run_cmd "${run_dir}" "${cmd[@]}"
}

run_learn2pd() {
  local bench="$1" task
  case "${bench}" in
    gsm8k) task="gsm8k_cot_zeroshot" ;;
    math500) task="minerva_math500 --include_path ${TCAPD_ROOT}/tasks" ;;
    humaneval) task="humaneval" ;;
  esac
  local run_dir="${OUT_ROOT}/${GROUP}/${bench}/learn2pd"
  # Learn2PD ships its own LLaDA wrapper; it is run from its directory.
  local cmd=(bash -c "cd '${TCAPD_ROOT}/baselines/learn2pd' && ${LAUNCHER} eval_llada.py --tasks ${task} \
    --model llada_dist --confirm_run_unsafe_code --num_fewshot 0 --log_samples --output_path '${run_dir}' ${limit_args[*]} \
    --model_args model_path=${MODEL_PATH},gen_length=256,steps=256,block_length=32,method=L2P,accept_thres=0.96")
  run_cmd "${run_dir}" "${cmd[@]}"
}

for method in ${METHODS}; do
  for bench in ${BENCHMARKS}; do
    case "${method}" in
      wino)     run_wino "${bench}" ;;
      learn2pd) run_learn2pd "${bench}" ;;
      tc_apd@*)
        args="$(MIN_THR="$(main_min_thr "${bench}")" method_args "${method}" "${bench}")"
        run_eval "${GROUP}" "${bench}" "${method/@/_t}" "$(base_args),${args}" ;;
      *)
        run_eval "${GROUP}" "${bench}" "${method/@/_t}" "$(base_args),$(method_args "${method}" "${bench}")" ;;
    esac
  done
done

summarize "${OUT_ROOT}/${GROUP}"
