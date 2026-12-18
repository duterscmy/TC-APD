#!/usr/bin/env bash
# Main results on LLaDA-8B-Instruct (Table 1).
#
# Usage: bash scripts/1_main/run.sh [method ...]
#   methods: standard fixed_apd@0.80 fixed_apd@0.90 tc_apd@0.80 tc_apd@0.90
#            wino prophet dynamic_dllm osdt learn2pd
#   (default: all of the above)
# Benchmarks default to "gsm8k math500 humaneval"; override with BENCHMARKS=...
#
# WINO needs WINO_MODEL_PATH (see baselines/wino/prepare_wino_model.sh).
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

BENCHMARKS="${BENCHMARKS:-gsm8k math500 humaneval}"
DEFAULT_METHODS="standard fixed_apd@0.80 fixed_apd@0.90 tc_apd@0.80 tc_apd@0.90 wino prophet dynamic_dllm osdt learn2pd"
METHODS="${*:-${DEFAULT_METHODS}}"
GROUP=main

# The Table 1 TC-APD runs clip thresholds from below at 0.05 on GSM8K/MATH500
# and at 0.01 on HumanEval (only one calibrated token lies in [0.01, 0.05)).
main_min_thr() { [[ "$1" == humaneval ]] && echo 0.01 || echo 0.05; }

l2pd_task() {
  case "$1" in
    gsm8k) echo gsm8k_cot_zeroshot ;;
    math500) echo "minerva_math500 --include_path ${TCAPD_ROOT}/tasks" ;;
    humaneval) echo humaneval ;;
  esac
}

for method in ${METHODS}; do
  for bench in ${BENCHMARKS}; do
    run_name="${method/@/_t}"
    case "${method}" in
      wino)
        : "${WINO_MODEL_PATH:?Set WINO_MODEL_PATH (bash baselines/wino/prepare_wino_model.sh \$MODEL_PATH <dir>)}"
        run_dir="${OUT_ROOT}/${GROUP}/${bench}/wino"
        limit_args=(); [[ -n "${LIMIT:-}" ]] && limit_args=(--limit "${LIMIT}")
        # shellcheck disable=SC2206,SC2207
        cmd=(${LAUNCHER} baselines/wino/eval_llada_wino.py $(task_args "${bench}")
             --model llada_wino --batch_size 1 --log_samples --output_path "${run_dir}" "${limit_args[@]}"
             --model_args "model_path=${WINO_MODEL_PATH},gen_length=${GEN_LENGTH},steps=${GEN_LENGTH},block_length=${BLOCK_LENGTH},threshold=0.6,threshold_back=0.9")
        run_cmd "${run_dir}" "${cmd[@]}"
        ;;
      learn2pd)
        run_dir="${OUT_ROOT}/${GROUP}/${bench}/learn2pd"
        limit_args=(); [[ -n "${LIMIT:-}" ]] && limit_args=(--limit "${LIMIT}")
        # Learn2PD uses its own LLaDA wrapper and a small learned filter (accept threshold 0.96).
        # shellcheck disable=SC2206
        cmd=(bash -c "cd '${TCAPD_ROOT}/baselines/learn2pd' && ${LAUNCHER} eval_llada.py --tasks $(l2pd_task "${bench}") \
             --model llada_dist --confirm_run_unsafe_code --num_fewshot 0 --log_samples --output_path '${run_dir}' ${limit_args[*]} \
             --model_args model_path=${MODEL_PATH},gen_length=${GEN_LENGTH},steps=${GEN_LENGTH},block_length=${BLOCK_LENGTH},method=L2P,accept_thres=0.96")
        run_cmd "${run_dir}" "${cmd[@]}"
        ;;
      tc_apd@*)
        args="$(MIN_THR="$(main_min_thr "${bench}")" method_args "${method}" "${bench}")"
        run_eval "${GROUP}" "${bench}" "${run_name}" "$(base_args),${args}"
        ;;
      *)
        run_eval "${GROUP}" "${bench}" "${run_name}" "$(base_args),$(method_args "${method}" "${bench}")"
        ;;
    esac
  done
done

summarize "${OUT_ROOT}/${GROUP}"
