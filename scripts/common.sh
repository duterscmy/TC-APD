#!/usr/bin/env bash
# Shared settings and helpers for scripts/[0-4]_*.sh. Source, don't run.
#
# Required:
#   MODEL_PATH   local directory of LLaDA-8B-Instruct
# Optional:
#   OUT_ROOT     where logs and results go                (default: outputs)
#   LAUNCHER     how a Python entry point is started      (default: "accelerate launch --num_processes 1")
#                e.g. "accelerate launch --num_processes 4" or "srun python"
#   BENCHMARKS   restrict the benchmarks of a script      (default: per script)
#   LIMIT        only the first N examples (smoke test)
#   DRY_RUN=1    print the commands instead of running them
#   PYTHON       interpreter for CPU-side tools           (default: python)
#   TABLE        TC-APD threshold table                   (default: Minerva-Math 5k, as in the paper)
#
# Every run writes ${OUT_ROOT}/<group>/<benchmark>/<run>/run.log plus the
# lm-eval results; runs that already have results are skipped, so scripts can
# be restarted after an interruption.

set -euo pipefail

TCAPD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${TCAPD_ROOT}"

: "${MODEL_PATH:?Set MODEL_PATH to your local LLaDA-8B-Instruct directory}"
OUT_ROOT="${OUT_ROOT:-outputs}"
mkdir -p "${OUT_ROOT}" && OUT_ROOT="$(cd "${OUT_ROOT}" && pwd)"   # absolute path
LAUNCHER="${LAUNCHER:-accelerate launch --num_processes 1}"
PYTHON="${PYTHON:-python}"
TABLE_DIR="${TCAPD_ROOT}/thresholds/llada-8b-instruct"
TABLE="${TABLE:-${TABLE_DIR}/minerva_math_5k.json}"

GEN_LENGTH="${GEN_LENGTH:-256}"
BLOCK_LENGTH="${BLOCK_LENGTH:-32}"

export HF_ALLOW_CODE_EVAL=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${TCAPD_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# ---------------------------------------------------------------------------
# Benchmarks: key -> lm-eval task name + task-specific flags
# ---------------------------------------------------------------------------
task_args() {
  case "$1" in
    gsm8k)         echo "--tasks gsm8k_cot_zeroshot --num_fewshot 0" ;;
    math500)       echo "--tasks minerva_math500 --num_fewshot 0 --include_path ${TCAPD_ROOT}/tasks" ;;
    math500_3shot) echo "--tasks minerva_math500 --num_fewshot 3 --include_path ${TCAPD_ROOT}/tasks" ;;
    humaneval)     echo "--tasks humaneval --num_fewshot 0 --confirm_run_unsafe_code" ;;
    ifeval)        echo "--tasks ifeval --num_fewshot 0 --apply_chat_template" ;;
    arc_challenge) echo "--tasks arc_challenge_chat --num_fewshot 0 --apply_chat_template" ;;
    xsum)          echo "--tasks xsum_500 --num_fewshot 0 --apply_chat_template --include_path ${TCAPD_ROOT}/tasks" ;;
    mgsm_zh)       echo "--tasks mgsm_native_cot_zh --num_fewshot 0 --apply_chat_template" ;;
    *) echo "Unknown benchmark '$1'" >&2; return 1 ;;
  esac
}

# ---------------------------------------------------------------------------
# Decoding methods: method spec -> extra --model_args
#   standard | fixed_apd@<thr> | tc_apd@<max_thr> | soar | soar_tc_apd
#   dynamic_dllm | dynamic_dllm_tc_apd | prophet | osdt
# TC-APD uses the same value for the maximum and the default threshold
# (tau_max = tau_default, Section 4.1). MIN_THR is the lower clip.
# ---------------------------------------------------------------------------
MIN_THR="${MIN_THR:-0.01}"

method_args() {
  local method="$1" bench="$2" name thr
  name="${method%%@*}"
  thr="${method#*@}"; [[ "${thr}" == "${method}" ]] && thr="0.90"
  case "${name}" in
    standard)
      echo "decoder=standard" ;;
    fixed_apd)
      echo "decoder=fixed_apd,confidence_threshold=${thr},min_parallel_tokens=1" ;;
    tc_apd)
      echo "decoder=tc_apd,threshold_path=${TABLE},max_threshold=${thr},default_threshold=${thr},min_threshold=${MIN_THR},min_parallel_tokens=1" ;;
    soar)
      echo "decoder=soar" ;;
    soar_tc_apd)
      echo "decoder=soar_tc_apd,threshold_path=${TABLE},max_threshold=${thr},default_threshold=${thr},min_threshold=${MIN_THR},min_parallel_tokens=1" ;;
    dynamic_dllm)
      echo "decoder=dynamic_dllm" ;;
    dynamic_dllm_tc_apd)
      echo "decoder=dynamic_dllm_tc_apd,threshold_path=${TABLE},max_threshold=${thr},default_threshold=${thr},min_threshold=${MIN_THR},pd_alpha=0.001,pd_beta=0.0008" ;;
    prophet)
      if [[ "${bench}" == humaneval ]]; then
        echo "decoder=prophet,constraints_text=100:return,answer_length=5"
      else
        echo "decoder=prophet,constraints_text=100:The|101:answer|102:is,answer_length=5"
      fi ;;
    osdt)
      if [[ "${bench}" == humaneval ]]; then
        echo "decoder=osdt,osdt_threshold_cap=0.80,osdt_epsilon_ratio=0.10"
      else
        echo "decoder=osdt,osdt_threshold_cap=0.75,osdt_epsilon_ratio=0.20"
      fi ;;
    *) echo "Unknown method '${method}'" >&2; return 1 ;;
  esac
}

# ---------------------------------------------------------------------------
# run_eval <group> <bench> <run_name> <model_args> [extra lm-eval args...]
# Writes   ${OUT_ROOT}/<group>/<bench>/<run_name>/{run.log, results_*.json, samples_*.jsonl}
# ---------------------------------------------------------------------------
run_eval() {
  local group="$1" bench="$2" run_name="$3" model_args="$4"
  shift 4
  local run_dir="${OUT_ROOT}/${group}/${bench}/${run_name}"
  local limit_args=()
  [[ -n "${LIMIT:-}" ]] && limit_args=(--limit "${LIMIT}")

  # shellcheck disable=SC2206,SC2207  # LAUNCHER and task_args are split on purpose
  local cmd=(${LAUNCHER} eval_llada.py $(task_args "${bench}")
             --model llada_dist --batch_size 1 --log_samples
             --output_path "${run_dir}" "${limit_args[@]}" "$@"
             --model_args "${model_args}")
  run_cmd "${run_dir}" "${cmd[@]}"
}

# base_args [gen_length] [block_length] -> common model_args prefix
base_args() {
  local gl="${1:-${GEN_LENGTH}}" bl="${2:-${BLOCK_LENGTH}}"
  echo "model_path=${MODEL_PATH},gen_length=${gl},steps=${gl},block_length=${bl}"
}

run_cmd() {
  local run_dir="$1"; shift
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "$@"; echo; return 0
  fi
  # lm-eval writes <output_path>/<model_name>/results_<timestamp>.json
  if compgen -G "${run_dir}/*/results_*.json" > /dev/null; then
    echo "[skip] ${run_dir} already has results (delete it to rerun)"; return 0
  fi
  mkdir -p "${run_dir}"
  echo "[run] ${run_dir}"
  # A failed run is reported and skipped so that a long batch keeps going.
  "$@" > "${run_dir}/run.log" 2>&1 || echo "[fail] see ${run_dir}/run.log" >&2
}

# ---------------------------------------------------------------------------
# Calibration helpers
#   collect_traces <minerva_math|gsm8k|acecode>  -> ${OUT_ROOT}/calibration/<source>/run.log
#   build_table <output.json> <trace.log>...      (CPU; pools several logs)
# ---------------------------------------------------------------------------
NUM_TRACES="${NUM_TRACES:-5000}"

trace_log() { echo "${OUT_ROOT}/calibration/$1/run.log"; }

collect_traces() {
  local source="$1" task
  case "${source}" in
    minerva_math) task=minerva_math_train ;;
    gsm8k)        task=gsm8k_cot_zeroshot_train ;;
    acecode)      task=acecode_generate ;;
    *) echo "Unknown calibration source '${source}'" >&2; return 1 ;;
  esac
  local run_dir="${OUT_ROOT}/calibration/${source}"
  # Standard decoding (256 steps, block 32) that logs every intermediate
  # top-1 prediction; the log of 5,000 problems is several GB.
  # shellcheck disable=SC2206
  local cmd=(${LAUNCHER} eval_llada.py --tasks "${task}" --include_path "${TCAPD_ROOT}/tasks"
             --num_fewshot 0 --limit "${NUM_TRACES}" --model llada_dist --batch_size 1
             --log_samples --output_path "${run_dir}"
             --model_args "$(base_args 256 32),decoder=standard,print_detail_log=true")
  run_cmd "${run_dir}" "${cmd[@]}"
}

build_table() {
  local output="$1"; shift
  if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "${PYTHON} tools/build_table.py $* --output ${output}"; return 0; fi
  # Paper setting: rho 0.995, N_min 200, A_min 100, grid 1.00 -> 0.01 step 0.005.
  "${PYTHON}" tools/build_table.py "$@" --output "${output}" \
    --rho 0.995 --min-token-observations 200 --min-accepted-observations 100 \
    --threshold-start 1.0 --threshold-end 0.01 --grid-step 0.005
}

# summarize <group dir>: print the Acc / NFE / SpeedUp table of a group.
summarize() {
  [[ "${DRY_RUN:-0}" == 1 ]] && return 0
  "${PYTHON}" tools/summarize.py "$1"
}
