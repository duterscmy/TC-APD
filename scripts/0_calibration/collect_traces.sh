#!/usr/bin/env bash
# Step 0a - collect full-confidence standard-decoding traces for calibration.
#
# Standard block-wise decoding (256 steps, block 32) is run on the calibration
# set with print_detail_log=true, which logs the top-1 token and confidence of
# every still-masked position at every step. The paper uses 5,000 Minerva-Math
# training problems (~3.5 h on 4x A100 when sharded; the log is several GB).
#
# Usage: bash scripts/0_calibration/collect_traces.sh [minerva_math|gsm8k|acecode]
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

SOURCE="${1:-minerva_math}"
NUM_TRACES="${NUM_TRACES:-5000}"

case "${SOURCE}" in
  minerva_math) TASK_ARGS=(--tasks minerva_math_train --include_path tasks) ;;
  gsm8k)        TASK_ARGS=(--tasks gsm8k_cot_zeroshot_train --include_path tasks) ;;
  acecode)      TASK_ARGS=(--tasks acecode_generate --include_path tasks) ;;
  *) echo "Unknown calibration source '${SOURCE}'" >&2; exit 1 ;;
esac

RUN_DIR="${OUT_ROOT}/calibration/${SOURCE}"
# shellcheck disable=SC2206
CMD=(${LAUNCHER} eval_llada.py "${TASK_ARGS[@]}" --num_fewshot 0 --limit "${NUM_TRACES}"
     --model llada_dist --batch_size 1 --log_samples --output_path "${RUN_DIR}"
     --model_args "$(base_args 256 32),decoder=standard,print_detail_log=true")
run_cmd "${RUN_DIR}" "${CMD[@]}"
echo "Trace log: ${RUN_DIR}/run.log"
