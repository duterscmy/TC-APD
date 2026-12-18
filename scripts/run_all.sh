#!/usr/bin/env bash
# Run every experiment of the paper, one after another.
#   MODEL_PATH=GSAI-ML/LLaDA-8B-Instruct bash scripts/run_all.sh
# Finished runs are skipped, so the script can simply be restarted.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

bash 1_main.sh
bash 2_calibration_size.sh
bash 3_generalization.sh
bash 4_plug_and_play.sh
