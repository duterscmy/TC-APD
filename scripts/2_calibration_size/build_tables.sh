#!/usr/bin/env bash
# Calibration-size ablation, step 1 (CPU only): build threshold tables from
# random subsets of the 5,000 Minerva-Math traces.
#
# Sizes 100/200/500/1000/2000 use three independently sampled subsets
# (seeds 2027/2028/2029); 5,000 uses the full pool, which is exactly the
# shipped table thresholds/llada-8b-instruct/minerva_math_5k.json.
#
# Usage: bash scripts/2_calibration_size/build_tables.sh <minerva_math trace log>
#        (the log comes from: bash scripts/0_calibration/collect_traces.sh minerva_math)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

LOG="${1:?usage: $0 <minerva_math trace log>}"
OUT_DIR="${OUT_DIR:-thresholds/llada-8b-instruct/calibration_size}"
SEEDS="${SEEDS:-2027 2028 2029}"

for seed in ${SEEDS}; do
  "${PYTHON:-python}" tools/calibrate_subsets.py "${LOG}" \
    --output-dir "${OUT_DIR}/seed${seed}" \
    --sizes 100,200,500,1000,2000 \
    --pool-size 5000 \
    --seed "${seed}" \
    --rho 0.995 --min-count 200 --min-accepted 100 \
    --threshold-start 1.0 --threshold-end 0.01 --grid-step 0.005
done
echo "Tables written to ${OUT_DIR}/seed*/"
