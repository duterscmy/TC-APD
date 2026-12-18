#!/usr/bin/env bash
# =============================================================================
# 0 · Calibration: standard-decoding traces -> token-level threshold table
# =============================================================================
# Optional: the tables used in the paper are already in thresholds/.
# Run this to rebuild them or to calibrate on a new domain.
#
#   bash scripts/0_calibration.sh                  # Minerva-Math (the paper's default table)
#   bash scripts/0_calibration.sh gsm8k acecode    # other sources (Table A1)
#   bash scripts/0_calibration.sh mixed            # all three, pooled (Table A2, Figure 6)
#
# For every source:
#   1. GPU: standard decoding on NUM_TRACES (default 5000) training problems,
#      logging every intermediate top-1 prediction and its confidence;
#   2. CPU: for each token, the smallest threshold whose final-consistency rate
#      is >= rho = 0.995 with >= 100 accepted and >= 200 total observations.
#
# Output: ${OUT_ROOT}/calibration/<source>/table.json  (+ table.csv audit file)
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

SOURCES="${*:-minerva_math}"

for source in ${SOURCES}; do
  if [[ "${source}" == mixed ]]; then
    logs=()
    for part in gsm8k minerva_math acecode; do
      collect_traces "${part}"
      logs+=("$(trace_log "${part}")")
    done
    mkdir -p "${OUT_ROOT}/calibration/mixed"
    build_table "${OUT_ROOT}/calibration/mixed/table.json" "${logs[@]}"
  else
    collect_traces "${source}"
    build_table "${OUT_ROOT}/calibration/${source}/table.json" "$(trace_log "${source}")"
  fi
done
