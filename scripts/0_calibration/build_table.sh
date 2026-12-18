#!/usr/bin/env bash
# Step 0b - turn trace logs into a token-level threshold table (CPU only).
#
# Paper setting: rho = 0.995, N_min = 200, A_min = 100, grid 1.00 -> 0.01 in
# steps of 0.005. Passing several logs pools their observations before
# calibration (this is how the mixed-domain table of Appendix A.2 is built).
#
# Usage: bash scripts/0_calibration/build_table.sh <output.json> <trace.log> [more logs...]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

OUTPUT="${1:?usage: $0 <output.json> <trace.log> [more logs...]}"
shift
[[ $# -ge 1 ]] || { echo "Give at least one trace log" >&2; exit 1; }

"${PYTHON:-python}" tools/build_table.py "$@" \
  --output "${OUTPUT}" \
  --rho "${RHO:-0.995}" \
  --min-token-observations "${N_MIN:-200}" \
  --min-accepted-observations "${A_MIN:-100}" \
  --threshold-start 1.0 \
  --threshold-end 0.01 \
  --grid-step 0.005
