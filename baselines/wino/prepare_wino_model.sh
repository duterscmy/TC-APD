#!/usr/bin/env bash
# Build a LLaDA-8B-Instruct directory that uses WINO's modeling code.
#
# The weights are symlinked (no copy); only modeling_llada.py and
# configuration_llada.py are replaced by the versions in this folder, which add
# the explicit position_ids input required by WINO's draft-and-verify decoding.
#
# Usage: bash baselines/wino/prepare_wino_model.sh <LLaDA-8B-Instruct dir> <output dir>
set -euo pipefail

SRC="${1:?usage: $0 <LLaDA-8B-Instruct dir> <output dir>}"
DST="${2:?usage: $0 <LLaDA-8B-Instruct dir> <output dir>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$(cd "${SRC}" && pwd)"

mkdir -p "${DST}"
for f in "${SRC}"/*; do
  name="$(basename "${f}")"
  case "${name}" in
    modeling_llada.py|configuration_llada.py) ;;
    *) ln -sfn "${f}" "${DST}/${name}" ;;
  esac
done
cp "${HERE}/modeling_llada.py" "${HERE}/configuration_llada.py" "${DST}/"
echo "WINO model directory ready: ${DST}"
