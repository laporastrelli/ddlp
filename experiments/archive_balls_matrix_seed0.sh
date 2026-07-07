#!/usr/bin/env bash
set -euo pipefail

REPOSITORY="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPOSITORY}"

STAMP="$(date +%Y%m%d_%H%M%S)"
ARCHIVE="outputs/matrix_a_g/aborted_${STAMP}/balls"

for CELL in A B C D E F G; do
  SOURCE="outputs/matrix_a_g/balls/${CELL}/seed_0"
  if [[ -d "${SOURCE}" ]]; then
    mkdir -p "${ARCHIVE}/${CELL}"
    mv "${SOURCE}" "${ARCHIVE}/${CELL}/"
    echo "Archived ${SOURCE} -> ${ARCHIVE}/${CELL}/"
  fi
done

echo "Archive complete: ${ARCHIVE}"
