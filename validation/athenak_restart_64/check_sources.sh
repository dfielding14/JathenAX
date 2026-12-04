#!/usr/bin/env bash
set -euo pipefail
cd "${SGS_ROOT:-/scratch/dbf233/SGS_SHARE/SGS_share_v1}"
awk '$2 ~ /seed1618/ || $2 == "native_index.csv" || $2 ~ /history-85abcbbef.provenance.json$/ || $2 == "analysis/training100_launch.json"' SHA256SUMS |
    sha256sum --check -
