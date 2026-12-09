#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
config=$(realpath "${CONFIG:-../config/variations/BlockingLWA_daily_AS_1980_2025.yaml}")
dependency=()
if [[ -n "${DEPENDENCY:-}" ]]; then
    dependency=(-W "depend=afterok:$DEPENDENCY")
fi
for hemisphere in NH SH; do
    qsub "${dependency[@]}" -v "CONFIG=$config" "S1_submit_${hemisphere}.pbs"
done
