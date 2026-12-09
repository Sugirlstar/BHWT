#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
config=$(realpath "${CONFIG:-../config/variations/BlockingLWA_daily_AS_1980_2025.yaml}")
workers=$(awk '$1 == "s0_workers:" {print $2; exit}' "$config")
dependency=()
if [[ -n "${DEPENDENCY:-}" ]]; then
    dependency=(-W "depend=afterok:$DEPENDENCY")
fi
for hemisphere in NH SH; do
    qsub "${dependency[@]}" -N "z500_${hemisphere}" -l "select=1:ncpus=${workers}:mem=64GB" \
        -v "CONFIG=$config,HEMISPHERE=$hemisphere" S0_submit.pbs
done
