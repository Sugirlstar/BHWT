#!/bin/bash -l
# Submit the production stages after the pilot's scientific validation.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
mkdir -p logs
log="logs/eulerian_temperature_jobs_$(date +%Y%m%dT%H%M%S).txt"
submit() {
    local stage="$1" job
    shift
    job=$(qsub -N "agua_temp_$stage" -v "BUDGET_STAGE=$stage" "$@" S57_eulerian_temperature.pbs)
    printf '%s %s\n' "$stage" "$job" | tee -a "$log" >&2
    printf '%s\n' "$job"
}
dependencies=()
if [[ "${1:-}" != "--postprocess-only" ]]; then
    annual=$(submit annual -J '1980-2025%16' -l select=1:ncpus=1:mem=10GB -l walltime=05:00:00)
    dependencies=(-W "depend=afterok:$annual")
fi
clim=$(submit climatology "${dependencies[@]}" -l select=1:ncpus=1:mem=20GB -l walltime=06:00:00)
anom=$(submit anomaly -J '1980-2025%16' -W "depend=afterok:$clim" -l select=1:ncpus=1:mem=16GB -l walltime=01:00:00)
submit events -W "depend=afterok:$anom" -l select=1:ncpus=1:mem=8GB -l walltime=04:00:00
