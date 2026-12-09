#!/bin/bash -l
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
mkdir -p logs
export PROJ_DATA=/glade/u/apps/opt/conda/envs/npl/share/proj
export OPENBLAS_NUM_THREADS=1
py=/glade/u/apps/opt/conda/envs/npl/bin/python
read -r blocks batches < <("$py" -Bu S77_hadv_decomposition.py inventory)
log="logs/hadv_decomposition_jobs_$(date +%Y%m%dT%H%M%S).txt"
submit() {
    local stage="$1" job
    shift
    job=$(qsub -N "agua_hadv_$stage" -v "HADV_STAGE=$stage" "$@" S77_hadv_decomposition.pbs)
    printf '%s %s\n' "$stage" "$job" | tee -a "$log" >&2
    printf '%s\n' "$job"
}
pilot=$(submit pilot -l select=1:ncpus=1:mem=5GB -l walltime=00:20:00)
partial=$(submit partial -W "depend=afterok:$pilot" -J "0-$((blocks*batches-1))%42" \
    -l select=1:ncpus=1:mem=21GB -l walltime=04:00:00)
clim=$(submit climatology -W "depend=afterok:$partial" -J "0-$((blocks-1))" \
    -l select=1:ncpus=1:mem=25GB -l walltime=02:00:00)
events=$(submit evaluate -W "depend=afterok:$clim" -J "1980-2025%38" \
    -l select=1:ncpus=1:mem=10GB -l walltime=02:00:00)
submit figures -W "depend=afterok:$events" -l select=1:ncpus=2:mem=8GB -l walltime=00:20:00
