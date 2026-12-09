#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export MPI4PY_RC_INITIALIZE=0
export PROJ_DATA=/glade/u/apps/opt/conda/envs/npl/share/proj
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
step=${1:?Usage: bash runflow.sh all, S1, S2 or S3 [--start DATE --end DATE --workers N --output PATH]}
shift
case "$step" in
    all)
        if [[ $# -gt 0 ]]; then
            if [[ $# != 2 || "$1" != --config ]]; then
                echo 'Usage: bash runflow.sh all [--config PATH]' >&2
                exit 2
            fi
            CONFIG=$(realpath "$2")
        fi
        CONFIG=$(realpath "${CONFIG:-../config/variations/BlockingLWA_daily_AS_1980_2025.yaml}")
        export CONFIG
        mkdir -p logs
        dependency=""
        for stage in S0 S1 S2; do
            # Capture qsub IDs only after the submission script succeeds.
            jobs=$(DEPENDENCY="$dependency" bash "${stage}_submit_all.sh")
            printf '%s jobs:\n%s\n' "$stage" "$jobs"
            dependency=$(printf '%s' "$jobs" | paste -sd : -)
        done
        job=$(qsub -W "depend=afterok:$dependency" -v "CONFIG=$CONFIG" S3_submit.pbs)
        printf 'S3 job:\n%s\n' "$job"
        exit 0
        ;;
    S1) script=S1_LWA_daily.py ;;
    S2) script=S2_identify_blocking.py ;;
    S3) script=S3_plot_climatology.py ;;
    *) echo 'Use all, S1, S2 or S3'; exit 2 ;;
esac
exec /glade/u/apps/opt/conda/envs/npl/bin/python -u "$script" "$@"
