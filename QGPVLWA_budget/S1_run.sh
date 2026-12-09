#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export MPI4PY_RC_INITIALIZE=0
export PROJ_DATA=/glade/u/apps/opt/conda/envs/npl/share/proj
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
exec /glade/u/apps/opt/conda/envs/npl/bin/python -u S1_calculate.py "$@"
