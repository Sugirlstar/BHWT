#!/bin/bash
# One column calculation job per variable; Fh_div_column already exists.
set -e
cd "$(dirname "$0")"
mkdir -p logs
variables=(QGPV LWA F_div Fm_div dAdt_LRGHR dAdt_CNVHR dAdt_TTSWR dAdt_TTLWR dAdt_VDFHR)
if (( $# > 0 )); then variables=("$@"); fi
for variable in "${variables[@]}"; do
    qsub -N "column_${variable}" -v "VARIABLE=$variable" <<'PBS'
#!/bin/bash -l
#PBS -A UPUR0028
#PBS -q casper@casper-pbs
#PBS -l select=1:ncpus=1:mem=16GB
#PBS -l walltime=12:00:00
set -e
module reset
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
code_root="$(realpath "${BHWT_CODE_ROOT:-${PBS_O_WORKDIR:-$PWD}}")"
while [[ ! -d "$code_root/config/variations" ]]; do
    if [[ "$code_root" == / ]]; then
        printf '%s\n' 'Set BHWT_CODE_ROOT to the public code repository or submit from within it.' >&2
        exit 1
    fi
    code_root="$(dirname "$code_root")"
done
cd "$code_root/QGPVLWA_budget"
/usr/bin/time -p /glade/u/apps/opt/conda/envs/npl/bin/python -u S3_column.py "$VARIABLE"
PBS
done
