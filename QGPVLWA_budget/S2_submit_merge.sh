#!/bin/bash
# Submit one CDO merge job per variable.
set -e
cd "$(dirname "$0")"
mkdir -p logs
root=/glade/derecho/scratch/yanjunhu/BHWT/data
variables=(QGPV LWA F_div Fm_div Fh_div dAdt_LRGHR dAdt_CNVHR dAdt_TTSWR dAdt_TTLWR dAdt_VDFHR Fh_div_column)
if (( $# > 0 )); then variables=("$@"); fi

for variable in "${variables[@]}"; do
    qsub -N "merge_${variable}" -v "VARIABLE=$variable,ROOT=$root" <<'PBS'
#!/bin/bash -l
#PBS -A UPUR0028
#PBS -q casper@casper-pbs
#PBS -l select=1:ncpus=1:mem=128GB
#PBS -l walltime=12:00:00
set -e
module reset
module load cdo
export OMP_NUM_THREADS=1
cd "$ROOT"
# Merge eight parts and update the inherited global date attributes.
/usr/bin/time -p cdo -O -f nc4 -z zip_4 \
    setattribute,start_date=1980-01-01,end_date=2025-12-31 \
    -mergetime parts/part_*/"${VARIABLE}"_[0-9]*.nc \
    "${VARIABLE}_19800101_20251231.nc"
PBS
done
