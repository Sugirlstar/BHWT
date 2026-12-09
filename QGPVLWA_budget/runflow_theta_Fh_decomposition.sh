#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
climate_jobs=()
for month in {1..12}; do
 if [[ "$month" == 6 && -n "${JUNE_JOB:-}" ]]; then job=$JUNE_JOB; else job=$(qsub -v "MONTH=$month" S4_theta_climatology.pbs); fi
 climate_jobs+=("$job");echo "climatology $month $job"
done
climate_ids=$(IFS=:; echo "${climate_jobs[*]}")
merge=$(qsub -W "depend=afterok:$climate_ids" -v MERGE=1 S4_theta_climatology.pbs)
echo "climatology_merge $merge"
if [[ -n "${PILOT_JOB:-}" ]]; then pilot=$PILOT_JOB; else
 pilot=$(qsub -W "depend=afterok:${climate_jobs[5]}" -l select=1:ncpus=1:mem=8GB -v PILOT_DATE=1992-06-10 S5_theta_Fh.pbs)
fi
echo "pilot $pilot"
year_jobs=()
for year in {1980..2025}; do
 job=$(qsub -W "depend=afterok:$merge:$pilot" -v "YEAR=$year" S5_theta_Fh.pbs)
 year_jobs+=("$job");echo "reference_and_Fh $year $job"
done
