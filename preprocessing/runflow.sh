#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
compute=$(qsub S1_submit.pbs)
printf 'Compute: %s\n' "$compute"
printf 'Compute: %s\n' "$compute" >> logs/submissions.log
merge=$(qsub -W "depend=afterok:$compute" S2_merge.pbs)
printf 'Merge after success: %s\n' "$merge"
printf 'Merge after success: %s\n' "$merge" >> logs/submissions.log
