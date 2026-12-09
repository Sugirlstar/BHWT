#!/bin/bash
# Submit eight independent jobs; optional arguments select parts to resume.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
while read -r part start end; do
    if (( $# )) && [[ " $* " != *" $part "* ]]; then
        continue
    fi
    job=$(qsub -N "qgpvlwa_${part}" -v "PART=${part},START=${start},END=${end}" S1_submit.pbs)
    printf '%s %s %s %s
' "$part" "$start" "$end" "$job" | tee -a logs/submitted_parts.txt
done < S1_parts.tsv
