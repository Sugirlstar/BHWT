#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
config=$(realpath "${RIDGE_CONFIG:-../config/variations/Ridgecentered_global_1980_2025_z100_area500000_watershed.yaml}")
objects=$(qsub -J 0-45%16 -v "RIDGE_CONFIG=$config" S1_identify_year.pbs)
tracks=$(qsub -W "depend=afterok:$objects" -v "RIDGE_CONFIG=$config" S2_track_events.pbs)
printf 'Objects: %s\nTracks: %s\n' "$objects" "$tracks"
