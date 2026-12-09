#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
config=$(realpath "${T2M_CONFIG:-../config/variations/Heatwave_t2m_preprocessing_global_daily_AS_1980_2025.yaml}")
s0=$(qsub -v "T2M_CONFIG=$config" S0_global_t2m_daily.pbs)
s1=$(qsub -W "depend=afterok:$s0" -v "T2M_CONFIG=$config" S1_global_t2m_anomaly.pbs)
printf 'S0 daily T2m: %s\nS1 climatology/anomaly: %s\n' "$s0" "$s1"
