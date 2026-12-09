#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python=${BHWT_PYTHON:-python}
export MPLBACKEND=${MPLBACKEND:-Agg}

# First generate the JRA-3Q preprocessing and diagnostic products in the
# corresponding modules. These commands use the products named in config/.
case "${1:-help}" in
    ridge-frequency)
        "$python" AGUA_analysis/S2_ridge_frequency.py \
            --ridge-config config/variations/Ridgecentered_global_1980_2025_z100_area500000_watershed.yaml
        ;;
    pairs)
        "$python" AGUA_analysis/S50_ridge_heatwave_frequency.py \
            --ridge-config config/variations/Ridgecentered_global_1980_2025_z100_area500000_watershed.yaml \
            --export-summer-pairs "$("$python" -c 'import sys; sys.path.insert(0, "AGUA_analysis"); from S96_plot_fig2_peak_grid_case_and_timing import PAIR_PATH; print(PAIR_PATH)')"
        ;;
    granger-catalog)
        "$python" AGUA_analysis/S102_prepare_granger_cohort.py "${@:2}"
        ;;
    1) "$python" AGUA_analysis/S93_plot_ridge_heatwave_frequency.py ;;
    2) "$python" AGUA_analysis/S96_plot_fig2_peak_grid_case_and_timing.py --active-heatwave-temperature --grid-cell-weighted ;;
    3) "$python" AGUA_analysis/S102_lifecycle_varying_granger.py ;;
    4) "$python" AGUA_analysis/S98_plot_fig4_ridge_temperature_and_advection_budgets.py --cooccurring-only --raw-temperature-tendency ;;
    5) "$python" AGUA_analysis/S89_plot_ridge_Fh_evolution.py --ridge-end ;;
    6) "$python" AGUA_analysis/S92_plot_ridge_end_lwa_evolution_budget.py ;;
    *) printf '%s\n' 'Usage: bash AGUA_analysis/runflow_paper_figures.sh {ridge-frequency|pairs|granger-catalog|1|2|3|4|5|6}' ;;
esac
