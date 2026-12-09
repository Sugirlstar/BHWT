"""Annual NH land/ocean lifetime PDFs and peak-relative evolution."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S1_peak_t2m_distribution import CONFIG, ROOT, STEM as SEASONAL_STEM
from S2_ridge_frequency import FREQUENCY_STEM, classify
from S4_lifecycle_t2m_pdfs import extract as extract_lifetime, plot
from S5_peak_ridge_evolution import extract as extract_peak, extract_column_lwa, summarize

STEM = 'NH_ridge_lifecycle_T2m_anomaly_land_ocean_annual_pdf'
SERIES_STEM = 'NH_ridge_peakm5p7_Z500_LWA_ridge_T2m_annual_timeseries'
QGPV_SERIES_STEM = 'NH_ridge_peakm5p7_QGPV_column_LWA_ridge_T2m_annual_timeseries'
SEASONS = {'Annual': ''}


def draw_qgpv(out, ridge, scope, cfg, dest):
    lifetimes = pd.read_csv(out/f'{STEM}_events.csv', parse_dates=['peak_date'])
    assert lifetimes.event_id.is_unique and lifetimes.hemisphere.eq('NH').all()
    daily = pd.read_csv(ridge/f'event_days_{scope}.csv', parse_dates=['date'],
                        usecols=['event_id', 'date', 'mask_observation'])
    daily = daily.merge(lifetimes[['event_id', 'peak_date', 'season', 'surface']],
                        on='event_id', validate='many_to_one')
    daily['lag'] = (daily.date-daily.peak_date).dt.days
    daily = daily.loc[daily.lag.between(*cfg['peak_evolution']['lags_days'])].reset_index(drop=True)
    assert not daily.duplicated(['event_id', 'lag']).any()
    assert daily.lag.eq(0).sum() == len(lifetimes)
    budget = yaml.safe_load((CONFIG/'hotcoldRidge.yaml').read_text())['input']
    source = Path(budget['budget_root'])/f"LWA_column_{budget['budget_period']}.nc"
    daily = extract_column_lwa(daily, ridge, scope, source)
    groups = ['season', 'surface', 'lag']
    qgpv = daily.groupby(groups).qgpv_lwa_sum_m_s.agg(['mean', 'count']).sort_index()
    previous = pd.read_csv(out/f'{SERIES_STEM}.csv').set_index(groups).sort_index()
    np.testing.assert_array_equal(qgpv.index, previous.index)
    np.testing.assert_array_equal(qgpv['count'], previous.lwa_n)
    np.testing.assert_array_equal(qgpv['count'], previous.ridge_t2m_n)
    result = previous[['ridge_t2m_anomaly_K']].assign(
        qgpv_lwa_sum_m_s=qgpv['mean'], event_count=qgpv['count']).reset_index()
    plot(lifetimes, dest, series=result, seasons=SEASONS)
    result.to_csv(out/f'{QGPV_SERIES_STEM}.csv', index=False)
    print(result.loc[result.lag.eq(0)].to_string(index=False))
    print(dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ridge-config', required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--cohort-only', action='store_true')
    mode.add_argument('--qgpv-lwa', action='store_true')
    args = parser.parse_args()
    cfg = yaml.safe_load((CONFIG/'AGUA_analysis_NH_peak_t2m.yaml').read_text())
    rc = yaml.safe_load(args.ridge_config.read_text())
    scope = rc['output']['directory']
    nh_scope = scope.replace('JRA3Q_', 'JRA3Q_NH_', 1)
    ridge = Path(rc['output']['root'])/scope
    out = Path(cfg['input']['scratch_root'])/'AGUA_analysis'/nh_scope
    dest = ROOT/'figs/AGUA_analysis'/nh_scope/f'{STEM}.png'
    if args.qgpv_lwa:
        draw_qgpv(out, ridge, scope, cfg, dest)
        return
    catalogue = pd.read_csv(ridge/f'events_{scope}.csv', parse_dates=['peak_date', 'start', 'end'])
    cohort = catalogue.loc[catalogue.hemisphere.eq('NH'),
                           ['event_id', 'hemisphere', 'peak_date', 'start', 'end', 'duration_days']].copy()
    assert cohort.event_id.is_unique
    days = pd.read_csv(ridge/f'event_days_{scope}.csv', parse_dates=['date'],
                       usecols=['event_id', 'date', 'mask_observation'])
    with xr.open_dataset(ridge/f'event_masks_{scope}.nc') as mask:
        starts = mask.area_start.values
        samples = classify(cohort, days, mask.lat.values, mask.lon.values, starts,
                           starts + mask.area_count.values, mask.area_grid_index.values,
                           cfg['selection']['land_fraction_minimum'])
    samples['season'] = 'Annual'
    seasonal_path = out/f'{FREQUENCY_STEM}_events.csv'
    if not seasonal_path.exists():
        seasonal_path = out/f'{SEASONAL_STEM}_events.csv'
    seasonal = pd.read_csv(seasonal_path).set_index('event_id')
    comparison = samples.set_index('event_id').loc[seasonal.index]
    np.testing.assert_array_equal(comparison.surface, seasonal.surface)
    np.testing.assert_allclose(comparison.peak_land_area_fraction, seasonal.peak_land_area_fraction)
    samples.to_csv(out/f'{STEM}_cohort.csv', index=False)
    print('Annual events:', samples.surface.value_counts().to_dict(), flush=True)
    if args.cohort_only:
        return
    t2m = yaml.safe_load((CONFIG/cfg['input']['t2m_source_config']).read_text())['input']['t2m_anomaly']
    radius = rc['identification']['earth_radius_km']
    lifetimes = extract_lifetime(samples, ridge, scope, t2m, cfg['lifecycle_t2m']['variable'], radius)
    daily = extract_peak(samples, ridge, scope, cfg, t2m, radius)
    lo, hi = cfg['peak_evolution']['lags_days']
    summary = summarize(daily, SEASONS, lo, hi)
    np.testing.assert_array_equal(summary.xs(0, level='lag').lwa_n,
                                  samples.groupby(['season', 'surface']).size())
    lifetimes.to_csv(out/f'{STEM}_events.csv', index=False)
    summary.to_csv(out/f'{SERIES_STEM}.csv')
    if (out/f'{QGPV_SERIES_STEM}.csv').exists():
        draw_qgpv(out, ridge, scope, cfg, dest)
    else:
        plot(lifetimes, dest, series=summary.reset_index(), seasons=SEASONS)
    print(lifetimes.groupby('surface').lifecycle_t2m_anomaly_K.agg(['size', 'mean']))
    print(dest)


if __name__ == '__main__':
    main()
