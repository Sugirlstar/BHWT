"""Split lower-boundary Fh in the summer extreme-cohort peak maps and lifecycles."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from netCDF4 import Dataset

from S8_ridge_budget import CONFIG, settings, sample_geometry, sample_patch
from S10_plot_ridge_budget import EXTREME_COUNT, EXTREME_GROUPS, draw, temperature_extreme_fields
from S17_peak_lwa_budget import (
    CLOSURE_STEM, GROUPS, HEATING_TERMS, STEM, TERMS, draw_heating_comparison, rank_summer_peak_temperature)

F1, F2 = 'Fh1_div_column', 'Fh2_div_column'
F0 = 'Fh_div_column'
FH = {
    F1: r'$F_{h1}$ · $\theta-\overline{\theta}_{\rm clim}$',
    F2: r'$F_{h2}$ · $\overline{\theta}_{\rm clim}-\theta_{\rm ref}$',
}
LABELS = dict(zip(EXTREME_GROUPS, ('Coldest', 'Hottest')))
TAG = 'summer_coldest100_hottest100_peak_Fh_decomposition'
FIG4 = 'a_Fig4_NH_ridge_peakm5p7_QGPV_column_LWA_budget_coldest100_hottest100_summer_Fh_decomposition.png'
LAT = np.arange(-90., 90.01, 1.25)
LON = np.arange(0., 360., 1.25)


def load_fh_parts(state, day):
    path = state/str(day.year)/f'theta_Fh_decomposition_JRA3Q_{day:%Y%m%d}_6hourly_1p25deg_AS.nc'
    with Dataset(path) as source:
        assert source.complete == 1 and source.daily_date == day.strftime('%Y-%m-%d')
        np.testing.assert_array_equal(source['lat'][:], LAT)
        np.testing.assert_array_equal(source['lon'][:], LON)
        values = np.stack([np.ma.asarray(source[k][:], dtype='float64').filled(np.nan) for k in FH])*86400
        assert all(source[k].units == 'm s-2' for k in FH)
    return values


def read_day(state, day, point_maps, daily_masks):
    values = load_fh_parts(state, day)
    maps = [(group, sample_patch(values, indices)) for group, indices in point_maps]
    rows = [(row, values.reshape(2, -1)[:, cells].sum(axis=1)) for row, cells in daily_masks]
    assert all(np.isfinite(array).all() for _, array in maps + rows), day
    return maps, rows


def extract(selected, daily, cfg, ridge, scope, state):
    day_maps = {day: [(row.surface, sample_geometry(row.peak_core_centroid_lat,
                                                  row.peak_core_centroid_lon, cfg)[0])
                     for row in events.itertuples()]
                for day, events in selected.groupby('peak_date')}
    with xr.open_dataset(ridge/f'event_masks_{scope}.nc') as source:
        obs = daily.mask_observation.to_numpy()
        np.testing.assert_array_equal(source.event_id.values[obs], daily.event_id)
        np.testing.assert_array_equal(source.time.values[obs], daily.date)
        np.testing.assert_array_equal(source.lat, LAT)
        np.testing.assert_array_equal(source.lon, LON)
        starts = source.area_start.values[obs]
        counts = source.area_count.values[obs]
        pixels = source.area_grid_index.values
    day_masks = {day: [(i, pixels[starts[i]:starts[i]+counts[i]]) for i in rows]
                 for day, rows in daily.groupby('date').indices.items()}
    n = selected.surface.value_counts().reindex(EXTREME_GROUPS).to_numpy()
    sums = np.full((len(daily), 2), np.nan)
    maps = {g: [] for g in EXTREME_GROUPS}
    days = sorted(day_maps.keys() | day_masks.keys())
    assert (counts > 0).all()
    print(f'{len(days)} unique daily Fh files for {len(daily)} event-days and {len(selected)} maps', flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(read_day, state, day, day_maps.get(day, []), day_masks.get(day, []))
                for day in days]
        for job in jobs:
            field, rows = job.result()
            for group, patch in field:
                maps[group].append(patch)
            for row, vals in rows:
                sums[row] = vals
    assert np.isfinite(sums).all()
    np.testing.assert_array_equal([len(maps[g]) for g in EXTREME_GROUPS], n)
    return np.stack([np.mean(maps[g], axis=0) for g in EXTREME_GROUPS], axis=1), sums, counts


def main():
    cfg, source, out, dest, _ = settings()
    ref_cfg = yaml.safe_load((CONFIG/'AGUA_analysis_NH_peak_t2m.yaml').read_text())
    ridge_cfg = yaml.safe_load((CONFIG/cfg['ridge_config']).read_text())['output']
    theta_cfg = yaml.safe_load((CONFIG/'QGPVLWA_theta_Fh_decomposition.yaml').read_text())['output']
    state = Path(theta_cfg['root'])/theta_cfg['state_scope']
    scope = ridge_cfg['directory']
    ridge = Path(ridge_cfg['root'])/scope
    ranked = rank_summer_peak_temperature(ref_cfg, out)
    selected = pd.concat([ranked.head(EXTREME_COUNT).assign(surface=EXTREME_GROUPS[0]),
                          ranked.tail(EXTREME_COUNT).assign(surface=EXTREME_GROUPS[1])], ignore_index=True)
    assert len(selected) == 200 and selected.event_id.is_unique
    source_cols = [*GROUPS, 'event_id', 'date', 'mask_observation', *HEATING_TERMS]
    daily = pd.read_csv(out/f'{CLOSURE_STEM}_event_days.csv', usecols=source_cols, parse_dates=['date'])
    daily = daily.loc[daily.season.eq('Summer')].copy()
    summary = pd.read_csv(out/f'{STEM}.csv').set_index(GROUPS).xs('Summer')
    original = daily.groupby(['surface', 'lag'])
    np.testing.assert_array_equal(original.size(), summary.event_count)
    np.testing.assert_allclose(original[list(HEATING_TERMS)].mean(), summary[list(HEATING_TERMS)],
                               rtol=1e-12, atol=1e-9)
    daily = daily.loc[daily.event_id.isin(selected.event_id)].reset_index(drop=True)
    assert not daily.duplicated(['event_id', 'lag']).any() and daily.lag.eq(0).sum() == 200
    expected_lags = (daily.date-daily.event_id.map(selected.set_index('event_id').peak_date)).dt.days
    np.testing.assert_array_equal(daily.lag, expected_lags)
    maps, sums, counts = extract(selected, daily, cfg, ridge, scope, state)
    time_err = abs(sums.sum(axis=1)-daily[F0].to_numpy())
    assert np.all(time_err <= 3e-5*abs(daily[F0].to_numpy()) + counts*86400*1e-9)
    maps_original = temperature_extreme_fields(selected, cfg, source)
    np.testing.assert_allclose(maps.sum(axis=0), maps_original[F0], rtol=3e-5, atol=1e-4)
    print('Maximum map and event-day reconstruction differences (m s-1 day-1)',
          float(abs(maps.sum(axis=0)-maps_original[F0]).max()), float(time_err.max()), flush=True)
    for key, field in zip(FH, maps):
        maps_original[key] = (maps_original[F0].dims, field, {'units': 'm s-1 day-1'})
    daily[[F1, F2]] = sums
    daily['temperature_group'] = daily.event_id.map(selected.set_index('event_id').surface)
    assert daily.temperature_group.notna().all()
    maps_original.to_netcdf(out/f'{TAG}_latlon.nc')
    daily.to_csv(out/f'{TAG}_event_days.csv', index=False)
    draw(maps_original, cfg, dest, tendency_latlon_only=True, season='summer', group_labels=LABELS,
         fh_columns=FH, stem_suffix='_Fh_decomposition')
    styles = {term: (label, *TERMS[term][1:]) for term, label in HEATING_TERMS.items() if term != F0}
    styles.update({F1: (FH[F1], '#7644a3', '-'), F2: (FH[F2], '#168a8a', '--')})
    groups = [(LABELS[g], daily.loc[daily.temperature_group.eq(g)]) for g in EXTREME_GROUPS]
    draw_heating_comparison(groups, dest/FIG4, 'peak', 'Ridge-area tendency sums (10³ m s⁻¹ day⁻¹)',
                            'Daily tracked ridge area · Ranked by peak-day T2m anomaly', scale=1e3, styles=styles)
    print(daily.loc[daily.lag.eq(0)].groupby('temperature_group')[[F0,F1,F2]].mean()/1e3, flush=True)


if __name__ == '__main__':
    main()
