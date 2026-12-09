"""Peak-relative evolution of ridge-area Z500-LWA and whole-ridge T2m anomaly."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S1_peak_t2m_distribution import CONFIG, ROOT, SURFACES
from S4_lifecycle_t2m_pdfs import MONTHS, QGPV_SERIES_STEM, SERIES_STEM, STEM, plot



def grid_cell_areas(lat, lon, radius):
    dy, dx = abs(lat[1]-lat[0]), abs(lon[1]-lon[0])
    edges = np.clip(lat[:, None] + [-dy/2, dy/2], -90, 90)
    bands = radius**2*np.deg2rad(dx)*np.diff(np.sin(np.deg2rad(edges)), axis=1).ravel()
    return np.repeat(bands, len(lon))


def extract(samples, ridge, scope, config, t2m_path, radius):
    spec = config['peak_evolution']
    daily = pd.read_csv(ridge/f'event_days_{scope}.csv', parse_dates=['date'],
                        usecols=['event_id', 'date', 'mask_observation', 'area_km2'])
    groups = samples[['event_id', 'peak_date', 'season', 'surface', 'start', 'end']]
    daily = daily.merge(groups, on='event_id', validate='many_to_one')
    daily['lag'] = (daily.date-daily.peak_date).dt.days
    daily = daily.loc[daily.lag.between(*spec['lags_days'])].reset_index(drop=True)
    assert daily.date.ge(daily.start).all() and daily.date.le(daily.end).all()
    assert not daily.duplicated(['event_id', 'lag']).any()
    assert daily.loc[daily.lag.eq(0), 'event_id'].nunique() == len(samples)
    with xr.open_dataset(ridge/f'event_masks_{scope}.nc') as mask:
        lat, lon = mask.lat.values, mask.lon.values
        starts = mask.area_start.values
        ends = starts + mask.area_count.values
        pixels = mask.area_grid_index.values
        obs = daily.mask_observation.to_numpy()
        np.testing.assert_array_equal(mask.event_id.values[obs], daily.event_id)
        np.testing.assert_array_equal(mask.time.values[obs], daily.date.to_numpy())

    areas = grid_cell_areas(lat, lon, radius)

    date_rows = daily.groupby('date', sort=True).indices
    dates = pd.DatetimeIndex(date_rows)
    lwa = np.full(len(daily), np.nan)
    lwa_sum = np.full(len(daily), np.nan)
    temp = np.full(len(daily), np.nan)
    events = daily.event_id.to_numpy()
    reg_area = daily.area_km2.to_numpy()
    date_scope = config['input']['scope']
    paths = {}
    for hemi in ('NH', 'SH'):
        folder = f'JRA3Q_{hemi}_{date_scope.removeprefix("JRA3Q_")}'
        paths[hemi] = Path(spec['z500_lwa_root'])/folder/f'LWA_{folder}.nc'
    with (xr.open_dataset(t2m_path) as ts,
          xr.open_dataset(paths['NH']) as ns,
          xr.open_dataset(paths['SH']) as ss):
        temperature = ts.t2m_anomaly
        north, south = ns[spec['z500_lwa_variable']], ss[spec['z500_lwa_variable']]
        assert temperature.units == 'K' and north.units == south.units == 'm2'
        for field in (temperature, north, south):
            np.testing.assert_array_equal(field.lon, lon)
        np.testing.assert_array_equal(temperature.lat, lat)
        north = north.sortby('lat')
        south = south.sortby('lat').isel(lat=slice(None, -1))
        np.testing.assert_array_equal(np.r_[south.lat, north.lat], lat)
        np.testing.assert_array_equal(north.time, south.time)
        ti = pd.DatetimeIndex(temperature.time.values).get_indexer(dates)
        li = pd.DatetimeIndex(north.time.values).get_indexer(dates)
        assert (ti >= 0).all() and (li >= 0).all()
        chunk = temperature.encoding['chunksizes'][temperature.get_axis_num('time')]
        for block in np.unique(ti//chunk):
            start = block*chunk
            selected = np.flatnonzero(ti//chunk == block)
            t = temperature.isel(time=slice(start, start+chunk)).transpose('time', 'lat', 'lon').values
            l = np.concatenate([south.isel(time=li[selected]).values,
                                north.isel(time=li[selected]).values], axis=1)
            missing = []
            for k, i in enumerate(selected):
                tf, lf = t[ti[i]-start].ravel(), l[k].ravel()
                for j in date_rows[dates[i]]:
                    observation = obs[j]
                    cells = pixels[starts[observation]:ends[observation]]
                    area = areas[cells]
                    bad_lwa = np.count_nonzero(~np.isfinite(lf[cells]))
                    bad_temp = np.count_nonzero(~np.isfinite(tf[cells]))
                    if bad_lwa or bad_temp:
                        missing.append((events[j], str(dates[i].date()), bad_lwa, bad_temp))
                        continue
                    np.testing.assert_allclose(area.sum(), reg_area[j], rtol=1e-10)
                    lwa[j] = np.average(lf[cells], weights=area)
                    lwa_sum[j] = np.sum(lf[cells], dtype=np.float64)
                    temp[j] = np.average(tf[cells], weights=area)
            if missing:
                raise ValueError(f'Missing values (event, date, LWA cells, T2m cells): {missing}')
            print(f'Extracted peak-relative fields for {len(selected)} dates in block {block}', flush=True)
            del t, l
    assert np.isfinite(lwa).all() and np.isfinite(lwa_sum).all()
    assert np.isfinite(temp).all()
    return daily.assign(z500_lwa_m2=lwa, z500_lwa_sum_m2=lwa_sum, ridge_t2m_anomaly_K=temp)


def extract_column_lwa(daily, ridge, scope, source, radius=None):
    """Revisit the existing event days using the global daily QGPV diagnostic."""
    with xr.open_dataset(ridge/f'event_masks_{scope}.nc') as masks:
        obs = daily.mask_observation.to_numpy()
        starts = masks.area_start.values[obs]
        ends = starts + masks.area_count.values[obs]
        pixels = masks.area_grid_index.values
        lat, lon = masks.lat.values, masks.lon.values
        np.testing.assert_array_equal(masks.event_id.values[obs], daily.event_id)
        np.testing.assert_array_equal(masks.time.values[obs], daily.date.to_numpy())
    date_rows = daily.groupby('date', sort=True).indices
    dates = pd.DatetimeIndex(date_rows)
    months = dates.to_period('M')
    sums = np.full(len(daily), np.nan)
    if radius is not None:
        areas = grid_cell_areas(lat, lon, radius)
        means = np.full(len(daily), np.nan)
        mask_areas = np.full(len(daily), np.nan)
    issues = []
    with xr.open_dataset(source) as dataset:
        field = dataset.LWA_column.transpose('time', 'lat', 'lon')
        assert field.units == 'm s-1'
        np.testing.assert_array_equal(field.lat, lat)
        np.testing.assert_array_equal(field.lon, lon)
        assert dates.isin(field.time.values).all()
        for month in months.unique():
            days = dates[months == month]
            for day, grid in zip(days, field.sel(time=days).to_numpy()):
                flat = grid.ravel()
                for i in date_rows[day]:
                    cells = pixels[starts[i]:ends[i]]
                    values = flat[cells]
                    bad = np.count_nonzero(~np.isfinite(values))
                    if bad:
                        issues.append((daily.event_id.iloc[i], str(day.date()), int(bad)))
                        continue
                    sums[i] = values.sum(dtype=np.float64)
                    if radius is not None:
                        weights = areas[cells]
                        mask_areas[i] = weights.sum()
                        means[i] = np.dot(weights, values)/mask_areas[i]
    if issues:
        raise ValueError(f'Missing QGPV LWA samples (event, day, cells): {issues}')
    assert np.isfinite(sums).all()
    data = daily.assign(qgpv_lwa_sum_m_s=sums)
    if radius is not None:
        np.testing.assert_allclose(mask_areas, daily.area_km2, rtol=1e-10)
        assert np.isfinite(means).all()
        data['qgpv_lwa_area_mean_m_s'] = means
    return data


def summarize(data, seasons, lo, hi):
    index = pd.MultiIndex.from_product([seasons, SURFACES, range(lo, hi+1)],
                                      names=['season', 'surface', 'lag'])
    summary = data.groupby(['season', 'surface', 'lag']).agg(
        z500_lwa_m2=('z500_lwa_m2', 'mean'), z500_lwa_sum_m2=('z500_lwa_sum_m2', 'mean'),
        ridge_t2m_anomaly_K=('ridge_t2m_anomaly_K', 'mean'),
        lwa_n=('z500_lwa_m2', 'count'), ridge_t2m_n=('ridge_t2m_anomaly_K', 'count')).reindex(index)
    summary[['lwa_n', 'ridge_t2m_n']] = summary[['lwa_n', 'ridge_t2m_n']].fillna(0).astype(int)
    np.testing.assert_array_equal(summary.ridge_t2m_n, summary.lwa_n)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ridge-config', type=Path, required=True)
    parser.add_argument('--qgpv-lwa', action='store_true')
    args = parser.parse_args()
    cfg = yaml.safe_load((CONFIG/'AGUA_analysis_NH_peak_t2m.yaml').read_text())
    ridge_cfg = yaml.safe_load(args.ridge_config.read_text())
    scope = ridge_cfg['output']['directory']
    ridge = Path(ridge_cfg['output']['root'])/scope
    nh_scope = scope.replace('JRA3Q_', 'JRA3Q_NH_', 1)
    out = Path(cfg['input']['scratch_root'])/'AGUA_analysis'/nh_scope
    samples = pd.read_csv(out/f'{STEM}_events.csv', parse_dates=['peak_date', 'start', 'end'])
    assert samples.event_id.is_unique and samples.hemisphere.eq('NH').all()
    if args.qgpv_lwa:
        budget = yaml.safe_load((CONFIG/'hotcoldRidge.yaml').read_text())['input']
        source = Path(budget['budget_root'])/f"LWA_column_{budget['budget_period']}.nc"
        daily = pd.read_csv(out/f'{SERIES_STEM}_event_days.csv', parse_dates=['date', 'peak_date'])
        assert set(daily.event_id) == set(samples.event_id)
        assert not daily.duplicated(['event_id', 'lag']).any()
        daily = extract_column_lwa(daily, ridge, scope, source)
        summary = daily.groupby(['season', 'surface', 'lag'], as_index=False).agg(
            qgpv_lwa_sum_m_s=('qgpv_lwa_sum_m_s', 'mean'),
            ridge_t2m_anomaly_K=('ridge_t2m_anomaly_K', 'mean'),
            event_count=('event_id', 'size'))
        assert len(summary) == 52
        z500 = pd.read_csv(out/f'{SERIES_STEM}.csv').sort_values(['season', 'surface', 'lag'])
        np.testing.assert_array_equal(summary.event_count, z500.lwa_n)
        np.testing.assert_allclose(summary.ridge_t2m_anomaly_K, z500.ridge_t2m_anomaly_K)
        plot(samples, ROOT/'figs/AGUA_analysis'/nh_scope/f'{STEM}.png', series=summary, event_counts=True)
        summary.to_csv(out/f'{QGPV_SERIES_STEM}.csv', index=False)
        print(summary.loc[summary.lag.eq(0)].to_string(index=False), flush=True)
        return
    t2m = yaml.safe_load((CONFIG/cfg['input']['t2m_source_config']).read_text())['input']['t2m_anomaly']
    d = extract(samples, ridge, scope, cfg, t2m, ridge_cfg['identification']['earth_radius_km'])
    lo, hi = cfg['peak_evolution']['lags_days']
    summary = summarize(d, MONTHS, lo, hi)
    print(summary.xs(0, level='lag'), flush=True)
    summary = summary.reset_index()
    plot(samples, ROOT/'figs/AGUA_analysis'/nh_scope/f'{STEM}.png', series=summary)
    summary.to_csv(out/f'{SERIES_STEM}.csv', index=False)
    d.drop(columns=['start', 'end']).to_csv(out/f'{SERIES_STEM}_event_days.csv', index=False)


if __name__ == '__main__':
    main()
