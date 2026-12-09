"""Compute seasonal grid-cell ridge-day frequencies from the native daily area masks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S1_peak_t2m_distribution import CONFIG, ROOT, STEM, SURFACES, plot

FREQUENCY_STEM = 'NH_ridge_day_frequency_land_ocean_summer_winter'


def classify(events, peak_days, lat, lon, starts, ends, pixels, land_threshold):
    spec = yaml.safe_load((ROOT/'config/datasets/jra3q_land_fraction.yaml').read_text())
    with xr.open_dataset(spec['path']) as source:
        land = source[spec['variable']].isel(time=0).sortby('lat')
        np.testing.assert_array_equal(land.lat, lat)
        np.testing.assert_array_equal(land.lon, lon)
        values = land.values.ravel()
    assert np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all()
    bounds = np.clip(lat[:, None]+[-.625, .625], -90, 90)
    area = np.repeat(np.diff(np.sin(np.deg2rad(bounds)), axis=1).ravel(), len(lon))
    obs = events[['event_id', 'peak_date']].merge(
        peak_days, left_on=['event_id', 'peak_date'], right_on=['event_id', 'date'],
        validate='one_to_one', how='left').mask_observation
    assert obs.notna().all()
    fractions = []
    for i in obs.astype(int):
        mask = pixels[starts[i]:ends[i]]
        fractions.append(np.average(values[mask], weights=area[mask]))
    return events.assign(peak_land_area_fraction=fractions,
                         surface=np.where(np.asarray(fractions) >= land_threshold, *SURFACES))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ridge-config', type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load((CONFIG/'AGUA_analysis_NH_peak_t2m.yaml').read_text())
    source = cfg['input']
    scratch = Path(source['scratch_root'])
    scope = source['scope']
    output_scope = cfg['output']['scope']
    ridge = scratch/'Ridgecentered'/scope
    if args.ridge_config:
        ridge_cfg = yaml.safe_load(args.ridge_config.read_text())
        variant = ridge_cfg['output']['directory']
        prefix = scope + '_'
        if variant != scope:
            if not variant.startswith(prefix):
                raise ValueError(f'Expected ridge scope {scope} or a variant beginning with {prefix}')
            output_scope += '_' + variant.removeprefix(prefix)
        scope = variant
        ridge = Path(ridge_cfg['output']['root'])/scope
    out = scratch/'AGUA_analysis'/output_scope
    months = cfg['selection']['peak_months']
    by_month = {month: season for season, values in months.items() for month in values}
    calendar = pd.date_range(cfg['ridge_frequency']['calendar_start'],
                             cfg['ridge_frequency']['calendar_end'])
    total = np.array([calendar.month.isin(values).sum() for values in months.values()])
    daily = pd.read_csv(ridge/f'event_days_{scope}.csv',
                        usecols=['event_id', 'date', 'mask_observation'], parse_dates=['date'])
    catalogue = pd.read_csv(ridge/f'events_{scope}.csv', usecols=['event_id', 'hemisphere', 'peak_date',
                                                               'peak_core_centroid_lat', 'peak_core_centroid_lon'],
                            parse_dates=['peak_date'])
    assert catalogue.event_id.is_unique
    annual_events = catalogue.loc[catalogue.hemisphere.eq(cfg['selection']['hemisphere']), 'event_id']
    annual = daily.loc[daily.event_id.isin(annual_events)]
    assert annual.event_id.nunique() == len(annual_events) and annual.date.isin(calendar).all()
    with xr.open_dataset(ridge/f'event_masks_{scope}.nc') as masks:
        lat, lon = masks.lat.values, masks.lon.values
        starts = masks.area_start.values
        ends = starts + masks.area_count.values
        pixels = masks.area_grid_index.values
        obs = annual.mask_observation.to_numpy()
        np.testing.assert_array_equal(masks.event_id.values[obs], annual.event_id)
        np.testing.assert_array_equal(masks.time.values[obs], annual.date.to_numpy())
    if args.ridge_config:
        season = catalogue.peak_date.dt.month.map(by_month)
        selected = catalogue.loc[catalogue.event_id.isin(annual_events) & season.notna()].assign(season=season)
        events = classify(selected, annual, lat, lon, starts, ends, pixels,
                          cfg['selection']['land_fraction_minimum'])
        out.mkdir(parents=True, exist_ok=True)
        events.to_csv(out/f'{FREQUENCY_STEM}_events.csv', index=False)
    else:
        events = pd.read_csv(out/f'{STEM}_events.csv')
    assert events.event_id.is_unique
    daily = daily.merge(events[['event_id', 'season', 'surface']], on='event_id', validate='many_to_one')
    assert daily.event_id.nunique() == len(events) and daily.date.isin(calendar).all()
    daily = daily.loc[daily.date.dt.month.map(by_month).eq(daily.season)]
    counts = np.zeros((len(months), len(SURFACES), len(lat)*len(lon)), dtype=np.int32)
    for (season, surface, _), day in daily.groupby(['season', 'surface', 'date'], sort=False):
        covered = np.unique(np.concatenate([pixels[starts[i]:ends[i]] for i in day.mask_observation]))
        counts[list(months).index(season), SURFACES.index(surface), covered] += 1
    annual_counts = np.zeros(len(lat)*len(lon), dtype=np.int32)
    for _, day in annual.groupby('date', sort=False):
        covered = np.unique(np.concatenate([pixels[starts[i]:ends[i]] for i in day.mask_observation]))
        annual_counts[covered] += 1
    annual_counts = annual_counts.reshape(len(lat), len(lon))
    assert (annual_counts <= len(calendar)).all()
    counts = counts.reshape(len(months), len(SURFACES), len(lat), len(lon))
    assert (counts <= total[:, None, None, None]).all()
    assert (annual_counts >= counts.max(axis=(0, 1))).all()
    event_counts = events.groupby(['season', 'surface']).size().unstack().reindex(
        index=list(months), columns=list(SURFACES))
    dims = ('season', 'surface', 'lat', 'lon')
    result = xr.Dataset(
        {'ridge_days': (dims, counts, {'units': 'days'}),
         'total_days': ('season', total, {'units': 'days'}),
         'ridge_frequency': (dims, counts/total[:, None, None, None], {'units': '1'}),
         'annual_ridge_days': (('lat', 'lon'), annual_counts, {'units': 'days'}),
         'annual_ridge_frequency': (('lat', 'lon'), annual_counts/len(calendar), {'units': '1'}),
         'annual_total_days': ((), len(calendar), {'units': 'days'}),
         'annual_event_count': ((), len(annual_events)),
         'event_count': (('season', 'surface'), event_counts.to_numpy())},
        coords={'season': list(months), 'surface': list(SURFACES), 'lat': lat, 'lon': lon},
        attrs={'ridge_scope': scope, 'numerator': cfg['ridge_frequency']['numerator'], 'denominator': cfg['ridge_frequency']['denominator'],
               'marker_center': cfg['composite']['marker_center']}).sel(lat=slice(0, 90))
    result.to_netcdf(out/f'{FREQUENCY_STEM}.nc')
    if scope != source['scope'] + '_z100_area500000':
        dest = ROOT/'figs/AGUA_analysis'/output_scope/f'{FREQUENCY_STEM}.png'
        dest.parent.mkdir(parents=True, exist_ok=True)
        plot(result, events, dest, frequency=True)
        print(dest)
    print(f'Annual: {len(annual_events)} events, {len(calendar)} calendar days')
    print(event_counts)
    print(f'Annual peak frequency: {100*result.annual_ridge_frequency.max().item():.2f}%')
    print(result.total_days.to_series())
    print((100*result.ridge_frequency.max(('lat', 'lon'))).to_series())


if __name__ == '__main__':
    main()
