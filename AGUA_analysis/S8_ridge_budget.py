"""Peak-day heating and LWA tendency composites using reference budget conventions."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from netCDF4 import Dataset
import xarray as xr
import yaml

from S1_peak_t2m_distribution import CONFIG, ROOT, SURFACES
from S7_annual_ridge_t2m import STEM as COHORT_STEM

sys.path.insert(0, str(ROOT/'HWridgeMatch'))
from composite_common import (H, HEIGHT, WEIGHT, interpolate_heating, interpolation_weights,
                              latitude_mean, sample_geometry, sample_patch)

STEM = 'NH_annual_land_ocean_peak_budget'
HEATING_STEM = 'NH_{season}_land_ocean_peak_heating'
SEASONAL_BUDGET_STEM = 'NH_{season}_land_ocean_peak_budget'


def settings():
    default = CONFIG/'AGUA_analysis_ridge_physics.yaml'
    cfg = yaml.safe_load(Path(os.environ.get('AGUA_PHYSICS_CONFIG', default)).read_text())
    rc = yaml.safe_load((CONFIG/cfg['ridge_config']).read_text())
    ref = yaml.safe_load((CONFIG/cfg['reference_budget_config']).read_text())
    scope = rc['output']['directory']
    ridge = Path(rc['output']['root'])/scope
    nh = scope.replace('JRA3Q_', 'JRA3Q_NH_', 1)
    out = ridge.parent.parent/'AGUA_analysis'/nh
    cohort = out/f'{COHORT_STEM}_cohort.csv'
    events = pd.read_csv(cohort if cohort.exists() else out/f'{COHORT_STEM}_events.csv',
                         parse_dates=['peak_date'])
    assert events.event_id.is_unique and events.hemisphere.eq('NH').all()
    centers = pd.read_csv(ridge/f'events_{scope}.csv', parse_dates=['peak_date'],
                          usecols=['event_id', 'peak_date', 'peak_core_centroid_lat', 'peak_core_centroid_lon'])
    events = events.merge(centers, on=['event_id', 'peak_date'], validate='one_to_one', how='left')
    assert np.isfinite(events[['peak_core_centroid_lat', 'peak_core_centroid_lon']]).all().all()
    return cfg, ref['input'], out, ROOT/'figs/AGUA_analysis'/nh, events


def year_extract(year, heating_season=None, include_tendencies=False):
    cfg, ref, out, _, events = settings()
    events = events.loc[events.peak_date.dt.year.eq(year)]
    if heating_season:
        seasons = yaml.safe_load((CONFIG/'AGUA_analysis_NH_peak_t2m.yaml').read_text())['selection']['peak_months']
        events = events.loc[events.peak_date.dt.month.isin(seasons[heating_season.capitalize()])]
    geometry = {r.event_id: sample_geometry(r.peak_core_centroid_lat, r.peak_core_centroid_lon, cfg)
                for r in events.itertuples()}
    by_date = {date: list(rows.itertuples()) for date, rows in events.groupby('peak_date')}
    dates = pd.DatetimeIndex(by_date)
    assert len(dates)
    d = cfg['domain']
    y = np.arange(-d['latitude_half_width'], d['latitude_half_width']+.01, d['resolution_degrees'])
    x = np.arange(-d['longitude_half_width'], d['longitude_half_width']+.01, d['resolution_degrees'])
    processes = cfg['budget']['processes']
    coords = {'surface': list(SURFACES), 'process': processes, 'relative_lat': y,
              'relative_lon': x, 'height': HEIGHT, 'pressure': ('height', 1000*np.exp(-HEIGHT/H))}
    ll = ('surface', 'relative_lat', 'relative_lon')
    lh = ('surface', 'height', 'relative_lon')
    dims = {f'{v}_latlon': ('process', *ll) for v in ('heating', 'tendency', 'heating_fill_fraction')}
    dims.update({f'{v}_lonheight': ('process', *lh) for v in ('heating', 'tendency', 'heating_fill_fraction')})
    dims['Fh_div_column'] = ll
    if heating_season and not include_tendencies:
        dims = {key: dims[key] for key in ('heating_latlon', 'heating_fill_fraction_latlon')}
    sizes = {key: len(coords[key]) for key in ('surface', 'process', 'relative_lat', 'relative_lon', 'height')}
    sums = {key: np.zeros(tuple(sizes[name] for name in axes)) for key, axes in dims.items()}
    weights = {key: np.zeros_like(s) for key, s in sums.items()}

    def add(key, patch, surface, process):
        index = surface if process is None else (process, surface)
        finite = np.isfinite(patch)
        sums[key][index] += np.where(finite, patch, 0)
        weights[key][index] += finite

    def accumulate(name, data, date, process=None):
        for event in by_date[date]:
            geom, area = geometry[event.event_id]
            patch = sample_patch(data, geom)
            surface = SURFACES.index(event.surface)
            if name=='Fh_div_column':
                add(name, patch, surface, None)
            else:
                if name != 'tendency':
                    column = np.sum(patch*WEIGHT[:, None, None], axis=0)
                    add(name+'_latlon', column, surface, process)
                if name+'_lonheight' in dims:
                    add(name+'_lonheight', latitude_mean(patch, area), surface, process)

    if 'Fh_div_column' in dims:
        root = Path(ref['budget_root'])
        period = ref['budget_period']
        paths = {'Fh_div_column': ('Fh_div_column', None, 'Fh_div_column')}
        for i, process in enumerate(processes):
            paths[f'dAdt_{process}'] = ('tendency', i, f'dAdt_{process}')
            paths[f'dAdt_{process}_column'] = ('tendency_latlon', i, f'dAdt_{process}_column')
        for file, (name, process, variable) in paths.items():
            with xr.open_dataset(root/f'{file}_{period}.nc') as source:
                field = source[variable]
                assert field.units == 'm s-2'
                np.testing.assert_array_equal(field.lat, np.arange(-90, 90.01, 1.25))
                np.testing.assert_array_equal(field.lon, np.arange(0, 360, 1.25))
                if name == 'tendency':
                    np.testing.assert_array_equal(field.height, HEIGHT)
                values = field.sel(time=dates).to_numpy()
            for date, field in zip(dates, values):
                field = field.astype(float)*86400
                if name == 'tendency_latlon':
                    for event in by_date[date]:
                        geom, _ = geometry[event.event_id]
                        add(name, sample_patch(field, geom), SURFACES.index(event.surface), process)
                else:
                    accumulate(name, field, date, process)
            del values
            print(f'{year}: {file}', flush=True)

    raw = yaml.safe_load((ROOT/'config/datasets'/ref['raw_config']).read_text())
    variables = {v['outputname']: v for v in raw['variables'].values()}
    for month in dates.to_period('M').unique():
        md = dates[dates.to_period('M') == month]
        wanted = pd.DatetimeIndex([day+pd.Timedelta(hours=h) for day in md for h in (0,6,12,18)])
        for pi, p in enumerate(processes):
            spec = variables[p]
            pattern = spec['file_pattern'].replace('/*/', "/" + month.strftime("%Y%m") + "/", 1)
            native = None
            seen = np.zeros(len(wanted), bool)
            pressure = None
            for path in sorted(Path(raw['input']['root']).glob(pattern)):
                with Dataset(path) as source:
                    field = source[spec['variable']]
                    assert field.units == 'K s-1'
                    calendar = pd.DatetimeIndex(xr.coding.times.decode_cf_datetime(
                        source['time'][:], source['time'].units, getattr(source['time'], 'calendar', 'standard')))
                    ix = calendar.get_indexer(wanted)
                    selected = np.flatnonzero(ix >= 0)
                    if not len(selected):
                        continue
                    assert not seen[selected].any()
                    seen[selected] = True
                    po, yo, xo = [np.argsort(source[key][:]) for key in ('pressure_level', 'lat', 'lon')]
                    current_pressure = np.asarray(source['pressure_level'][:])[po]
                    assert len(current_pressure) == 45
                    np.testing.assert_array_equal(np.asarray(source['lat'][:])[yo], np.arange(-90, 90.01, 1.25))
                    np.testing.assert_array_equal(np.asarray(source['lon'][:])[xo], np.arange(0, 360, 1.25))
                    if pressure is not None:
                        np.testing.assert_array_equal(pressure, current_pressure)
                    pressure = current_pressure
                    values = np.ma.asarray(field[ix[selected]], dtype='float32').filled(np.nan)
                    assert not np.isinf(values).any()
                    if native is None:
                        native = np.empty((len(wanted), *values.shape[1:]), dtype='float32')
                    native[selected] = values[:, po][:, :, yo][:, :, :, xo]
                    del values
            assert seen.all() and pressure is not None
            op = interpolation_weights(pressure)
            for j, date in enumerate(md):
                snapshots = native[4*j:4*j+4]
                missing = np.isnan(snapshots)
                heating = np.where(missing, 0, snapshots).mean(axis=0, dtype=float)
                accumulate('heating', interpolate_heating(heating, op)*86400, date, pi)
                accumulate('heating_fill_fraction', interpolate_heating(missing.mean(axis=0), op), date, pi)
            del native
        print(f'{year}: heating {month}', flush=True)
    variables = {f'{name}_{suffix}': (dims[name], values[name])
                 for name in dims for suffix, values in [('sum', sums), ('weight', weights)]}
    count = events.surface.value_counts().reindex(SURFACES, fill_value=0).to_numpy()
    result = xr.Dataset(variables, coords=coords)
    result['event_count'] = ('surface', count)
    seasonal_stem = SEASONAL_BUDGET_STEM if include_tendencies else HEATING_STEM
    stem = seasonal_stem.format(season=heating_season) if heating_season else STEM
    path = out/f'{stem}_{year}.nc'
    temporary = path.with_suffix('.partial.nc')
    result.to_netcdf(temporary)
    temporary.replace(path)
    print(f'{year} COMPLETE: {len(events)} events', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--year', type=int, required=True)
    parser.add_argument('--heating-season', choices=('summer', 'winter'))
    parser.add_argument('--include-tendencies', action='store_true')
    args = parser.parse_args()
    year_extract(args.year, args.heating_season, args.include_tendencies)
