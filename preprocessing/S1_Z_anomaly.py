"""All-level extension of HotColdBlock/S1_Z500_anomaly.py.

Remove instantaneous full-longitude zonal mean, then centered smoothed
monthly climatology. Month workers read four snapshots/day in float64.
"""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
os.environ['MPI4PY_RC_INITIALIZE'] = '0'
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from netCDF4 import Dataset, date2num

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent / 'config/variations/Z_anomaly_global_daily_AS_1980_2025.yaml'


def settings(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    dataset = yaml.safe_load((path.parent / cfg['dataset_config']).resolve().read_text())
    spec = dataset['variables']['anl_p125_hgt']
    assert cfg['climatology']['remove_instantaneous_zonal_mean']
    assert cfg['climatology']['monthly_weighting'] == 'equal'
    assert cfg['processing']['daily_hours_utc'] == [0, 6, 12, 18]
    assert cfg['processing']['missing_values'] == 'error'
    assert cfg['processing']['input_frequency'] == cfg['processing']['calculation_frequency'] == '6hourly'
    assert cfg['processing']['output_frequency'] == 'daily'
    assert cfg['climatology']['rolling_months'] % 2 == 1
    assert cfg['climatology']['rolling_months'] >= 3
    start, end = pd.Timestamp(cfg['time']['start']), pd.Timestamp(cfg['time']['end'])
    base_start, base_end = pd.Timestamp(cfg['climatology']['baseline_start']), pd.Timestamp(cfg['climatology']['baseline_end'])
    # Full baseline months keep monthly weighting and rolling edges unambiguous.
    assert base_start.day == 1 and base_end == base_end + pd.offsets.MonthEnd(0)
    assert base_start <= start <= end <= base_end
    identity = hashlib.sha256(Path(__file__).read_bytes() + json.dumps([cfg, dataset], sort_keys=True).encode()).hexdigest()
    scope = f'JRA3Q_{start:%Y%m%d}_{end:%Y%m%d}_daily_1p25deg_AS'
    out = Path(cfg['output']['root']) / scope
    return cfg, dataset, spec, identity, out


def source_month(month, dataset, spec):
    pattern = spec['file_pattern'].replace('/*/', f'/{month:%Y%m}/', 1)
    paths = sorted(Path(dataset['input']['root']).glob(pattern))
    if not paths:
        raise FileNotFoundError(pattern)
    return paths


def read_month(paths, variable, month):
    pieces = [xr.open_dataset(p) for p in paths]
    try:
        # Lazily concatenate; only one day's four snapshots are loaded at once.
        z = pieces[0][variable] if len(pieces) == 1 else xr.concat([d[variable] for d in pieces], dim='time')
        z = z.sortby('time').sortby('lat').sortby('lon')
        expected = pd.date_range(month, month + pd.offsets.MonthBegin(1), freq='6h', inclusive='left')
        np.testing.assert_array_equal(z.time.values, expected.values)
        np.testing.assert_array_equal(z.lat.values, np.arange(-90, 90.01, 1.25))
        np.testing.assert_array_equal(z.lon.values, np.arange(0, 360, 1.25))
        assert z.sizes['pressure_level'] == 45 and bool((z.pressure_level > 0).all())
        assert z.attrs['units'] == 'gpm'
        yield z
    finally:
        for ds in pieces:
            ds.close()


def valid_existing(path, identity):
    if not path.exists():
        return False
    with Dataset(path) as ds:
        if ds.workflow_hash != identity or ds.complete != 1:
            raise ValueError(f'Incompatible/incomplete output: {path}; use a separate output root')
    return True


def write_field(path, field, identity, cfg, monthly=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    field.attrs.update(units='m', source_units='gpm',
                       method='Remove instantaneous full-longitude zonal mean, then smoothed monthly climatology',
                       baseline_start=cfg['climatology']['baseline_start'], baseline_end=cfg['climatology']['baseline_end'],
                       rolling_months=cfg['climatology']['rolling_months'])
    ds = field.to_dataset()
    ds['pseudoheight'] = -cfg['processing']['scale_height_m'] * np.log(ds.pressure_level / cfg['processing']['pressure_reference_hpa'])
    ds.pseudoheight.attrs = dict(units='m', long_name='Pseudoheight z=-7000 ln(p/1000 hPa); not geometric altitude')
    ds.pressure_level.attrs.update(units='hPa', positive='down', standard_name='air_pressure')
    ds.lat.attrs.update(units='degrees_north')
    ds.lon.attrs.update(units='degrees_east')
    ds.attrs.update(workflow_hash=identity, complete=1, source='JRA-3Q NCAR GDEX d640000',
                    formula='D=Z-mean_lon(Z); M=mean_time_in_month(D); C=mean_by_calendar_month(centered_rolling_mean(M)); Z_anomaly=mean_four_daily_samples(D-C)',
                    vertical_grid='45 native pressure levels; pseudoheight is auxiliary, no vertical interpolation',
                    missing_values='error; no filling', daily_samples='00,06,12,18 UTC',
                    rolling_edges='Full centered window required; incomplete boundary windows excluded',
                    baseline_start=cfg['climatology']['baseline_start'],baseline_end=cfg['climatology']['baseline_end'])
    dims = field.dims
    chunks = tuple(1 if d in ['time', 'month', 'pressure_level'] else field.sizes[d] for d in dims)
    encoding = {field.name: dict(dtype='float64' if monthly else cfg['processing']['storage_dtype'],
                                 zlib=True, complevel=cfg['processing']['compression_level'], chunksizes=chunks)}
    temp = path.with_suffix('.tmp.nc')
    ds.to_netcdf(temp, encoding=encoding)
    temp.replace(path)


def process_month(task):
    config_path, month_text, phase = task
    cfg, dataset, spec, identity, out = settings(config_path)
    month = pd.Timestamp(month_text)
    days = pd.date_range(month, month + pd.offsets.MonthEnd(0), freq='D')
    if phase == 'monthly':
        path = out / 'monthly_departure' / f'Z_departure_{month:%Y%m}.nc'
    else:
        days = days[(days >= cfg['time']['start']) & (days <= cfg['time']['end'])]
        scope = f'JRA3Q_{days[0]:%Y%m%d}_{days[-1]:%Y%m%d}_daily_1p25deg_AS'
        path = out / 'monthly_anomaly' / f'Z_anomaly_{scope}.nc'
    if valid_existing(path, identity):
        print(f'{phase} {month:%Y%m}: complete, skipped', flush=True)
        return str(path)
    paths = source_month(month, dataset, spec)
    from contextlib import contextmanager
    with contextmanager(read_month)(paths, spec['variable'], month) as z:
        if phase == 'daily':
            with xr.open_dataset(out / f'Z_climatology_{out.name}.nc') as ds:
                climate = ds.Z_climatology.sel(month=month.month, drop=True).load()
            for coord in ['pressure_level', 'lat', 'lon']:
                xr.testing.assert_equal(z[coord], climate[coord])
        result = []
        for day in days:
            samples = z.sel(time=slice(day, day + pd.Timedelta(hours=18))).astype('float64').load()
            assert samples.sizes['time'] == 4
            if not np.isfinite(samples.values).all():
                raise ValueError(f'{day}: missing source Z; inspect inputs')
            departure = samples - samples.mean('lon')
            daily = departure.mean('time')
            if phase == 'monthly':
                if not result:
                    result = [daily]
                else:
                    result[0] = result[0] + daily
            else:
                result.append((daily - climate).expand_dims(time=[day]))
        if phase == 'monthly':
            field = (result[0] / len(days)).expand_dims(time=[month]).rename('Z_departure')
        else:
            field = xr.concat(result, dim='time').rename('Z_anomaly')
        write_field(path, field, identity, cfg, monthly=(phase == 'monthly'))
    print(f'{phase} {month:%Y%m}: saved {path}', flush=True)
    return str(path)


def build_climate(config_path):
    cfg, _, _, identity, out = settings(config_path)
    target = out / f'Z_climatology_{out.name}.nc'
    if valid_existing(target, identity):
        return
    months = pd.date_range(cfg['climatology']['baseline_start'], cfg['climatology']['baseline_end'], freq='MS')
    window = cfg['climatology']['rolling_months']
    sums, counts, queue = {}, {}, []
    for month in months:
        path = out / 'monthly_departure' / f'Z_departure_{month:%Y%m}.nc'
        if not valid_existing(path, identity):
            raise FileNotFoundError(path)
        with xr.open_dataset(path) as ds:
            field = ds.Z_departure.isel(time=0, drop=True).load()
        queue.append(field)
        if len(queue) > window:
            queue.pop(0)
        if len(queue) == window:
            center = (month - pd.DateOffset(months=window//2)).month
            smooth = sum(queue) / window
            sums[center] = sums.get(center, 0) + smooth
            counts[center] = counts.get(center, 0) + 1
    assert set(counts) == set(range(1, 13)), 'Baseline must cover all calendar months'
    field = xr.concat([(sums[m]/counts[m]).expand_dims(month=[m]) for m in range(1,13)], dim='month').rename('Z_climatology')
    write_field(target, field, identity, cfg, monthly=True)
    (out/'climatology_month_counts.json').write_text(json.dumps(counts, indent=2))
    print(f'Climatology saved: {target}; counts={counts}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--stage', choices=['monthly', 'climate', 'daily', 'all', 'merge'], default='all')
    parser.add_argument('--workers', type=int)
    args = parser.parse_args()
    cfg, dataset, spec, identity, out = settings(args.config)
    out.mkdir(parents=True, exist_ok=True)
    workers = args.workers or cfg['processing']['workers']
    assert workers > 0
    # Preflight all source months before submitting worker tasks.
    months = pd.date_range(cfg['climatology']['baseline_start'], cfg['climatology']['baseline_end'], freq='MS')
    for month in months:
        source_month(month, dataset, spec)
    stages = ['monthly', 'climate', 'daily'] if args.stage == 'all' else [args.stage]
    for stage in stages:
        if stage == 'climate':
            build_climate(args.config)
        elif stage == 'merge':
            output = out / f'Z_anomaly_{out.name}.nc'
            if valid_existing(output, identity):
                continue
            paths = sorted((out/'monthly_anomaly').glob('Z_anomaly_*.nc'))
            expected = pd.period_range(cfg['time']['start'], cfg['time']['end'], freq='M')
            assert len(paths) == len(expected)
            for path in paths:
                assert valid_existing(path, identity)
            temp = output.with_suffix('.tmp.nc')
            subprocess.run(['cdo', '-s', '-O', '-f', 'nc4', '-z', 'zip_4', 'mergetime', *map(str, paths), str(temp)], check=True)
            with xr.open_dataset(temp) as ds:
                np.testing.assert_array_equal(ds.time.values, pd.date_range(cfg['time']['start'], cfg['time']['end']).values)
                assert ds.Z_anomaly.dims == ('time', 'pressure_level', 'lat', 'lon')
            # CDO omits some custom global attributes; restore provenance and restart flags.
            with Dataset(paths[0]) as source, Dataset(temp, 'r+') as merged:
                merged.setncatts({key: source.getncattr(key) for key in source.ncattrs() if key != 'history'})
            temp.replace(output)
            print(f'Merged: {output}', flush=True)
        else:
            task_months = months if stage == 'monthly' else pd.date_range(pd.Timestamp(cfg['time']['start']).replace(day=1), cfg['time']['end'], freq='MS')
            tasks = [(str(args.config.resolve()), str(m.date()), stage) for m in task_months]
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
                for _ in pool.map(process_month, tasks, chunksize=1):
                    pass
    print(f'Finished {args.stage}; output {out}', flush=True)


if __name__ == '__main__':
    main()
