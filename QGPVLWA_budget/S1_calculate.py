"""Parallel daily means of four independently diagnosed JRA-3Q LWA budgets."""
import os
# Set these before importing numerical libraries; one BLAS thread per day worker.
os.environ['MPI4PY_RC_INITIALIZE'] = '0'
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
import sys
sys.dont_write_bytecode = True
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import json
import hashlib
import time
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from netCDF4 import Dataset
from S1_physics import calculate_snapshot, FIELDS, HEATING, HEIGHT, H, RHO, WEIGHT

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE.parent / 'config/datasets/jra3q.yaml'
CONFIG = yaml.safe_load(CONFIG_PATH.read_text())
LAT = np.arange(-90.0, 90.01, 1.25)
LON = np.arange(0.0, 360.0, 1.25)
# Proposed eleventh output: keep the original lower-boundary column formula.
OUTPUTS = FIELDS + ['Fh_div_column']


def read_day(day):
    """Keep all four samples; never average U/V/T or heating before diagnosis."""
    variables = {}
    expected = pd.date_range(day, periods=4, freq='6h')
    for spec in CONFIG['variables'].values():
        pattern = spec['file_pattern'].replace('/*/', '/' + day[:7].replace('-', '') + '/', 1)
        pieces = []
        for path in sorted(Path(CONFIG['input']['root']).glob(pattern)):
            with xr.open_dataset(path) as ds:
                part = ds[spec['variable']].sel(time=slice(day, day + 'T23:59:59'))
                if part.sizes['time']:
                    assert part.attrs['units'] == spec['units']
                    pieces.append(part.load())
        if not pieces:
            raise FileNotFoundError(f'{day}: {spec["variable"]}')
        da = xr.concat(pieces, dim='time').sortby('time').sortby('lat').sortby('lon')
        da = da.sortby('pressure_level', ascending=False)
        np.testing.assert_array_equal(da.time.values, expected.values)
        np.testing.assert_array_equal(da.lat.values, LAT)
        np.testing.assert_array_equal(da.lon.values, LON)
        variables[spec['outputname']] = da
    # exact join avoids silently creating NaNs when pressure grids differ.
    aligned = xr.align(*variables.values(), join='exact')
    data = xr.Dataset(dict(zip(variables, aligned)))
    for name in ['U', 'V', 'T']:
        if not np.isfinite(data[name]).all():
            raise ValueError(f'{day}: missing {name}; inspect inputs before filling')
    return data


def calculate_day(day):
    data = read_day(day)
    mean = None
    for hour in range(4):
        fields = {name: data[name].isel(time=hour).values.astype('float64')
                  for name in data.data_vars}
        # Zero missing heating, as in the original code, independently at each time.
        for name in HEATING:
            fields[name] = np.nan_to_num(fields[name], nan=0.0, posinf=np.nan, neginf=np.nan)
        result = calculate_snapshot(fields, data.pressure_level.values, LAT, LON)
        if mean is None:
            mean = {name: result[name].copy() / 4 for name in OUTPUTS}
        else:
            for name in OUTPUTS:
                mean[name] += result[name] / 4
        print(f'{day}: {hour * 6:02d} UTC finished', flush=True)
    # QGPV/LWA must be complete; dynamical terms have an expected equatorial mask.
    for name in ['QGPV', 'LWA']:
        if not np.isfinite(mean[name]).all():
            raise ValueError(f'{day}: invalid {name}')
    for name in OUTPUTS[2:]:
        if not np.isfinite(mean[name][..., (LAT >= 5) & (LAT <= 85), :]).all():
            raise ValueError(f'{day}: invalid northern extratropical {name}')
    return day, {name: value.astype('float32') for name, value in mean.items()}


def open_output(path, name, days):
    """Only the parent process opens these files for writing."""
    if path.exists():
        ds = Dataset(path, 'r+')
        if ds.start_date != days[0] or ds.end_date != days[-1]:
            ds.close()
            raise ValueError(f'Date range differs in {path}; use another output directory')
        return ds
    ds = Dataset(path, 'w', format='NETCDF4')
    ds.createDimension('time', None)
    ds.createDimension('lat', len(LAT))
    ds.createDimension('lon', len(LON))
    time = ds.createVariable('time', 'f8', ('time',))
    time.units, time.calendar = 'days since 1980-01-01 00:00:00', 'proleptic_gregorian'
    time.long_name = 'date of the four source labels 00, 06, 12, 18 UTC'
    time[:] = (pd.to_datetime(days) - pd.Timestamp('1980-01-01')).days
    for key, values, units in [('lat', LAT, 'degrees_north'), ('lon', LON, 'degrees_east')]:
        coord = ds.createVariable(key, 'f8', (key,))
        coord[:], coord.units = values, units
    if name == 'Fh_div_column':
        dims, chunks = ('time', 'lat', 'lon'), (1, len(LAT), len(LON))
    else:
        ds.createDimension('height', len(HEIGHT))
        for key, values, units in [
            ('height', HEIGHT, 'm'), ('pressure', 1000 * np.exp(-HEIGHT / H), 'hPa'),
            ('rho', RHO, '1'), ('column_weight', WEIGHT, '1')]:
            coord = ds.createVariable(key, 'f8', ('height',))
            coord[:], coord.units = values, units
        ds['height'].long_name = 'pseudoheight z = -H * ln(p / 1000 hPa)'
        ds['height'].positive = 'up'
        ds['rho'].long_name = 'relative density exp(-height / H)'
        ds['column_weight'].long_name = 'rho / sum(rho), over saved 1-47 km layers'
        dims, chunks = ('time', 'height', 'lat', 'lon'), (1, 1, len(LAT), len(LON))
    var = ds.createVariable(name, 'f4', dims, zlib=True, complevel=4,
                            shuffle=True, chunksizes=chunks, fill_value=np.float32(np.nan))
    var.units = 's-1' if name == 'QGPV' else ('m s-1' if name == 'LWA' else 'm s-2')
    var.cell_methods = 'time: mean'
    var.long_name = name
    ds.start_date, ds.end_date = days[0], days[-1]
    ds.source = 'JRA-3Q d640000; original 1.25-degree global grid'
    ds.scale_height_m = H
    ds.method = 'Arithmetic mean of diagnostics computed separately at four source time labels'
    ds.heating_time_note = '6-hour average forecast heating paired by archive label with instantaneous analysis; time-bound shift not applied'
    ds.column_formula = 'sum(field * column_weight, height), preserving NaNs; Fh_div_column uses a separate lower-boundary formula'
    ds.missing_heating = 'NaN heating filled with zero at each source time'
    ds.reference_boundary_degrees = 2.5
    ds.reference_boundary_condition = 1
    ds.smoothing = 'none'
    return ds


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', default='1980-01-01')
    parser.add_argument('--end', default='2025-12-31')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-hours', type=float, default=0, help='Stop between batches after this many hours; 0 means no limit')
    parser.add_argument('--output', type=Path, default=Path('/glade/derecho/scratch/yanjunhu/BHWT/data'))
    args = parser.parse_args()
    days = pd.date_range(args.start, args.end).strftime('%Y-%m-%d').tolist()
    if not days or args.workers < 1 or args.max_hours < 0:
        parser.error('Need a nonempty date range, workers >= 1 and max-hours >= 0')
    args.output.mkdir(parents=True, exist_ok=True)
    stamp = days[0].replace('-', '') + '_' + days[-1].replace('-', '')
    paths = {name: args.output / f'{name}_{stamp}.nc' for name in OUTPUTS}
    progress = args.output / f'completed_days_{stamp}.txt'
    completed = set(progress.read_text().splitlines()) if progress.exists() else set()
    if completed and not all(p.exists() for p in paths.values()):
        raise FileNotFoundError('Progress exists but some variable files are missing')
    pending = [day for day in days if day not in completed]
    print(f'{len(days)} days; {len(pending)} pending; {args.workers} daily workers', flush=True)
    # Refuse to mix different code/configuration in a resumed run.
    source_files = [Path(__file__), HERE / 'S1_physics.py', CONFIG_PATH]
    source_files += list((HERE.parent / 'upstream/budget_Merra2_analysis').glob('lwa_qgpv_budget_*.py'))
    metadata = {'start':days[0], 'end':days[-1], 'outputs':OUTPUTS,
                'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}}
    record = args.output / f'run_metadata_{stamp}.json'
    if record.exists() and json.loads(record.read_text()) != metadata:
        raise ValueError('Code/configuration differs from the existing run; use another output directory')
    record.write_text(json.dumps(metadata, indent=2))
    index = {day:i for i, day in enumerate(days)}
    started = time.monotonic()
    with ExitStack() as stack:
        files = {name:stack.enter_context(open_output(path, name, days)) for name,path in paths.items()}
        pool = stack.enter_context(ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')))
        # Submit only one worker-sized batch: completed daily arrays cannot accumulate without bound.
        for first in range(0, len(pending), args.workers):
            if args.max_hours and time.monotonic() - started >= args.max_hours * 3600:
                print('Time budget reached; files closed normally; resubmit to continue.', flush=True)
                break
            batch = pending[first:first + args.workers]
            for day, values in pool.map(calculate_day, batch):
                for name, nc in files.items():
                    nc[name][index[day]] = values[name]
                    nc.sync()
                # Mark complete only after all eleven fields have been written.
                with progress.open('a') as log:
                    log.write(day + '\n')
                print(f'SAVED {day}', flush=True)
