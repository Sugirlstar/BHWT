"""Compute one hemisphere over the full configured period into complete 6-hourly and daily NetCDF files."""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
import multiprocessing as mp
import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset, date2num
from common import settings, data_directory_name
from ref_mainParallel_ERA5 import prepare_static_fields
from ref_LWA_f2 import eqlat, lwa


def read_z500(output, start, end, hemisphere):
    directory, = output.glob(data_directory_name(hemisphere, frequency='6hourly'))
    path = directory / f'Z500_{directory.name}.nc'
    with xr.open_dataset(path) as ds:
        z = ds.Z500.sel(time=slice(start, end + pd.Timedelta(hours=18))).load()
    expected = pd.date_range(start, end + pd.Timedelta(hours=18), freq='6h').values
    np.testing.assert_array_equal(z.time.values, expected)
    return z.sortby('lat', ascending=False)


def init_worker(values, lat, lon, area, dphi, coslat, hemisphere):
    global WORK
    WORK = values, lat, lon, area, dphi, coslat, hemisphere


def calc_one_t(t):
    # The same hemisphere calculation as ref_mainParallel_ERA5.calc_one_t.
    values, lat, lon, area, dphi, coslat, hemisphere = WORK
    q = eqlat(values[t], area, lat, hemisphere)
    _, latitude_grid = np.meshgrid(lon, lat)
    total, anticyclonic, cyclonic = lwa(values[t], q, len(lat), len(lon),
                                      latitude_grid, lat, dphi, hemisphere)
    # Match the reference's float32 assignment before the cosine division.
    return t, total.astype('float32') / coslat[:, None], anticyclonic, cyclonic


def calculate_month(z, workers, hemisphere):
    lat, lon = z.lat.values, z.lon.values
    area, dphi, _, _, coslat = prepare_static_fields(lat, lon)
    # Reference integrals exclude the equator and use ascending latitude.
    indices = np.flatnonzero(lat != 0)[::-1]
    fields = np.zeros((3, len(z.time), len(lat), len(lon)), dtype='float32')
    with mp.get_context('fork').Pool(
        workers, initializer=init_worker,
        initargs=(z.values[:, indices].astype('float32'), lat[indices], lon,
                  area[indices], dphi[indices], coslat[indices], 1 if hemisphere == 'NH' else 2),
    ) as pool:
        for t, total, anticyclonic, cyclonic in pool.imap_unordered(calc_one_t, range(len(z.time))):
            fields[:, t, indices, :] = np.stack([total, anticyclonic, cyclonic])
    six_hourly = xr.Dataset({
        name: (('time', 'lat', 'lon'), field[:, ::-1])
        for name, field in zip(['LWA', 'LWA_A', 'LWA_C'], fields)
    }, coords={'time': z.time.values, 'lat': lat[::-1], 'lon': lon})
    six_hourly.attrs.update(
        source='JRA-3Q Z500, native 1.25 degree grid',
        method='Nature_Serendipity/LWACodes/mainParallel_ERA5.py and LWA_f2.py',
        convention='Original: only total LWA divided by cos(latitude); equator set to zero.',
    )
    daily = xr.Dataset({
        name: (('time', 'lat', 'lon'), field.reshape(-1, 4, len(lat), len(lon)).mean(axis=1)[:, ::-1])
        for name, field in zip(['LWA', 'LWA_A', 'LWA_C'], fields)
    }, coords={'time': z.time.values[::4], 'lat': lat[::-1], 'lon': lon}, attrs=six_hourly.attrs)
    for name in daily:
        six_hourly[name].attrs.update(units='m2', cell_methods='time: point')
        daily[name].attrs.update(units='m2', cell_methods='time: mean (four 6-hourly LWA diagnoses)')
    return six_hourly, daily


def write_month(result, path, offset):
    """Append directly to one full-period file, without monthly output files."""
    if offset == 0:
        result.to_netcdf(path, unlimited_dims=['time'], encoding={
            name: {'zlib': True, 'complevel': 4, 'dtype': 'float32'} for name in result})
    else:
        with Dataset(path, 'a') as target:
            stop = offset + result.sizes['time']
            target['time'][offset:stop] = date2num(
                pd.DatetimeIndex(result.time.values).to_pydatetime(), target['time'].units,
                calendar=target['time'].calendar)
            for name in result:
                target[name][offset:stop] = result[name].values


def main():
    cfg, dataset, start, end, workers, output = settings(__doc__)
    hemisphere = os.environ['HEMISPHERE']
    if hemisphere not in ['NH', 'SH']:
        raise ValueError('HEMISPHERE must be NH or SH')
    paths = []
    for frequency in ['6hourly', 'daily']:
        directory = output / data_directory_name(hemisphere, start, end, frequency)
        directory.mkdir(parents=True, exist_ok=True)
        paths.append(directory / f'LWA_{directory.name}.nc')
    dates = pd.date_range(start, end, freq='D')
    offset = 0
    for month in dates.to_period('M').unique():
        days = dates[dates.to_period('M') == month]
        print(f'{hemisphere} {month}: {workers} workers', flush=True)
        six_hourly, daily = calculate_month(
            read_z500(output, days[0], days[-1], hemisphere), workers, hemisphere)
        write_month(six_hourly, paths[0].with_suffix('.tmp.nc'), offset * 4)
        write_month(daily, paths[1].with_suffix('.tmp.nc'), offset)
        offset += len(days)
    for path in paths:
        path.with_suffix('.tmp.nc').replace(path)
        print(f'Saved {path}', flush=True)


if __name__ == '__main__':
    main()
