# Plotting sources: https://github.com/Sugirlstar/Nature_Serendipity
# LWACodes/mainParallel_ERA5.py: time-mean LWA, Reds.
# BlockingSeedFinding/S1_WatershedSeedBlocking_track_daily_NH.py (and SH): blocking days.
# BlockingSeedFinding/S2_Blocking_transfer2array.py and HYJfunction.py: PuRd, PlateCarree maps.
# Source consulted: 2026-09-30. Adapted to the current S1 NetCDF and S2 pickle outputs.
"""Plot time-mean LWA and accumulated blocking/seeding days for NH and SH."""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
import pickle
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point
from common import HERE, settings, event_file, data_directory_name


def mean_lwa(hemisphere, start, end, output):
    """Sum daily fields, not monthly means: each day has equal weight."""
    total = count = None
    times = []
    directory = output / data_directory_name(hemisphere, start, end)
    path = directory / f'LWA_{directory.name}.nc'
    with xr.open_dataset(path) as ds:
        # Read one month at a time to keep the full-period mean memory bounded.
        for month in pd.date_range(start, end).to_period('M').unique():
            field = ds.LWA.sel(time=str(month)).load()
            subtotal = field.astype('float64').sum('time', skipna=True)
            subcount = field.notnull().sum('time')
            total = subtotal if total is None else total + subtotal
            count = subcount if count is None else count + subcount
            times.extend(field.time.values)
    np.testing.assert_array_equal(np.sort(times), pd.date_range(start, end, freq='D').values)
    return (total / count.where(count > 0)).rename('LWA_mean')


def draw_map(field, hemisphere, title, label, cmap, levels, path):
    """Reference map style, with a cyclic longitude column to close the map seam."""
    fig, ax = plt.subplots(figsize=(12, 5), subplot_kw={
        'projection': ccrs.PlateCarree(central_longitude=270)})
    bounds = (0, 90) if hemisphere == 'NH' else (-90, 0)
    ax.set_extent([-180, 180, *bounds], crs=ccrs.PlateCarree())
    values, lon = add_cyclic_point(field.values, coord=field.lon.values)
    maximum = float(field.max())
    cf = ax.contourf(lon, field.lat, values, transform=ccrs.PlateCarree(),
                     levels=np.linspace(0, maximum if maximum > 0 else 1, levels),
                     cmap=cmap, extend='max')
    ax.coastlines(resolution='110m', linewidth=0.7)
    grid = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', linestyle='--', alpha=0.5)
    grid.top_labels = grid.right_labels = False
    ax.set_title(title)
    fig.colorbar(cf, ax=ax, orientation='horizontal', label=label, fraction=0.06, pad=0.13)
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {path}', flush=True)


def plot_hemisphere(hemisphere, start, end, output):
    mean = mean_lwa(hemisphere, start, end, output)
    dates = pd.date_range(start, end, freq='D')
    mean = mean.sel(lat=slice(1.25, 90) if hemisphere == 'NH' else slice(-90, 0))
    climate = xr.Dataset({'LWA_mean': mean})
    for event in ['Blocking', 'Seeding']:
        with event_file(output, event, 'freq', hemisphere, start, end).open('rb') as f:
            days = xr.DataArray(pickle.load(f), dims=('lat', 'lon'), coords=mean.coords)
        climate[f'{event.lower()}_days'] = days
        climate[f'{event.lower()}_days'].attrs.update(units='1', long_name=f'Number of {event.lower()} days')
        climate[f'{event.lower()}_frequency'] = 100.0 * days / len(dates)
        climate[f'{event.lower()}_frequency'].attrs.update(units='%', long_name=f'Percentage of days under {event.lower()}')
    climate.LWA_mean.attrs.update(units='m2', long_name='Time mean of daily Z500-based LWA')
    climate.blocking_frequency.attrs.update(units='%', long_name='Percentage of days blocked')
    climate.attrs.update(start_date=start, end_date=end, number_of_days=len(dates),
                         hemisphere=hemisphere, averaging='Equal weight per day; no spatial smoothing')
    out = output / data_directory_name(hemisphere, start, end) / 'climatology'
    out.mkdir(parents=True, exist_ok=True)
    climate.to_netcdf(out / 'climatology.nc')
    figures = HERE.parent / 'figs' / 'BlockingLWA' / data_directory_name(hemisphere, start, end)
    figures.mkdir(parents=True, exist_ok=True)
    period = f'{start} to {end} ({len(dates)} days)'
    draw_map(mean, hemisphere, f'JRA-3Q {hemisphere}: mean Z500-based LWA\n{period}',
             'Mean LWA (m²)', 'Reds', 15, figures / 'LWA_mean.png')
    for event in ['Blocking', 'Seeding']:
        draw_map(climate[f'{event.lower()}_days'], hemisphere,
                 f'JRA-3Q {hemisphere}: {event.lower()} frequency\n{period}',
                 'Frequency (days)', 'PuRd', 20, figures / f'{event.lower()}_days.png')


def main():
    cfg, dataset, start, end, workers, output = settings(__doc__)
    with ProcessPoolExecutor(max_workers=min(workers, 2), mp_context=mp.get_context('spawn')) as pool:
        tasks = [pool.submit(plot_hemisphere, hemi, start, end, output) for hemi in ['NH', 'SH']]
        for task in tasks:
            task.result()


if __name__ == '__main__':
    main()
