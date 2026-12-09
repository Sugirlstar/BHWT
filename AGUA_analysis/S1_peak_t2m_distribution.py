"""Geographic peak-day T2m anomaly composites and tracked ridge centers."""
from pathlib import Path

import cartopy.crs as ccrs
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from cartopy.util import add_cyclic_point
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'config/variations'
STEM = 'NH_ridge_peak_T2m_anomaly_land_ocean_summer_winter'
SURFACES = ('land', 'ocean')
MARKERS = ('^', 'o')


def main():
    cfg = yaml.safe_load((CONFIG/'AGUA_analysis_NH_peak_t2m.yaml').read_text())
    source = cfg['input']
    selection = cfg['selection']
    scratch = Path(source['scratch_root'])
    scope = source['scope']
    path = scratch/source['classification_module']/scope/source['classification_directory']
    catalogue = pd.read_csv(path/'ridge_event_classification.csv', parse_dates=['peak_date'])
    canonical = pd.read_csv(scratch/'Ridgecentered'/scope/f'events_{scope}.csv', parse_dates=['peak_date'])
    columns = ['event_id', 'peak_date', 'hemisphere', 'peak_core_centroid_lat', 'peak_core_centroid_lon']
    pd.testing.assert_frame_equal(catalogue[columns].sort_values('event_id').reset_index(drop=True),
                                  canonical[columns].sort_values('event_id').reset_index(drop=True))
    seasons = selection['peak_months']
    by_month = {month: name for name, months in seasons.items() for month in months}
    events = catalogue.loc[catalogue.hemisphere.eq(selection['hemisphere']) &
                           catalogue.peak_date.dt.month.isin(by_month)].copy()
    events['season'] = events.peak_date.dt.month.map(by_month)
    fraction = events.peak_land_area_fraction
    assert fraction.between(0, 1).all()
    events['surface'] = np.where(fraction >= selection['land_fraction_minimum'], *SURFACES)
    assert events.surface.eq(events.surface_group).all()
    event_counts = events.groupby(['season', 'surface']).size()
    date_counts = events.groupby(['peak_date', 'season', 'surface']).size().unstack(['season', 'surface'], fill_value=0)
    groups = pd.MultiIndex.from_product([seasons, SURFACES], names=['season', 'surface'])
    date_counts = date_counts.reindex(columns=groups)
    assert (date_counts.sum() == event_counts.reindex(groups)).all()
    t2m = yaml.safe_load((CONFIG/source['t2m_source_config']).read_text())['input']['t2m_anomaly']
    with xr.open_dataset(t2m) as ds:
        field = ds[cfg['composite']['variable']]
        assert field.units == 'K'
        chunk = field.encoding['chunksizes'][field.get_axis_num('time')]
        nh = np.flatnonzero(field.lat.values >= 0)
        field = field.isel(lat=slice(nh[0], nh[-1]+1)).transpose('time', 'lat', 'lon')
        np.testing.assert_array_equal(np.sort(field.lat), np.arange(0, 90.01, 1.25))
        np.testing.assert_array_equal(field.lon, np.arange(0, 360, 1.25))
        calendar = pd.DatetimeIndex(field.time.values)
        ix = calendar.get_indexer(date_counts.index)
        assert (ix >= 0).all()
        sums = np.zeros((len(groups), field.sizes['lat'] * field.sizes['lon']))
        for block in np.unique(ix // chunk):
            mask = ix // chunk == block
            start = block * chunk
            data = field.isel(time=slice(start, start+chunk)).to_numpy()
            slab = data[ix[mask]-start]
            del data
            missing = np.count_nonzero(~np.isfinite(slab), axis=(1, 2))
            if missing.any():
                raise ValueError(f'Missing T2m cells by peak day: {dict(zip(date_counts.index[mask][missing>0], missing[missing>0]))}')
            sums += date_counts.to_numpy()[mask].T @ slab.reshape(len(slab), -1)
            print(f'T2m block {block}: {len(slab)} peak dates', flush=True)
        mean = sums / date_counts.sum().to_numpy()[:, None]
        result = xr.Dataset(
            {'t2m_anomaly': (('season', 'surface', 'lat', 'lon'),
                             mean.reshape(len(seasons), len(SURFACES), field.sizes['lat'], field.sizes['lon']),
                             {'units': 'K'}),
             'event_count': (('season', 'surface'), date_counts.sum().to_numpy().reshape(len(seasons), len(SURFACES)))},
            coords={'season': list(seasons), 'surface': list(SURFACES), 'lat': field.lat, 'lon': field.lon},
            attrs={'weighting': cfg['composite']['weighting'], 'anchor': 'ridge peak day',
                   'marker_center': cfg['composite']['marker_center'], 't2m_source': t2m})
    print(event_counts, flush=True)
    destination = ROOT/'figs/AGUA_analysis'/cfg['output']['scope']
    destination.mkdir(parents=True, exist_ok=True)
    plot(result, events, destination/f'{STEM}.png')
    out = scratch/'AGUA_analysis'/cfg['output']['scope']
    out.mkdir(parents=True, exist_ok=True)
    result.to_netcdf(out/f'{STEM}.nc')
    events[columns + ['season', 'surface', 'peak_land_area_fraction']].to_csv(out/f'{STEM}_events.csv', index=False)
    print(destination/f'{STEM}.png', flush=True)


def plot(result, events, path, frequency=False):
    geo = ccrs.PlateCarree()
    projection = ccrs.PlateCarree(central_longitude=180)
    annual = frequency and 'annual_ridge_frequency' in result
    split_colorbars = annual
    fig = plt.figure(figsize=(14, 7.8 if annual else 5.4),
                     layout='none' if split_colorbars else 'constrained')
    if split_colorbars:
        grid = fig.add_gridspec(4, 4, height_ratios=[1, 1, .30, 1],
                                left=.055, right=.99, bottom=.075, top=.915,
                                hspace=.23, wspace=.25)
    else:
        grid = fig.add_gridspec(3 if annual else 2, 4)
    data = 100*result.ridge_frequency if frequency else result.t2m_anomaly
    largest = abs(data).max().item()
    if annual:
        largest = max(largest, 100*result.annual_ridge_frequency.max().item())
    step = 1 if frequency else .25
    limit = max(step, np.ceil(largest/step)*step)
    levels = np.linspace(0 if frequency else -limit, limit, 17)
    cmap = 'YlOrRd' if frequency else 'RdBu_r'
    contour_step = 10
    panels = []
    for i, season in enumerate(result.season.values):
        for j, (surface, marker) in enumerate(zip(SURFACES, MARKERS)):
            sample = events.loc[events.season.eq(season) & events.surface.eq(surface)]
            assert len(sample) == result.event_count.sel(season=season, surface=surface).item()
            months = 'MJJAS' if season == 'Summer' else 'NDJFM'
            title = f'{season} ({months}) · {surface.capitalize()} · n = {len(sample):,}'
            panels.append((grid[i, 2*j:2*j+2], data.sel(season=season, surface=surface),
                           title, sample, marker, i == 1, j == 0))
    if annual:
        title = f'Annual · All ridge events · n = {result.annual_event_count.item():,}'
        panels.append((grid[3 if split_colorbars else 2, 1:3], 100*result.annual_ridge_frequency, title, None, None, True, True))

    axes = []
    colorbars = {}
    for cell, field, title, sample, marker, labelbottom, labelleft in panels:
        ax = fig.add_subplot(cell, projection=projection)
        axes.append(ax)
        field = field.sortby('lat')
        values, lon = add_cyclic_point(field.values, coord=field.lon.values)
        ax.set_xlim(-180, 180)
        ax.set_ylim(0, 90)
        ax.set_xticks(np.arange(-180, 181, 60), crs=projection)
        ax.set_yticks([0, 30, 60, 90], crs=geo)
        ax.xaxis.set_major_formatter(LongitudeFormatter())
        ax.yaxis.set_major_formatter(LatitudeFormatter())
        ax.tick_params(labelsize=8, labelbottom=labelbottom, labelleft=labelleft)
        group = 'all' if sample is None else str(field.surface.item())
        panel_cmap = {'land': 'Greens', 'ocean': 'Blues', 'all': cmap}[group] if split_colorbars else cmap
        shaded = ax.contourf(lon, field.lat, values, levels=levels, cmap=panel_cmap, transform=geo)
        colorbars[group] = shaded
        ax.coastlines(resolution='110m', linewidth=.55, color='#b7b7b7' if frequency else 'black')
        if frequency:
            lines = ax.contour(lon, field.lat, values, levels=np.arange(contour_step, limit, contour_step),
                               colors='black', linewidths=.95, linestyles='solid', alpha=1, transform=geo, zorder=5)
            ax.clabel(lines, fmt='%g%%', fontsize=6, inline_spacing=2)
        ax.gridlines(xlocs=np.arange(-180, 180, 60), ylocs=[20, 40, 60, 80],
                     color='.45', linewidth=.4, alpha=.42)
        if sample is not None:
            ax.scatter(sample.peak_core_centroid_lon, sample.peak_core_centroid_lat,
                       s=15 if split_colorbars else 9, marker=marker, color='0.35' if split_colorbars else ('#1757a6' if frequency else '#38245e'),
                       edgecolors='none', linewidths=0,
                       alpha=.38 if split_colorbars else (.33 if frequency else .43), transform=geo, zorder=4)
        ax.set_title(title, fontsize=11)
    if split_colorbars:
        fig.canvas.draw()
        band = grid[2, :].get_position(fig)
        ticks = np.arange(0, limit+1, 10)
        for ax, group in zip(axes[2:4], ('land', 'ocean')):
            box = ax.get_position()
            cax = fig.add_axes([box.x0 + .14*box.width, band.y0 + .55*band.height,
                               .72*box.width, .016])
            bar = fig.colorbar(colorbars[group], cax=cax, orientation='horizontal', ticks=ticks)
            bar.ax.tick_params(labelsize=8)
            bar.set_label('Frequency (%)', fontsize=9)
        box = axes[-1].get_position()
        cax = fig.add_axes([box.x1 + .016, box.y0, .012, box.height])
        bar = fig.colorbar(colorbars['all'], cax=cax, orientation='vertical', ticks=ticks)
        bar.ax.tick_params(labelsize=8)
        bar.set_label('Frequency (%)', fontsize=9)
    else:
        fig.colorbar(shaded, ax=axes, orientation='horizontal', shrink=.72, pad=.025,
                     label='Ridge-day frequency (%)' if frequency else 'Peak-day T2m anomaly (K)')
    title = ('Northern Hemisphere ridge-day frequency and peak-day centers' if frequency
             else 'Northern Hemisphere ridge events and peak-day temperature')
    fig.suptitle(title, fontsize=15)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
