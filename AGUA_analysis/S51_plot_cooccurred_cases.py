"""Daily T2m and Z500 anomaly maps for a reproducible sample of matched pairs."""

import cartopy.crs as ccrs
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S1_peak_t2m_distribution import CONFIG, ROOT

SAMPLE_SIZE = 10
SEED = 20261201
COLUMNS = 4
T2M_LEVELS = np.arange(-12, 13, 1)
Z500_LEVELS = np.r_[np.arange(-400, 0, 40), np.arange(40, 401, 40)]
COLORS = {'Ridge': '#263fa0', 'Heatwave': '#087057'}


def prepare(case, t2m, z500, ridge_daily, hw_daily):
    tracks = {
        'Ridge': ridge_daily.loc[ridge_daily.event_id.eq(case.ridge_id)].set_index('date').sort_index(),
        'Heatwave': hw_daily.loc[hw_daily.event_id.eq(case.heatwave_id)].set_index('date').sort_index(),
    }
    peaks = {}
    for name, track in tracks.items():
        event = case.ridge if name == 'Ridge' else case.hw
        np.testing.assert_array_equal(track.index, pd.date_range(event.start, event.end))
        assert np.isfinite(track[['lon', 'lat']]).all().all()
        peaks[name] = event.peak_date
        peak_lat = event.peak_core_centroid_lat if name == 'Ridge' else event.peak_centroid_lat
        peak_lon = event.peak_core_centroid_lon if name == 'Ridge' else event.peak_centroid_lon
        np.testing.assert_allclose(track.loc[event.peak_date, ['lat', 'lon']].to_numpy(dtype=float),
                                   [peak_lat, peak_lon], atol=1e-8)
    centers = pd.concat(tracks.values())
    central = float(np.rad2deg(np.angle(np.exp(1j*np.deg2rad(centers.lon)).mean())))
    for track in tracks.values():
        track['x'] = (track.lon-central+180) % 360 - 180
    x = pd.concat(tracks.values()).x
    west, east = max(-180, np.floor((x.min()-19)/5)*5), min(180, np.ceil((x.max()+19)/5)*5)
    south = max(-90, np.floor((centers.lat.min()-14)/5)*5)
    north = min(90, np.ceil((centers.lat.max()+14)/5)*5)
    relative = (t2m.lon.values-central+180) % 360 - 180
    order = np.argsort(relative)
    indices = order[(relative[order] >= west-1.25) & (relative[order] <= east+1.25)]
    fields = []
    for field in (t2m, z500):
        field = field.sel(time=case.dates, lat=slice(south, north)).isel(lon=indices)
        field = field.assign_coords(lon=relative[indices]).transpose('time', 'lat', 'lon').load()
        missing = np.count_nonzero(~np.isfinite(field.values))
        if missing:
            raise ValueError(f'Ridge {case.ridge_id} and heatwave {case.heatwave_id}: '
                             f'{field.name} has {missing} nonfinite plotted values')
        fields.append(field)
    return central, (west, east, south, north), tracks, peaks, fields


def draw(case, prepared, path):
    central, (west, east, south, north), tracks, peaks, (t2m, z500) = prepared
    projection = ccrs.PlateCarree(central_longitude=central)
    rows = int(np.ceil(len(case.dates)/COLUMNS))
    fig, axes = plt.subplots(rows, COLUMNS, figsize=(17, 2.85*rows+1.1), squeeze=False,
                             layout='constrained', subplot_kw={'projection': projection})
    for i, (ax, date) in enumerate(zip(axes.flat, case.dates)):
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        xticks = np.arange(np.ceil(west/30)*30, east+.01, 30)
        yticks = np.arange(np.ceil(south/15)*15, north+.01, 15)
        ax.set_xticks(xticks, crs=projection)
        ax.set_yticks(yticks, crs=projection)
        ax.xaxis.set_major_formatter(LongitudeFormatter())
        ax.yaxis.set_major_formatter(LatitudeFormatter())
        ax.tick_params(labelsize=7, labelleft=i % COLUMNS == 0)
        ax.gridlines(xlocs=np.arange(-180, 180, 30), ylocs=np.arange(-90, 91, 15),
                     color='.45', linewidth=.4, alpha=.3)
        image = ax.contourf(t2m.lon, t2m.lat, t2m.isel(time=i), levels=T2M_LEVELS,
                            cmap='RdBu_r', extend='both', transform=projection)
        heights = z500.isel(time=i)
        active = Z500_LEVELS[(Z500_LEVELS > heights.min().item()) & (Z500_LEVELS < heights.max().item())]
        if active.size:
            lines = ax.contour(z500.lon, z500.lat, heights, levels=active, colors='.22', linewidths=.65,
                               linestyles=['dashed' if v < 0 else 'solid' for v in active],
                               transform=projection)
            ax.clabel(lines, fmt='%g', fontsize=6, inline_spacing=2)
        ax.coastlines(resolution='110m', linewidth=.6, color='.36')
        labels = []
        for name, track in tracks.items():
            color = COLORS[name]
            ax.plot(track.x, track.lat, color=color, alpha=.50, lw=1.2, zorder=6, transform=projection)
            peak = track.loc[peaks[name]]
            ax.scatter(peak.x, peak.lat, s=63, marker='*', facecolors=color if date == peaks[name] else 'white',
                       edgecolors=color, linewidths=.8, zorder=8, transform=projection)
            if date in track.index and date != peaks[name]:
                center = track.loc[date]
                ax.scatter(center.x, center.lat, s=28, color=color, edgecolors='white',
                           linewidths=.65, zorder=7, transform=projection)
            if date == peaks[name]:
                labels.append(f'{name} peak')
        suffix = '  ·  ' + ' / '.join(labels) if labels else ''
        ax.set_title(f'{date:%Y-%m-%d}{suffix}', fontsize=10)
    for ax in axes.flat[len(case.dates):]:
        ax.remove()
    handles = [Line2D([0], [0], ls='-', marker='o', color=color, label=f'{name} track / daily center')
               for name, color in COLORS.items()]
    handles.append(Line2D([0], [0], ls='none', marker='*', markerfacecolor='white',
                          color='.25', markersize=10, label='Peak-day centers (filled on peak date)'))
    fig.legend(handles=handles, loc='outside lower center', ncols=3, frameon=False)
    fig.colorbar(image, ax=list(axes.flat[:len(case.dates)]), orientation='horizontal',
                 shrink=.58, pad=.03, label='T2m anomaly (K)', ticks=np.arange(-12, 13, 4))
    fig.suptitle(f'Case {case.rank:02d} · Ridge {case.ridge_id} × heatwave {case.heatwave_id}\n'
                 'Z500 anomaly contours every 40 m · negative dashed, positive solid', fontsize=14)
    fig.savefig(path, dpi=170, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)


def plot_cases(pairs, heatwaves, ridges, ridge_dir, hw_dir, scope, hw_scope, dest):
    from types import SimpleNamespace

    sources = yaml.safe_load((CONFIG/'hotcoldRidge.yaml').read_text())['input']
    with xr.open_dataset(sources['t2m_anomaly']) as tsrc, xr.open_dataset(sources['z500_anomaly']) as zsrc:
        t2m = tsrc.t2m_anomaly.sortby('lat')
        z500 = zsrc.Z_anomaly.sel(pressure_level=500).sortby('lat')
        assert t2m.units == 'K' and z500.units == 'm'
        for coord in ('lat', 'lon'):
            np.testing.assert_array_equal(t2m[coord], z500[coord])
        common = pd.DatetimeIndex(t2m.time.values).intersection(pd.DatetimeIndex(z500.time.values))
        heatwaves = heatwaves.set_index('event_id', verify_integrity=True)
        eligible = []
        for rid, hid in sorted(pairs):
            r, h = ridges.loc[rid], heatwaves.loc[hid]
            dates = pd.date_range(min(r.start, h.start)-pd.Timedelta(days=1),
                                  max(r.end, h.end)+pd.Timedelta(days=1))
            if dates.isin(common).all():
                eligible.append(SimpleNamespace(ridge_id=rid, heatwave_id=hid, ridge=r, hw=h, dates=dates))
        indices = np.random.default_rng(SEED).choice(len(eligible), SAMPLE_SIZE, replace=False)
        cases = [eligible[i] for i in indices]
        ridge_daily = pd.read_csv(ridge_dir/f'event_days_{scope}.csv',
                                  usecols=['event_id', 'date', 'core_centroid_lat', 'core_centroid_lon'],
                                  parse_dates=['date']).rename(columns={'core_centroid_lat': 'lat',
                                                                        'core_centroid_lon': 'lon'})
        hw_daily = pd.concat([
            chunk.loc[chunk.event_id.isin({case.heatwave_id for case in cases})]
            for chunk in pd.read_csv(hw_dir/f'daily_objects_{hw_scope}.csv', chunksize=200_000,
                                     usecols=['event_id', 'date', 'centroid_lat', 'centroid_lon'],
                                     parse_dates=['date'])
        ], ignore_index=True).rename(columns={'centroid_lat': 'lat', 'centroid_lon': 'lon'})
        print(f'{len(eligible):,}/{len(pairs):,} pairs have full context; random seed {SEED}', flush=True)
        prepared = [prepare(case, t2m, z500, ridge_daily, hw_daily) for case in cases]
        dest.mkdir(parents=True, exist_ok=True)
        for rank, (case, data) in enumerate(zip(cases, prepared), 1):
            case.rank = rank
            path = dest/f'case_{rank:02d}_ridge{case.ridge_id}_hw{case.heatwave_id}.png'
            draw(case, data, path)
            print(path.name, len(case.dates), case.dates[0].date(), case.dates[-1].date(), flush=True)
        print(dest, flush=True)
