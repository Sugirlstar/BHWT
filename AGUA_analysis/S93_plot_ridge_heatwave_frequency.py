"""Plot NH MJJAS day frequencies for watershed ridges or Type I blocking and heatwaves."""

import argparse
from pathlib import Path

import cartopy.crs as ccrs
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from cartopy.util import add_cyclic_point
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S1_peak_t2m_distribution import CONFIG, ROOT
from S50_ridge_heatwave_frequency import PERIODS, load_blocking

RIDGE_CONFIG = 'Ridgecentered_global_1980_2025_z100_area500000_watershed.yaml'
PAIR_STEM = 'NH_MJJAS_ridge_heatwave_pairs_z100_area500000_watershed.csv'
PAIR_DIRECTORY = 'JRA3Q_NH_19800401_20251031_daily_N240_AprOct'
FIGURE_NAME = 'Fig1_NH_MJJAS_ridge_heatwave_day_frequency.png'
BLOCKING_PAIR_STEM = 'NH_MJJAS_blocking_type1_heatwave_pairs.csv'
BLOCKING_FIGURE_NAME = 'Fig1_NH_MJJAS_blocking_type1_heatwave_day_frequency.png'
DPI = 300
FIGSIZE = (11.5, 7.1)
CENTRAL_LONGITUDE = 180
LATITUDE_LIMITS = (0, 90)
LATITUDE_TICKS = np.arange(0, 91, 30)
PANEL_STYLES = (
    ('Ridges', 'ridge', 'Blues', 5, (1, 2, 4, 8, 12, 16, 20)),
    ('Heatwaves', 'heatwave', 'YlOrRd', 2, (0.5, 1, 2, 3, 4, 5)),
)

BLOCKING_STYLES = (
    ('Type I blocking', 'blocking', 'Blues', 2, (0.5, 1, 2, 3, 4, 6, 8)),
    ('Heatwaves', 'heatwave', 'YlOrRd', 2, (0.25, 0.5, 1, 1.5, 2, 3, 4)),
)


def read_catalogue(path):
    events = pd.read_csv(path, usecols=['event_id', 'hemisphere', 'peak_date'], parse_dates=['peak_date'])
    assert events.event_id.gt(0).all() and events.peak_date.notna().all(), path
    return events.set_index('event_id', verify_integrity=True)


def summer_ids(events):
    return events.index[events.hemisphere.eq('NH') & events.peak_date.dt.month.isin(PERIODS['summer'])]


def ridge_counts(directory, scope, summer, eligible, paired):
    daily = pd.read_csv(directory/f'event_days_{scope}.csv', parse_dates=['date'],
                        usecols=['event_id', 'date', 'mask_observation'])
    daily = daily.loc[daily.event_id.isin(eligible)]
    assert daily.date.notna().all() and daily.event_id.nunique() == len(eligible)
    assert not daily.duplicated(['event_id', 'date']).any()
    daily = daily.loc[daily.date.isin(summer)]
    assert daily.event_id.nunique() == len(eligible)
    with xr.open_dataset(directory/f'event_masks_{scope}.nc') as masks:
        lat, lon = masks.lat.values, masks.lon.values
        starts = masks.area_start.values
        ends = starts + masks.area_count.values
        cells = masks.area_grid_index.values
        obs = daily.mask_observation.to_numpy()
        assert obs.min() >= 0 and obs.max() < len(starts)
        np.testing.assert_array_equal(masks.time.values[obs], daily.date)
        np.testing.assert_array_equal(masks.event_id.values[obs], daily.event_id)
    assert cells.min() >= 0 and cells.max() < len(lat)*len(lon)
    assert ((starts[obs] >= 0) & (starts[obs] < ends[obs]) & (ends[obs] <= len(cells))).all()
    daily_masks = ([(eid, cells[starts[i]:ends[i]])
                    for eid, i in zip(day.event_id, day.mask_observation, strict=True)]
                   for _, day in daily.groupby('date', sort=False))
    return lat, lon, mask_counts(daily_masks, lat, lon, paired)


def mask_counts(daily_masks, lat, lon, paired):
    paired = set(paired)
    counts = np.zeros((2, len(lat)*len(lon)), dtype=np.int32)
    for day in daily_masks:
        if not day:
            continue
        counts[0, np.unique(np.concatenate([cells for _, cells in day]))] += 1
        matched_masks = [cells for event_id, cells in day if event_id in paired]
        if matched_masks:
            counts[1, np.unique(np.concatenate(matched_masks))] += 1
    return counts.reshape(2, len(lat), len(lon))


def heatwave_counts(path, events, calendar, summer, lat, lon, eligible, paired):
    with xr.open_dataset(path) as source:
        np.testing.assert_array_equal(source.time, calendar)
        np.testing.assert_array_equal(source.lat, lat)
        np.testing.assert_array_equal(source.lon, lon)
        assert source.event_id.dims == ('time', 'lat', 'lon')
    known = np.zeros(events.index.max()+1, dtype=bool)
    known[0] = True
    known[events.index] = True
    membership = np.zeros((2, len(known)), dtype=bool)
    membership[0, eligible] = True
    membership[1, paired] = True
    counts = np.zeros((2, len(lat), len(lon)), dtype=np.int32)
    seen = np.zeros_like(known)
    with Dataset(path) as source:
        field = source['event_id']
        assert field.dtype.kind in 'iu'
        for i in calendar.get_indexer(summer):
            day = field[i]
            missing = np.ma.count_masked(day)
            if missing:
                raise ValueError(f'{calendar[i].date()}: {missing:,} masked heatwave-label cells')
            day = np.asarray(day)
            assert day.min() >= 0 and day.max() < len(known) and known[day].all(), calendar[i]
            seen[day] = True
            counts += membership[:, day]
    assert seen[eligible].all()
    return counts


def plot(lat, lon, fields, years, denominator, output, styles, *, hemisphere='NH'):
    geo = ccrs.PlateCarree()
    projection = ccrs.PlateCarree(central_longitude=CENTRAL_LONGITUDE)
    fig, axes = plt.subplots(2, 1, figsize=FIGSIZE, layout='constrained',
                             subplot_kw={'projection': projection})
    region, season = ('Southern', 'November–March') if hemisphere == 'SH' else ('Northern', 'May–September')
    latitude_limits = (-90, 0) if hemisphere == 'SH' else LATITUDE_LIMITS
    latitude_ticks = np.arange(*latitude_limits, 30).tolist() + [latitude_limits[1]]
    fig.suptitle(f'{region} Hemisphere summer event frequency · {years}\n'
                 f'{season} · {denominator:,} days', fontsize=15, fontweight='semibold')
    for i, (ax, (all_events, paired), (title, event, cmap, step, levels)) in enumerate(
            zip(axes, fields, styles, strict=True)):
        shade, x = add_cyclic_point(all_events, coord=lon)
        contour, _ = add_cyclic_point(paired, coord=lon)
        top = step*max(1, int(np.ceil(shade.max()/step)))
        ticks = np.arange(0, top+step, step)
        image = ax.contourf(x, lat, shade, levels=np.arange(0, top+step/4, step/4),
                            cmap=cmap, transform=geo)
        active_levels = [value for value in levels if contour.min() < value < contour.max()]
        assert active_levels
        lines = ax.contour(x, lat, contour, levels=active_levels,
                           colors='#202124', linewidths=.8, transform=geo, zorder=5)
        ax.clabel(lines, fmt='%g%%', fontsize=10, inline_spacing=3)
        ax.set_xlim(-180, 180)
        ax.set_ylim(*latitude_limits)
        ax.set_xticks(np.arange(-180, 181, 60), crs=projection)
        ax.set_yticks(latitude_ticks, crs=geo)
        ax.xaxis.set_major_formatter(LongitudeFormatter())
        ax.yaxis.set_major_formatter(LatitudeFormatter())
        ax.tick_params(labelsize=9, length=3)
        ax.gridlines(xlocs=np.arange(-180, 180, 60), ylocs=latitude_ticks[1:-1],
                     color='.45', linewidth=.45, alpha=.45, linestyle=':')
        ax.coastlines(resolution='110m', color='.42', linewidth=.55)
        ax.set_title(f'({chr(97+i)}) {title}', loc='left', fontweight='semibold', fontsize=12)
        colorbar = fig.colorbar(image, ax=ax, location='right', shrink=.83, aspect=15,
                                pad=.025, ticks=ticks)
        colorbar.set_label(f'All {event} days (%)', fontsize=13)
        colorbar.ax.tick_params(labelsize=12)
    temporary = output.with_suffix('.tmp.png')
    fig.savefig(temporary, dpi=DPI, facecolor='white')
    temporary.replace(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--blocking-type1', action='store_true')
    args = parser.parse_args()
    spec = yaml.safe_load((CONFIG/'AGUA_analysis_ridge_heatwave_frequency.yaml').read_text())
    rc = yaml.safe_load((CONFIG/RIDGE_CONFIG).read_text())
    hc = yaml.safe_load((CONFIG/spec['heatwave_config']).read_text())['output']
    scope = rc['output']['directory']
    ridge_root = Path(rc['output']['root'])
    ridge = ridge_root/scope
    hw_scope = hc['directory']
    hw_file = Path(hc['data_root'])/hw_scope/f"heatwave_{hw_scope}_{hc['suffix']}.nc"
    calendar = pd.date_range(rc['time']['start'], rc['time']['end'])
    summer = calendar[calendar.month.isin(PERIODS['summer'])]
    # S50 --export-summer-pairs requires both peaks in NH MJJAS and >10% daily heatwave overlap.
    pair_directory = ridge_root.parent/'AGUA_analysis'/PAIR_DIRECTORY
    pair_stem = BLOCKING_PAIR_STEM if args.blocking_type1 else PAIR_STEM
    pairs = pd.read_csv(pair_directory/pair_stem)
    id_field = 'blocking_id' if args.blocking_type1 else 'ridge_id'
    assert len(pairs) and not pairs.duplicated([id_field, 'heatwave_id']).any()
    paired_circulation, paired_heatwaves = pairs[id_field].unique(), pairs.heatwave_id.unique()
    heatwave_events = read_catalogue(hw_file.with_suffix('.csv'))
    heatwaves = summer_ids(heatwave_events)
    assert pd.Index(paired_heatwaves).isin(heatwaves).all()

    if args.blocking_type1:
        with xr.open_dataset(hw_file) as source:
            lat, lon = source.lat.values, source.lon.values
        blocking = spec['blocking']
        events, by_date = load_blocking(Path(blocking['directory']), lat, lon, calendar,
                                        blocking['type'], blocking['land_fraction_minimum'])
        circulation_ids = events.index[events.peak_date.dt.month.isin(PERIODS['summer'])]
        assert pd.Index(paired_circulation).isin(circulation_ids).all()
        daily_masks = ([(event_id, cells) for event_id, month, cells in by_date.get(day, [])
                        if month in PERIODS['summer']] for day in summer)
        circulation_days = mask_counts(daily_masks, lat, lon, paired_circulation)
    else:
        circulation_ids = summer_ids(read_catalogue(ridge/f'events_{scope}.csv'))
        assert pd.Index(paired_circulation).isin(circulation_ids).all()
        lat, lon, circulation_days = ridge_counts(ridge, scope, summer, circulation_ids, paired_circulation)
    heatwave_days = heatwave_counts(hw_file, heatwave_events, calendar, summer, lat, lon,
                                   heatwaves, paired_heatwaves)
    north = lat >= 0
    denominator = len(summer)
    for name, counts, all_ids, paired_ids in (
            (id_field.removesuffix('_id'), circulation_days, circulation_ids, paired_circulation),
            ('heatwave', heatwave_days, heatwaves, paired_heatwaves)):
        assert (counts[1] <= counts[0]).all() and (counts[0] <= denominator).all()
        maxima = 100*counts[:, north].max(axis=(1, 2))/denominator
        print(f'{name}: {len(all_ids):,} events, {len(paired_ids):,} paired, '
              f'maximum all/paired frequency {maxima[0]:.2f}% / {maxima[1]:.2f}%', flush=True)
    nh_scope = scope.replace('JRA3Q_', 'JRA3Q_NH_', 1)
    figure_name = BLOCKING_FIGURE_NAME if args.blocking_type1 else FIGURE_NAME
    styles = BLOCKING_STYLES if args.blocking_type1 else PANEL_STYLES
    output = ROOT/'figs/AGUA_analysis'/nh_scope/'displacement'/figure_name
    plot(lat[north], lon, 100*np.stack([circulation_days, heatwave_days])[:, :, north]/denominator,
         f'{calendar[0].year}–{calendar[-1].year}', denominator, output, styles)
    print(f'{denominator:,} summer days, {len(pairs):,} unique pairs\n{output}', flush=True)


if __name__ == '__main__':
    main()
