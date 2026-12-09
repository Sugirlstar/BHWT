"""Map NH ridge-day and associated heatwave-day frequencies on the native grid."""

import argparse
from pathlib import Path
import pickle

import cartopy.crs as ccrs
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from cartopy.util import add_cyclic_point
from netCDF4 import Dataset
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S1_peak_t2m_distribution import CONFIG, ROOT
import matplotlib.pyplot as plt

PERIODS = {'summer': (5, 6, 7, 8, 9), 'all': tuple(range(1, 13))}
TITLES = {'summer': 'Summer (MJJAS)', 'all': 'All year'}
RIDGE_CONTOUR_STEP = 5
CENTER_MARKERS = {'land': '^', 'ocean': 'o'}
STEM = 'NH_ridge_day_and_cooccurred_heatwave_frequency_overlap_gt10pct'


def draw(name, lat, lon, heatwave, ridge, events, limit, dest, blocking=False):
    geo = ccrs.PlateCarree()
    projection = ccrs.PlateCarree(central_longitude=180)
    fig, ax = plt.subplots(figsize=(11, 5.2), subplot_kw={'projection': projection}, layout='constrained')
    shading, x = add_cyclic_point(100*heatwave, coord=lon)
    contour, _ = add_cyclic_point(100*ridge, coord=lon)
    ax.set_xlim(-180, 180)
    ax.set_ylim(0, 90)
    ax.set_xticks(np.arange(-180, 181, 60), crs=projection)
    ax.set_yticks([0, 30, 60, 90], crs=geo)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    heatwave_levels = np.linspace(0, limit, 2*limit+1)
    ticks = np.arange(limit+1)
    image = ax.contourf(x, lat, shading, levels=heatwave_levels, cmap='YlOrRd', transform=geo)
    ridge_levels = np.arange(RIDGE_CONTOUR_STEP, contour.max(), RIDGE_CONTOUR_STEP)
    lines = ax.contour(x, lat, contour, levels=ridge_levels, colors='black', linewidths=.85,
                       transform=geo, zorder=5)
    ax.clabel(lines, fmt='%g%%', fontsize=8)
    ax.coastlines(resolution='110m', linewidth=.6, color='.55')
    ax.gridlines(xlocs=np.arange(-180, 180, 60), ylocs=[20, 40, 60, 80],
                 color='.45', linewidth=.4, alpha=.4)
    ridge_label = 'ridge blocking' if blocking else 'ridge'
    for surface, marker in CENTER_MARKERS.items():
        group = events.loc[events.surface.eq(surface)]
        ax.scatter(group.peak_core_centroid_lon, group.peak_core_centroid_lat,
                   s=14, marker=marker, color='#1757a6', alpha=.40,
                   linewidths=0, transform=geo, zorder=4,
                   label=f'{surface.capitalize()} ({len(group):,})')
    legend = ax.legend(loc='lower right', ncol=2, framealpha=.93, title='blocking ridge centers',
                       markerscale=2.5)
    for handle in legend.legend_handles:
        handle.set_alpha(.8)
    subtitle = f'Black contours: {ridge_label}-day frequency'
    ax.set_title(f'Northern Hemisphere · {TITLES[name]} · {len(events):,} {ridge_label} events\n{subtitle}')
    colorbar_label = ('Co-occurring heatwave-day frequency (%)' if blocking
                      else 'Co-occurring heatwave-day\nfrequency (%)')
    bar = fig.colorbar(image, ax=ax, location='bottom' if blocking else 'right',
                       shrink=.85 if blocking else .55, pad=.08 if blocking else .035,
                       ticks=ticks, spacing='proportional', format='%g', label=colorbar_label)
    bar.ax.tick_params(labelsize=12)
    axis = bar.ax.xaxis if blocking else bar.ax.yaxis
    axis.label.set_size(14)
    if not blocking:
        axis.labelpad = 10
        fig.get_layout_engine().set(w_pad=.17)
    fig.canvas.draw()
    labels = axis.get_ticklabels() + [axis.label]
    for label in labels:
        box = label.get_window_extent()
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
    np.testing.assert_array_equal(bar.get_ticks(), ticks)
    dimension = 0 if blocking else 1
    points = np.zeros((len(ticks), 2))
    points[:, dimension] = ticks
    positions = bar.ax.transData.transform(points)[:, dimension]
    np.testing.assert_allclose(np.diff(positions), np.diff(positions)[0])
    suffix = f'blocking_type1_{name}' if blocking else name
    prefix = 'SI' if blocking else 'Fig1'
    fig.savefig(dest/f'{prefix}_{STEM}_{suffix}.png', dpi=200, bbox_inches='tight', pad_inches=.15 if blocking else .25)
    plt.close(fig)


def load_blocking(directory, lat, lon, calendar, blocking_type, land_threshold):
    def read(field):
        with (directory/f'Blocking_{field}.pkl').open('rb') as handle:
            return pickle.load(handle)

    dates, masks, types = (read(field) for field in ('Total_date', 'Total_label', 'TypeI'))
    peak_date, peak_lat, peak_lon = (read(f'peaking_{key}') for key in ('date', 'lat', 'lon'))
    assert len(dates) == len(masks) == len(types) == len(peak_date) == len(peak_lat) == len(peak_lon)
    with xr.open_dataset(directory/f'LWA_{directory.name}.nc') as lwa:
        np.testing.assert_array_equal(lwa.time, calendar)
        np.testing.assert_array_equal(lwa.lon, lon)
        north_rows = pd.Index(lat).get_indexer(lwa.lat.sel(lat=slice(1.25, 90)).values)
    assert (north_rows >= 0).all()
    land_cfg = yaml.safe_load((ROOT/'config/datasets/jra3q_land_fraction.yaml').read_text())
    with xr.open_dataset(land_cfg['path']) as src:
        land = src[land_cfg['variable']].isel(time=0).sortby('lat')
        np.testing.assert_array_equal(land.lat, lat)
        np.testing.assert_array_equal(land.lon, lon)
        fraction = land.values.ravel()
    assert np.isfinite(fraction).all() and ((fraction >= 0) & (fraction <= 1)).all()
    bounds = np.clip(lat[:, None] + [-.625, .625], -90, 90)
    weights = np.repeat(np.diff(np.sin(np.deg2rad(bounds)), axis=1).ravel(), len(lon))
    by_date = {}
    records = []
    for i in np.flatnonzero(np.asarray(types) == blocking_type):
        peak = pd.Timestamp(peak_date[i])
        days = pd.DatetimeIndex(dates[i])
        assert days.isin(calendar).all() and days.is_unique and peak in days and len(days) == len(masks[i])
        for day, mask in zip(days, masks[i]):
            mask = np.asarray(mask)
            assert mask.shape == (len(north_rows), len(lon)) and ((mask == 0) | (mask == 1)).all()
            y, x = np.nonzero(mask)
            cells = north_rows[y]*len(lon) + x
            assert len(cells)
            by_date.setdefault(day, []).append((i, peak.month, cells))
            if day == peak:
                surface = 'land' if np.average(fraction[cells], weights=weights[cells]) >= land_threshold else 'ocean'
                records.append((i, peak, peak_lat[i], peak_lon[i], surface, days.min(), days.max()))
    events = pd.DataFrame(records, columns=['event_id', 'peak_date', 'peak_core_centroid_lat',
                                            'peak_core_centroid_lon', 'surface', 'start', 'end'])
    events = events.set_index('event_id', verify_integrity=True)
    assert np.isfinite(events[['peak_core_centroid_lat', 'peak_core_centroid_lon']]).all().all()
    assert events.peak_core_centroid_lat.isin(lat[north_rows]).all()
    assert events.peak_core_centroid_lon.isin(lon).all()
    return events, by_date



def blocking_milestone_centers(lwa_path, events, by_date, calendar, lat, lon):
    requests = events[['start', 'peak_date', 'end']].stack().droplevel(1)
    records = []
    with Dataset(lwa_path) as ds:
        field = ds['LWA']
        assert field.dimensions == ('time', 'lat', 'lon')
        np.testing.assert_array_equal(ds['lon'][:], lon)
        rows = pd.Index(ds['lat'][:]).get_indexer(lat)
        for day, group in requests.groupby(requests):
            wanted = set(group.index)
            daily_lwa = field[calendar.get_loc(day)]
            for event_id, _, cells in by_date[day]:
                if event_id not in wanted:
                    continue
                y, x = np.divmod(cells, len(lon))
                assert (rows[y] >= 0).all()
                samples = np.ma.filled(daily_lwa[rows[y], x], np.nan)
                invalid = np.count_nonzero(~np.isfinite(samples))
                if invalid:
                    raise ValueError(f'Blocking event {event_id} on {day.date()} has '
                                     f'{invalid} nonfinite LWA values in its footprint')
                # The tracker uses the first grid cell at the maximum LWA within the daily mask.
                position = np.argmax(samples)
                records.append((event_id, day, lon[x[position]], lat[y[position]]))
    expected = len(requests.reset_index().drop_duplicates())
    assert len(records) == expected
    return pd.DataFrame(records, columns=['event_id', 'date', 'core_centroid_lon', 'core_centroid_lat'])


def draw_timing(pairs, heatwaves, ridges, dest, blocking=False, surface=None):
    from scipy.stats import gaussian_kde

    table = pd.DataFrame(sorted(pairs), columns=['ridge_id', 'heatwave_id'])
    hw = heatwaves.set_index('event_id', verify_integrity=True)
    total = len(table)
    label_source = 'Type I ridge blocking' if blocking else 'ridge'
    filename_source = 'blocking_type1' if blocking else 'ridge'
    group_title = f' · {surface.capitalize()} blocking' if surface else ''
    suffix = f'_{surface}' if surface else ''
    panels = [('start', 'Onset', '#7776cf', 1, f'Heatwave starts after {label_source} onset')]
    if not blocking:
        panels.append(('peak_date', 'Peak', '#569b80', 1, 'Heatwave peaks after ridge peak'))
    panels.append(('end', 'Termination', '#efb04d', -1, f'Heatwave ends before {label_source} termination'))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5*len(panels), 4.7), layout='constrained')
    for ax, (field, title, color, sign, label) in zip(axes, panels):
        values = (hw.loc[table.heatwave_id, field].to_numpy()
                  - ridges.loc[table.ridge_id, field].to_numpy()) / np.timedelta64(1, 'D')
        assert np.isfinite(values).all()
        condition = sign*values > 0
        bins = np.arange(int(values.min())-.5, int(values.max())+1, 1)
        x = np.linspace(bins[0], bins[-1], 600)
        ax.hist(values, bins=bins, density=True, color=color, alpha=.62, edgecolor='white', linewidth=.55)
        ax.plot(x, gaussian_kde(values, bw_method='scott')(x), color='#9e2424', lw=2)
        ax.axvline(0, color='.2', linestyle='--', lw=1.25)
        count = np.count_nonzero(condition)
        ax.text(.98, .96, f'{label}\n{count:,} / {total:,} ({count/total:.1%})',
                transform=ax.transAxes, ha='right', va='top', fontsize=9,
                bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .92})
        ax.set(title=title, xlabel='Timing difference (days)', ylabel='Probability density (day⁻¹)',
               xlim=(bins[0], bins[-1]))
        print(title, 'range', values.min(), values.max(), 'count', count,
              'same day', np.count_nonzero(values == 0), flush=True)
    fig.suptitle(f'Heatwave minus {label_source} timing{group_title} · {total:,} unique event pairs\n'
                 'One-day bins · Red curves: Gaussian kernel density estimates (Scott bandwidth)')
    dest.mkdir(parents=True, exist_ok=True)
    path = dest/f'NH_cooccurred_heatwave_minus_{filename_source}_onset_termination_histogram{suffix}.png'
    fig.savefig(path, dpi=200, bbox_inches='tight', pad_inches=.15)
    plt.close(fig)
    print(f'{total:,} pairs; {table.heatwave_id.nunique():,} heatwaves; '
          f'{table.ridge_id.nunique():,} {label_source} events', flush=True)
    print(path, flush=True)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-directory', type=Path)
    parser.add_argument('--ridge-config', type=Path, help='Override the ridge catalogue configuration')
    parser.add_argument('--period', choices=PERIODS,
                        help='Select the figure period; for offsets, summer selects MJJAS reference-event peaks')
    parser.add_argument('--blocking-type1', action='store_true', help='Plot all NH Type 1 ridge blocking events')
    parser.add_argument('--timing', action='store_true', help='Plot onset and termination of matched NH event pairs')
    parser.add_argument('--ridge-centered-peak-scatter', action='store_true',
                        help='Plot heatwave peak centers relative to paired NH ridge peak centers')
    parser.add_argument('--ridge-centered-onset-termination-scatter', action='store_true',
                        help='Plot heatwave onset and termination centers relative to paired NH ridges')
    parser.add_argument('--ridge-centered-lifecycle-scatter', action='store_true',
                        help='Plot onset, peak, and termination offsets in one figure')
    parser.add_argument('--casecheck', action='store_true', help='Plot the lifecycles of ten random matched ridge pairs')
    parser.add_argument('--same-grid-composite', action='store_true', help='Map shared-grid timing relative to the heatwave peak center')
    parser.add_argument('--combined-grid-composite', action='store_true', help='Update and combine heatwave- and ridge-centered timing maps')
    parser.add_argument('--ridge-centered-grid-composite', action='store_true', help='Map local timing relative to ridge or blocking peak centers')
    parser.add_argument('--summer-pairs', action='store_true',
                        help='Require both event peaks to fall in Northern Hemisphere summer')
    parser.add_argument('--summer-heatwave-group-evolution', action='store_true',
                        help='Compare summer ridges with and without summer heatwave co-occurrence')
    parser.add_argument('--exclude-negative-drop', action='store_true')
    parser.add_argument('--figure-prefix', default='')
    parser.add_argument('--composite-colorbar-limit', type=float)
    parser.add_argument('--anticyclonic', action='store_true')
    parser.add_argument('--paper-layout', action='store_true')
    parser.add_argument('--export-summer-pairs', type=Path, help='Save the NH MJJAS matched event IDs as CSV')
    parser.add_argument('--export-mjjas-offset-pairs', type=Path,
                        help='Save matched event IDs and overlap statistics for the MJJAS ridge-offset figure')
    parser.add_argument('--summer-heatwave-group-budget', action='store_true')
    parser.add_argument('--budget-half-width', type=int, choices=(10, 15), default=15)
    args = parser.parse_args()
    lifecycle_scatter = args.ridge_centered_onset_termination_scatter or args.ridge_centered_lifecycle_scatter
    centered_scatter = args.ridge_centered_peak_scatter or lifecycle_scatter
    need_peak_centers = args.ridge_centered_peak_scatter or args.ridge_centered_lifecycle_scatter
    heatwave_groups = args.summer_heatwave_group_evolution or args.summer_heatwave_group_budget
    if args.paper_layout and not args.summer_heatwave_group_evolution:
        parser.error('--paper-layout requires --summer-heatwave-group-evolution')
    if args.anticyclonic and not args.summer_heatwave_group_evolution:
        parser.error('--anticyclonic requires --summer-heatwave-group-evolution')
    if args.composite_colorbar_limit is not None and (
            args.composite_colorbar_limit <= 0 or not args.ridge_centered_grid_composite):
        parser.error('--composite-colorbar-limit requires a positive limit and a ridge-centered composite')
    if args.figure_prefix and not args.summer_heatwave_group_evolution:
        parser.error('--figure-prefix requires --summer-heatwave-group-evolution')
    if args.exclude_negative_drop and not args.summer_heatwave_group_evolution:
        parser.error('--exclude-negative-drop requires --summer-heatwave-group-evolution')
    if args.ridge_config and args.blocking_type1:
        parser.error('--ridge-config is unavailable for the blocking catalogue')
    grid_mode = args.same_grid_composite or args.ridge_centered_grid_composite or args.combined_grid_composite
    if args.timing and not args.blocking_type1:
        parser.error('--timing requires --blocking-type1')
    if args.summer_pairs and (not args.ridge_centered_grid_composite or args.blocking_type1):
        parser.error('--summer-pairs requires the ridge-centered ridge composite')
    if args.ridge_centered_grid_composite and not (args.summer_pairs or args.blocking_type1):
        parser.error('--ridge-centered-grid-composite requires --summer-pairs or --blocking-type1')
    if args.blocking_type1 and (args.casecheck or args.same_grid_composite or args.combined_grid_composite
                               or heatwave_groups or args.ridge_centered_peak_scatter
                               or args.ridge_centered_onset_termination_scatter):
        parser.error('the selected mode requires the ridge catalog')
    if sum(map(bool, (args.timing, args.casecheck, args.same_grid_composite,
                      args.ridge_centered_grid_composite, args.combined_grid_composite,
                      args.summer_heatwave_group_evolution, args.summer_heatwave_group_budget,
                      args.export_summer_pairs, args.export_mjjas_offset_pairs, args.ridge_centered_peak_scatter,
                      args.ridge_centered_onset_termination_scatter, args.ridge_centered_lifecycle_scatter))) > 1:
        parser.error('choose one analysis mode')
    summer_pairs = args.summer_pairs or heatwave_groups or args.export_summer_pairs is not None
    export_offsets = args.export_mjjas_offset_pairs
    collect_pairs = args.timing or args.casecheck or grid_mode or summer_pairs or centered_scatter or export_offsets
    name = 'all' if args.blocking_type1 or centered_scatter else 'summer'
    if centered_scatter:
        name = args.period or name
    elif args.period is not None and args.period != name:
        parser.error(f'This event source produces only the {name} map')
    months = PERIODS[name]
    mjjas_offsets = centered_scatter and name == 'summer'
    cfg = yaml.safe_load((CONFIG/'AGUA_analysis_ridge_heatwave_frequency.yaml').read_text())
    rc = yaml.safe_load((args.ridge_config or CONFIG/cfg['ridge_config']).read_text())
    hc = yaml.safe_load((CONFIG/cfg['heatwave_config']).read_text())
    scope = rc['output']['directory']
    ridge = Path(rc['output']['root'])/scope
    hw_scope = hc['output']['directory']
    hw_dir = Path(hc['output']['data_root'])/hw_scope
    hw_stem = f"heatwave_{hw_scope}_{hc['output']['suffix']}"
    hw_columns = ['event_id', 'start', 'end'] if collect_pairs else ['event_id']
    date_columns = ['start', 'end'] if collect_pairs else []
    if summer_pairs:
        hw_columns.append('hemisphere')
    if args.casecheck or summer_pairs or need_peak_centers:
        hw_columns.append('peak_date')
        date_columns.append('peak_date')
    if args.casecheck or args.same_grid_composite or args.combined_grid_composite or need_peak_centers:
        hw_columns += ['peak_centroid_lat', 'peak_centroid_lon']
    hw_events = pd.read_csv(hw_dir/f'{hw_stem}.csv', usecols=hw_columns, parse_dates=date_columns)
    assert hw_events.event_id.is_unique and hw_events.event_id.gt(0).all()
    valid_ids = np.zeros(hw_events.event_id.max()+1, dtype=bool)
    valid_ids[hw_events.event_id] = True
    calendar = pd.date_range(rc['time']['start'], rc['time']['end'])
    if args.blocking_type1:
        spec = cfg['blocking']
        directory = Path(spec['directory'])
        with xr.open_dataset(hw_dir/f'{hw_stem}.nc') as hw:
            lat, lon = hw.lat.values, hw.lon.values
        events, by_date = load_blocking(directory, lat, lon, calendar, spec['type'], spec['land_fraction_minimum'])
    else:
        events = pd.read_csv(ridge/f'events_{scope}.csv', parse_dates=['peak_date', 'start', 'end'])
        events = events.loc[events.hemisphere.eq(cfg['region'])].set_index('event_id')
        assert events.index.is_unique
        assert np.isfinite(events[['peak_core_centroid_lat', 'peak_core_centroid_lon']]).all().all()
        daily = pd.read_csv(ridge/f'event_days_{scope}.csv', parse_dates=['date'],
                            usecols=['event_id', 'date', 'mask_observation'])
        daily = daily.loc[daily.event_id.isin(events.index)]
        assert daily.event_id.nunique() == len(events) and daily.date.isin(calendar).all()
        with xr.open_dataset(ridge/f'event_masks_{scope}.nc') as ds:
            lat, lon = ds.lat.values, ds.lon.values
            obs = daily.mask_observation.to_numpy()
            np.testing.assert_array_equal(ds.event_id.values[obs], daily.event_id)
            np.testing.assert_array_equal(ds.time.values[obs], daily.date)
            starts = ds.area_start.values
            ends = starts + ds.area_count.values
            pixels = ds.area_grid_index.values
        assert pixels.min() >= 0 and pixels.max() < len(lat)*len(lon)
        peak_month = daily.event_id.map(events.peak_date.dt.month).to_numpy()
        observations = daily.mask_observation.to_numpy()
        event_ids = daily.event_id.to_numpy()
        by_date = {
            day: [(event_ids[row], peak_month[row], np.unique(pixels[starts[observations[row]]:ends[observations[row]]]))
                  for row in rows]
            for day, rows in daily.groupby('date').indices.items()
        }
    size = len(lat)*len(lon)
    bounds = np.clip(lat[:, None] + [-.625, .625], -90, 90)
    weights = np.repeat(np.diff(np.sin(np.deg2rad(bounds)), axis=1).ravel(), len(lon))
    ridge_days = np.zeros(size, dtype=np.int32)
    heatwave_days = np.zeros(size, dtype=np.int32)
    matched = np.zeros_like(valid_ids)
    threshold = cfg['minimum_daily_overlap_fraction']
    pairs = set()
    overlap_stats = {}
    with xr.open_dataset(hw_dir/f'{hw_stem}.nc') as hw:
        np.testing.assert_array_equal(hw.time, calendar)
        np.testing.assert_array_equal(hw.lat, lat)
        np.testing.assert_array_equal(hw.lon, lon)
        assert hw.event_id.dims == ('time', 'lat', 'lon')
    with Dataset(hw_dir/f'{hw_stem}.nc') as hw:
        ids = hw['event_id']
        assert ids.dtype.kind in 'iu'
        for i, date in enumerate(calendar):
            entries = by_date.get(date)
            if entries is None:
                continue
            if not collect_pairs and date.month in months:
                selected = [mask for _, month, mask in entries if month in months]
                if selected:
                    ridge_days[np.unique(np.concatenate(selected))] += 1
            labels = ids[i].ravel()
            assert not np.ma.getmaskarray(labels).any()
            labels = np.asarray(labels)
            assert labels.min() >= 0 and labels.max() < len(valid_ids)
            assert valid_ids[labels[labels > 0]].all()
            area = np.bincount(labels, weights=weights)
            for event_id, month, mask in entries:
                if export_offsets and month not in PERIODS['summer']:
                    continue
                hits = labels[mask]
                use = hits > 0
                if not collect_pairs:
                    use &= ~matched[hits]
                if use.any():
                    overlap = np.bincount(hits[use], weights=weights[mask][use], minlength=len(area))
                    qualifies = overlap > threshold*area
                    matched[:len(area)] |= qualifies
                    if collect_pairs:
                        hits = np.flatnonzero(qualifies)
                        pairs.update((event_id, heatwave_id) for heatwave_id in hits)
                        if export_offsets:
                            for heatwave_id in hits:
                                key = (event_id, heatwave_id)
                                count, maximum = overlap_stats.get(key, (0, 0.))
                                overlap_stats[key] = (count+1, max(maximum, overlap[heatwave_id]/area[heatwave_id]))
        assert not matched[0] and matched.any()
        if collect_pairs:
            nh = scope.replace('JRA3Q_', 'JRA3Q_NH_', 1)
            assert len({heatwave_id for _, heatwave_id in pairs}) == matched.sum()
            if summer_pairs:
                summer = PERIODS['summer']
                summer_ridges = set(events.index[events.peak_date.dt.month.isin(summer)])
                summer_heatwaves = set(hw_events.loc[hw_events.hemisphere.eq('NH')
                                       & hw_events.peak_date.dt.month.isin(summer), 'event_id'])
                pairs = {(rid, hid) for rid, hid in pairs if rid in summer_ridges and hid in summer_heatwaves}
                print(f'{len(pairs):,} summer pairs · {len({hid for _, hid in pairs}):,} unique heatwaves', flush=True)
            if export_offsets:
                export_offsets.parent.mkdir(parents=True, exist_ok=True)
                partner = 'blocking_id' if args.blocking_type1 else 'ridge_id'
                records = [(rid, hid, *overlap_stats[rid, hid]) for rid, hid in sorted(pairs)]
                temporary = export_offsets.with_suffix('.tmp.csv')
                pd.DataFrame(records, columns=[partner, 'heatwave_id', 'overlap_days',
                                              'max_overlap_fraction']).to_csv(temporary, index=False)
                temporary.replace(export_offsets)
                print(f'{len(pairs):,} MJJAS peak pairs · {matched.sum():,} unique heatwaves · {export_offsets}', flush=True)
                return
            if args.export_summer_pairs:
                target = args.export_summer_pairs
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix('.tmp.csv')
                partner = 'blocking_id' if args.blocking_type1 else 'ridge_id'
                pd.DataFrame(sorted(pairs), columns=[partner, 'heatwave_id']).to_csv(temporary, index=False)
                temporary.replace(target)
                print(target, flush=True)
                return
            if args.summer_heatwave_group_budget:
                from S17_peak_lwa_budget import plot_heatwave_budget

                reference = yaml.safe_load((CONFIG/'AGUA_analysis_NH_peak_t2m.yaml').read_text())
                budget = yaml.safe_load((CONFIG/reference['peak_lwa_budget']['source_config']).read_text())['input']
                dest = args.output_directory or ROOT/'figs/AGUA_analysis'/nh
                plot_heatwave_budget(events.loc[sorted(summer_ridges)], dest, {rid for rid, _ in pairs}, budget,
                                     half_width=args.budget_half_width)
                return
            if args.summer_heatwave_group_evolution:
                from S54_summer_ridge_peak_box_timeseries import run

                run(ridge_end=True, heatwave_ridge_ids={rid for rid, _ in pairs},
                    exclude_negative_drop=args.exclude_negative_drop, ridge_config=args.ridge_config,
                    figure_prefix=args.figure_prefix, anticyclonic=args.anticyclonic, paper_layout=args.paper_layout)
                return
            dest = args.output_directory or ROOT/'figs/AGUA_analysis'/nh
            offset_dest = dest/'ridge_centered_heatwave_peak_offsets'
            if mjjas_offsets:
                references = set(events.index[events.peak_date.dt.month.isin(months)])
                pairs = {(rid, hid) for rid, hid in pairs if rid in references}
                assert pairs
                offset_dest = offset_dest/'MJJAS'
                print(f'{len(pairs):,} pairs with an MJJAS reference peak · '
                      f'{len({hid for _, hid in pairs}):,} unique heatwaves · '
                      f'{len({rid for rid, _ in pairs}):,} matched reference events', flush=True)
            if args.ridge_centered_peak_scatter:
                from S84_plot_cooccurred_heatwave_peak_offsets import plot_peak_offsets

                plot_peak_offsets(pairs, hw_events, events, offset_dest, mjjas=mjjas_offsets)
            elif lifecycle_scatter:
                from S84_plot_cooccurred_heatwave_peak_offsets import plot_lifecycle_offsets

                if args.blocking_type1:
                    matched_blocks = events.loc[sorted({event_id for event_id, _ in pairs})]
                    ridge_days = blocking_milestone_centers(
                        directory/f'LWA_{directory.name}.nc', matched_blocks, by_date, calendar, lat, lon)
                else:
                    ridge_days = pd.read_csv(ridge/f'event_days_{scope}.csv',
                                             usecols=['event_id', 'date', 'core_centroid_lon', 'core_centroid_lat'],
                                             parse_dates=['date'])
                plot_lifecycle_offsets(
                    pairs, hw_events, events, ridge_days, hw_dir/f'daily_objects_{hw_scope}.csv',
                    offset_dest, include_peak=args.ridge_centered_lifecycle_scatter,
                    blocking=args.blocking_type1, mjjas=mjjas_offsets)
            elif args.combined_grid_composite:
                from S53_plot_cooccurred_grid_timing import composite_grid_timing, draw_combined_composite

                heatwave = composite_grid_timing(pairs, hw_events, by_date, calendar, ids, lat, lon, dest)
                ridge = composite_grid_timing(pairs, hw_events, by_date, calendar, ids, lat, lon, dest,
                                              ridge_centers=events, draw=False)
                draw_combined_composite(heatwave, ridge, dest)
            elif grid_mode:
                from S53_plot_cooccurred_grid_timing import composite_grid_timing

                composite_grid_timing(pairs, hw_events, by_date, calendar, ids, lat, lon, dest,
                                      ridge_centers=events if args.ridge_centered_grid_composite else None,
                                      blocking=args.blocking_type1, summer=args.summer_pairs,
                                      colorbar_limit=args.composite_colorbar_limit)
            elif args.casecheck:
                from S51_plot_cooccurred_cases import plot_cases

                plot_cases(pairs, hw_events, events, ridge, hw_dir, scope, hw_scope, dest/'casecheck')
            else:
                draw_timing(pairs, hw_events, events, dest, blocking=True)
            return
        for i, date in enumerate(calendar):
            labels = ids[i].ravel()
            assert not np.ma.getmaskarray(labels).any()
            labels = np.asarray(labels)
            assert labels.min() >= 0 and labels.max() < len(valid_ids)
            assert valid_ids[labels[labels > 0]].all()
            if date.month in months:
                heatwave_days += matched[labels]

    north = lat >= 0
    denominator = int(calendar.month.isin(months).sum())
    assert (ridge_days <= denominator).all() and (heatwave_days <= denominator).all()
    heatwave = heatwave_days.reshape(len(lat), len(lon))[north]/denominator
    ridge_frequency = ridge_days.reshape(len(lat), len(lon))[north]/denominator
    limit = int(np.ceil(100*heatwave.max()))
    nh = scope.replace('JRA3Q_', 'JRA3Q_NH_', 1)
    dest = args.output_directory or ROOT/'figs/AGUA_analysis'/nh
    dest.mkdir(parents=True, exist_ok=True)
    print(f'Matched heatwave events: {matched.sum():,}', flush=True)
    selected = events.loc[events.peak_date.dt.month.isin(months)]
    if name == 'summer':
        from S2_ridge_frequency import FREQUENCY_STEM
        classifications = ridge.parent.parent/'AGUA_analysis'/nh/f'{FREQUENCY_STEM}_events.csv'
        labels = pd.read_csv(classifications, usecols=['event_id', 'surface', 'peak_date'],
                             parse_dates=['peak_date']).set_index('event_id', verify_integrity=True)
        labels = labels.reindex(selected.index)
        np.testing.assert_array_equal(labels.peak_date, selected.peak_date)
        assert labels.surface.isin(CENTER_MARKERS).all()
        selected = selected.assign(surface=labels.surface)
        print(selected.surface.value_counts().to_dict(), flush=True)
    draw(name, lat[north], lon, heatwave, ridge_frequency, selected, limit, dest, blocking=args.blocking_type1)
    print(name, len(selected), denominator, 'max HW / ridge (%)',
          round(100*heatwave.max(), 2), round(100*ridge_frequency.max(), 2), flush=True)


if __name__ == '__main__':
    main()
