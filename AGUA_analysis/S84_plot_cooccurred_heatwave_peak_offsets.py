"""Compare heatwave and ridge centers at their respective lifecycle milestones."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

HALF_WIDTH = 30
TICK_STEP = 10
MAX_LAG = 7
DENSITY_GRID_STEP = .5
DENSITY_SIGMA = 2
ZOOM_DENSITY_SIGMA = 2.75
DENSITY_MASS = (.90, .75, .50)
QUADRANTS = [
    ('NW', -1, 1, .03, .95, 'left', 'top'),
    ('NE', 1, 1, .97, .95, 'right', 'top'),
    ('SW', -1, -1, .03, .05, 'left', 'bottom'),
    ('SE', 1, -1, .97, .05, 'right', 'bottom'),
]
DPI = 240


def density_contours(longitude, latitude, lon_limit, lat_limit, sigma):
    padding = 4 * sigma
    x_limit = lon_limit + padding
    y_limit = lat_limit + padding
    x_edges = np.arange(-x_limit, x_limit + DENSITY_GRID_STEP, DENSITY_GRID_STEP)
    y_edges = np.arange(-y_limit, y_limit + DENSITY_GRID_STEP, DENSITY_GRID_STEP)
    counts, _, _ = np.histogram2d(latitude, longitude, bins=(y_edges, x_edges))
    assert counts.sum() == len(longitude)
    density = gaussian_filter(counts, sigma / DENSITY_GRID_STEP, mode='constant')
    # Select the highest-density cells until the requested fraction of mass is reached.
    ranked = np.sort(density.ravel())[::-1]
    cumulative = ranked.cumsum() / ranked.sum()
    levels = ranked[np.searchsorted(cumulative, DENSITY_MASS)]
    return x_edges[:-1] + DENSITY_GRID_STEP / 2, y_edges[:-1] + DENSITY_GRID_STEP / 2, density, levels


def plot_lag_pdf(fig, ax, lags, ticks, scale, milestone='peak', reference='ridge'):
    density, _ = np.histogram(lags, bins=scale.norm.boundaries)
    below = np.count_nonzero(lags < ticks[0])
    above = np.count_nonzero(lags > ticks[-1])
    assert density.sum() + below + above == len(lags)
    # Each bin is one day wide; normalize by every pair in the map.
    ax.bar(ticks, density / len(lags), width=.84, color=scale.to_rgba(ticks),
           edgecolor='.35', linewidth=.55)
    mean = lags.mean()
    ax.axvline(mean, color='#283439', linestyle='--', linewidth=1.3)
    ax.annotate(f'mean={mean:+.2f}d', xy=(mean, .94), xycoords=ax.get_xaxis_transform(),
                xytext=(5, 0), textcoords='offset points', ha='left', va='top',
                color='#283439', fontsize=9)
    ax.set(xlim=tuple(scale.norm.boundaries[[0, -1]]), ylim=(0, 1.25 * density.max() / len(lags)),
           xticks=ticks, xlabel=f'Heatwave {milestone} day − {reference} {milestone} day (days)', ylabel='PDF (per day)')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='.90', linewidth=.65)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(labelsize=9)
    ax.text(.02, .94, f'< −{MAX_LAG} d  {below / len(lags):.1%}', transform=ax.transAxes,
            color=scale.cmap.get_under(), ha='left', va='top', fontsize=9)
    ax.text(.98, .94, f'> +{MAX_LAG} d  {above / len(lags):.1%}', transform=ax.transAxes,
            color=scale.cmap.get_over(), ha='right', va='top', fontsize=9)

    # Extend the colorbar arrows past the PDF while keeping the daily bins aligned.
    extension = .05
    color_ax = ax.inset_axes([-extension, 1.12, 1 + 2 * extension, .23])
    bar = fig.colorbar(scale, cax=color_ax, orientation='horizontal', ticks=[],
                       extend='both', extendfrac=extension)
    bar.ax.minorticks_off()
    print(f'Lag PDF: mean {mean:+.3f} d · '
          f'{below:,} pairs below −{MAX_LAG} d, {above:,} above +{MAX_LAG} d', flush=True)


def lag_color_scale():
    lag_ticks = np.arange(-MAX_LAG, MAX_LAG + 1)
    base_cmap = plt.get_cmap('RdBu_r')
    cmap = ListedColormap(base_cmap(np.linspace(.09, .91, len(lag_ticks))))
    cmap.set_under(base_cmap(0.0))
    cmap.set_over(base_cmap(1.0))
    norm = BoundaryNorm(np.arange(-MAX_LAG - .5, MAX_LAG + 1.5), cmap.N)
    return lag_ticks, plt.cm.ScalarMappable(norm=norm, cmap=cmap)


def draw_offset_map(ax, offsets, in_view, scale, bounds, smoothed, show_mean):
    longitude, latitude, days = offsets
    xlim, ylim = bounds
    x, y, density, levels = smoothed
    visible = np.count_nonzero(in_view)
    on_axis = np.count_nonzero(in_view & ((longitude == 0) | (latitude == 0)))
    quadrant_counts = {}
    ax.set_axisbelow(True)
    ax.grid(color='.91', linewidth=.7)
    ax.axhline(0, color='.55', linewidth=.8, linestyle='--')
    ax.axvline(0, color='.55', linewidth=.8, linestyle='--')
    ax.scatter(longitude[in_view], latitude[in_view], c=days[in_view], s=11, cmap=scale.cmap, norm=scale.norm,
               alpha=.78, edgecolors='.35', linewidths=.14)
    x_in = abs(x) <= xlim + DENSITY_GRID_STEP
    y_in = abs(y) <= ylim + DENSITY_GRID_STEP
    contours = ax.contour(x[x_in], y[y_in], density[np.ix_(y_in, x_in)], levels=levels,
                          colors='#283439', linewidths=(.85, 1., 1.15), zorder=3)
    labels = ax.clabel(contours, fmt=dict(zip(levels, [f'{mass:.0%}' for mass in DENSITY_MASS])),
                       inline=True, fontsize=8)
    for label in labels:
        label.set_path_effects([patheffects.withStroke(linewidth=2.4, foreground='white')])
    ax.plot(0, 0, marker='+', linestyle='none', markersize=11, markeredgewidth=1.7,
            color='black', zorder=4)
    for name, lon_sign, lat_sign, xpos, ypos, ha, va in QUADRANTS:
        quadrant = in_view & (lon_sign * longitude > 0) & (lat_sign * latitude > 0)
        quadrant_counts[name] = np.count_nonzero(quadrant)
        percentage = quadrant_counts[name] / visible
        ax.text(xpos, ypos, f'{name}  {percentage:.1%}', transform=ax.transAxes,
                ha=ha, va=va, fontsize=9, fontweight='semibold', zorder=5,
                bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .88, 'pad': 2})
    assert sum(quadrant_counts.values()) + on_axis == visible
    if show_mean:
        mean_lon, mean_lat = longitude.mean(), latitude.mean()
        ax.plot(mean_lon, mean_lat, marker='x', linestyle='none', markersize=12,
                markeredgewidth=2.3, color='#c3132e', zorder=6,
                path_effects=[patheffects.withStroke(linewidth=4, foreground='white')])
        print(f'All-pair mean longitude {mean_lon:+.3f}°, latitude {mean_lat:+.3f}°', flush=True)
    return quadrant_counts, on_axis


def label_offsets(ax, bounds, lon_step, reference='ridge'):
    xlim, ylim = bounds
    ax.set(xlim=(-xlim, xlim), ylim=(-ylim, ylim), aspect='equal',
           xlabel=f'Heatwave longitude relative to {reference} (°)',
           ylabel=f'Heatwave latitude relative to {reference} (°)')
    ax.xaxis.set_major_locator(MultipleLocator(lon_step))
    ax.yaxis.set_major_locator(MultipleLocator(TICK_STEP))


def report_quadrants(quadrant_counts, on_axis, visible):
    print('Quadrants:', ', '.join(f'{name} {n:,} ({n / visible:.1%})'
                                  for name, n in quadrant_counts.items()),
          f'· {on_axis:,} on axes · {visible:,} in view', flush=True)


def plot_peak_offsets(pairs, heatwaves, ridges, destination, mjjas=False):
    pair_ids = pd.DataFrame(sorted(pairs), columns=['ridge_id', 'heatwave_id'])
    ridge = ridges.loc[pair_ids.ridge_id]
    heatwave = heatwaves.set_index('event_id', verify_integrity=True).loc[pair_ids.heatwave_id]
    ridge_dates = ridge.peak_date.to_numpy()
    heatwave_dates = heatwave.peak_date.to_numpy()
    longitude = (heatwave.peak_centroid_lon.to_numpy() - ridge.peak_core_centroid_lon.to_numpy()
                 + 180) % 360 - 180
    latitude = heatwave.peak_centroid_lat.to_numpy() - ridge.peak_core_centroid_lat.to_numpy()
    days = (heatwave_dates - ridge_dates) / np.timedelta64(1, 'D')
    for label, values in [('longitude offsets', longitude), ('latitude offsets', latitude), ('peak lags', days)]:
        invalid = ~np.isfinite(values)
        if invalid.any():
            raise ValueError(f'{invalid.sum():,} of {len(pair_ids):,} pairs have nonfinite {label}')
    if (days != np.floor(days)).any():
        raise ValueError('Peak dates must differ by whole days')

    inside = (abs(longitude) <= HALF_WIDTH) & (abs(latitude) <= HALF_WIDTH)
    count = np.count_nonzero(inside)
    lag_ticks, scale = lag_color_scale()
    destination.mkdir(parents=True, exist_ok=True)
    full_lon = max(HALF_WIDTH, 30 * int(np.ceil(abs(longitude).max() / 30)))
    full_lat = max(HALF_WIDTH, TICK_STEP * int(np.ceil(abs(latitude).max() / TICK_STEP)))
    views = [(HALF_WIDTH, HALF_WIDTH, TICK_STEP, (7.2, 8), inside, 'lonpm30_latpm30')]
    if count < len(pair_ids):
        views.append((full_lon, full_lat, 30, (10, 4.7), np.ones_like(inside), 'full_extent'))

    for xlim, ylim, lon_step, figsize, in_view, suffix in views:
        visible = np.count_nonzero(in_view)
        is_zoom = suffix == 'lonpm30_latpm30'
        sigma = ZOOM_DENSITY_SIGMA if is_zoom else DENSITY_SIGMA
        x, y, density, levels = density_contours(longitude, latitude, full_lon, full_lat, sigma)
        if is_zoom:
            fig, (ax, lag_ax) = plt.subplots(2, 1, figsize=figsize, layout='constrained',
                                            gridspec_kw={'height_ratios': [5.9, 1]})
        else:
            fig, ax = plt.subplots(figsize=figsize, layout='constrained')
        quadrant_counts, on_axis = draw_offset_map(
            ax, (longitude, latitude, days), in_view, scale, (xlim, ylim), (x, y, density, levels), is_zoom)
        marker_note = 'Ridge peak at + · Red × all-pair mean' if is_zoom else 'Ridge peak at +'
        coverage = f'{visible:,} of {len(pair_ids):,}' if visible < len(pair_ids) else f'{visible:,}'
        axis_note = f' · {on_axis:,} on axes' if on_axis else ''
        label_offsets(ax, (xlim, ylim), lon_step)
        ax.set_title('Heatwave peak centers relative to paired ridge peaks', fontsize=13, loc='left', pad=31)
        period = 'MJJAS ridge peaks' if mjjas else 'All seasons'
        ax.text(0, 1.015, f'{coverage} NH pairs in view{axis_note} · {period}\n'
                f'Contours show enclosed probability for all pairs · {marker_note}',
                transform=ax.transAxes, va='bottom', fontsize=8.9)

        if is_zoom:
            plot_lag_pdf(fig, lag_ax, days[in_view], lag_ticks, scale)
        else:
            fig.colorbar(scale, ax=ax, location='bottom', pad=.08, shrink=.90, aspect=38,
                         ticks=lag_ticks, extend='both',
                         label='Heatwave peak day − ridge peak day (days)')

        path = destination / f'NH_cooccurred_heatwave_peak_offsets_{suffix}.png'
        fig.savefig(path, dpi=DPI)
        plt.close(fig)
        print(path, flush=True)
        report_quadrants(quadrant_counts, on_axis, visible)

    print(f'{len(pair_ids):,} pairs · {pair_ids.heatwave_id.nunique():,} unique heatwaves · '
          f'{pair_ids.ridge_id.nunique():,} unique ridges')
    print(f'{count:,} within ±{HALF_WIDTH}° · {len(pair_ids) - count:,} outside')
    print(f'Longitude {longitude.min():.2f} to {longitude.max():.2f}° · '
          f'latitude {latitude.min():.2f} to {latitude.max():.2f}° · '
          f'peak lag {days.min():+g} to {days.max():+g} days')


def plot_lifecycle_offsets(pairs, heatwaves, ridges, ridge_days, heatwave_days_path,
                           destination, include_peak=False, blocking=False, mjjas=False):
    displacement_dir = (Path(__file__).resolve().parents[1] / 'figs/AGUA_analysis' /
                        'JRA3Q_NH_19800101_20251231_daily_1p25deg_AS_z100_area500000_watershed' /
                        'displacement')
    filename_suffix = ''
    if include_peak and mjjas and destination.resolve().parent.parent == displacement_dir.parent:
        destination = displacement_dir
        filename_suffix = '_MJJAS'
    pair_ids = pd.DataFrame(sorted(pairs), columns=['ridge_id', 'heatwave_id'])
    ridge_events = ridges.loc[pair_ids.ridge_id]
    heatwave_events = heatwaves.set_index('event_id', verify_integrity=True).loc[pair_ids.heatwave_id]
    ridge_fields = ['core_centroid_lon', 'core_centroid_lat']
    heatwave_fields = ['centroid_lon', 'centroid_lat']
    track_keys = ['event_id', 'date']
    rtrack = ridge_days.loc[ridge_days.event_id.isin(pair_ids.ridge_id)]
    rtrack = rtrack.set_index(track_keys, verify_integrity=True)
    htrack = pd.concat([
        chunk.loc[chunk.event_id.isin(pair_ids.heatwave_id)]
        for chunk in pd.read_csv(heatwave_days_path, usecols=track_keys + heatwave_fields,
                                 parse_dates=['date'], chunksize=200_000)
    ], ignore_index=True).set_index(track_keys, verify_integrity=True)

    milestone_dates = [('Onset', 'start'), ('Termination', 'end')]
    if include_peak:
        milestone_dates.insert(1, ('Peak', 'peak_date'))
    milestones = {}
    for title, date_field in milestone_dates:
        rdate = ridge_events[date_field].to_numpy()
        hdate = heatwave_events[date_field].to_numpy()
        rkeys = pd.MultiIndex.from_arrays([pair_ids.ridge_id, rdate], names=track_keys)
        hkeys = pd.MultiIndex.from_arrays([pair_ids.heatwave_id, hdate], names=track_keys)
        rcenter = rtrack[ridge_fields].reindex(rkeys).to_numpy()
        hcenter = htrack[heatwave_fields].reindex(hkeys).to_numpy()
        days = (hdate - rdate) / np.timedelta64(1, 'D')
        missing = dict(ridge=np.count_nonzero(~np.isfinite(rcenter).all(axis=1)),
                       heatwave=np.count_nonzero(~np.isfinite(hcenter).all(axis=1)),
                       time=np.count_nonzero(~np.isfinite(days)))
        if any(missing.values()):
            raise ValueError(f'{title}: nonfinite coordinates or dates for {missing} out of {len(pairs):,} pairs')
        assert np.equal(days, np.floor(days)).all()
        if date_field == 'peak_date':
            np.testing.assert_allclose(
                rcenter, ridge_events[['peak_core_centroid_lon', 'peak_core_centroid_lat']], rtol=0, atol=1e-8)
            np.testing.assert_allclose(
                hcenter, heatwave_events[['peak_centroid_lon', 'peak_centroid_lat']], rtol=0, atol=1e-8)
        longitude = (hcenter[:, 0] - rcenter[:, 0] + 180) % 360 - 180
        latitude = hcenter[:, 1] - rcenter[:, 1]
        milestones[title] = longitude, latitude, days

    ticks, scale = lag_color_scale()
    reference = 'Type 1 blocking' if blocking else 'ridge'
    pair_label = 'blocking–heatwave' if blocking else 'NH'
    ncols = len(milestones)
    fig, axes = plt.subplots(2, ncols, figsize=(7 * ncols, 8.3 if mjjas else 8),
                             layout='constrained', gridspec_kw={'height_ratios': [5.9, 1]})
    if mjjas:
        fig.suptitle(f'NH heatwave co-occurrence with MJJAS {reference} peaks')
    for (title, offsets), (ax, lag_ax) in zip(milestones.items(), axes.T):
        print(title, flush=True)
        longitude, latitude, days = offsets
        inside = (abs(longitude) <= HALF_WIDTH) & (abs(latitude) <= HALF_WIDTH)
        visible = np.count_nonzero(inside)
        lon_extent = max(HALF_WIDTH, np.ceil(abs(longitude).max()))
        lat_extent = max(HALF_WIDTH, np.ceil(abs(latitude).max()))
        smoothed = density_contours(longitude, latitude, lon_extent, lat_extent, ZOOM_DENSITY_SIGMA)
        bounds = (HALF_WIDTH, HALF_WIDTH)
        quadrant_counts, on_axis = draw_offset_map(ax, offsets, inside, scale, bounds, smoothed, True)
        label_offsets(ax, bounds, TICK_STEP, reference)
        ax.set_title(f'{title} · {visible:,} of {len(pairs):,} {pair_label} pairs in view',
                     fontsize=13, loc='left', pad=19)
        center_label = 'Type 1 blocking center' if blocking else 'Ridge center'
        ax.text(0, 1.015, f'Density contours for all pairs · + {center_label} · Red × all-pair mean',
                transform=ax.transAxes, va='bottom', fontsize=8.9)
        plot_lag_pdf(fig, lag_ax, days[inside], ticks, scale, milestone=title.lower(), reference=reference)
        report_quadrants(quadrant_counts, on_axis, visible)
        print(f'All-pair lag mean {days.mean():+.3f} d · range {days.min():+g} to {days.max():+g} d',
              flush=True)
    destination.mkdir(parents=True, exist_ok=True)
    if include_peak:
        top = max(ax.get_ylim()[1] for ax in axes[1])
        for ax in axes[1]:
            ax.set_ylim(0, top)
    phases = '_'.join(title.lower() for title in milestones)
    source = 'blocking_type1_' if blocking else ''
    filename_prefix = 'SI_Fig1_' if filename_suffix and not blocking else ''
    path = destination / f'{filename_prefix}NH_cooccurred_heatwave_{source}{phases}_offsets_lonpm30_latpm30{filename_suffix}.png'
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(path, flush=True)
