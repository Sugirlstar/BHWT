"""First and last local coverage dates on each pair's shared lifetime footprint."""

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STEM = 'NH_cooccurred_heatwave_minus_ridge_same_grid_first_last_coverage'
COLORS = ('#7776cf', '#efb04d')
COMPOSITE_HALF_WIDTH = 15
GRID_STEP = 1.25
COUNT_CONTOUR_LEVELS = (250, 500, 1000, 1500, 2000)


def coverage_dates(daily_cells):
    cells = np.concatenate([indices for _, indices in daily_cells])
    days = np.repeat([day for day, _ in daily_cells], [len(indices) for _, indices in daily_cells])
    unique, inverse = np.unique(cells, return_inverse=True)
    first = np.full(len(unique), days.max(), dtype=int)
    last = np.full(len(unique), days.min(), dtype=int)
    np.minimum.at(first, inverse, days)
    np.maximum.at(last, inverse, days)
    return unique, first, last


def pair_grid_coverage(pairs, heatwaves, ridge_by_date, calendar, labels):
    ridge_ids, hw_ids = map(set, zip(*pairs))
    ridges, heats = defaultdict(list), defaultdict(list)
    for i, date in enumerate(calendar):
        for event_id, _, mask in ridge_by_date.get(date, ()):
            if event_id in ridge_ids:
                ridges[event_id].append((i, mask))

    expected = defaultdict(set)
    for event in heatwaves.loc[heatwaves.event_id.isin(hw_ids)].itertuples(index=False):
        start, end = calendar.get_indexer([event.start, event.end])
        assert 0 <= start <= end
        for i in range(start, end+1):
            expected[i].add(event.event_id)
    for i, present in expected.items():
        grid = labels[i].ravel()
        if np.ma.getmaskarray(grid).any():
            raise ValueError(f'Heatwave event mask has missing grid cells on {calendar[i].date()}')
        grid = np.asarray(grid)
        cells = np.flatnonzero(np.isin(grid, list(present)))
        ids = grid[cells]
        order = np.argsort(ids, kind='stable')
        groups, starts = np.unique(ids[order], return_index=True)
        if set(groups) != present:
            raise ValueError(f'Heatwave events missing footprints on {calendar[i].date()}: {sorted(present-set(groups))}')
        for event_id, indices in zip(groups, np.split(cells[order], starts[1:])):
            heats[event_id].append((i, indices))

    assert set(ridges) == ridge_ids and set(heats) == hw_ids
    rcover = {event_id: coverage_dates(days) for event_id, days in ridges.items()}
    hcover = {event_id: coverage_dates(days) for event_id, days in heats.items()}
    for rid, hid in sorted(pairs):
        rcells, rfirst, rlast = rcover[rid]
        hcells, hfirst, hlast = hcover[hid]
        shared, ri, hi = np.intersect1d(rcells, hcells, assume_unique=True, return_indices=True)
        assert shared.size > 0
        yield rid, hid, shared, rfirst[ri], rlast[ri], hfirst[hi], hlast[hi]


def pair_grid_differences(pairs, heatwaves, ridge_by_date, calendar, labels):
    for rid, hid, shared, rfirst, rlast, hfirst, hlast in pair_grid_coverage(
            pairs, heatwaves, ridge_by_date, calendar, labels):
        yield rid, hid, shared, hfirst-rfirst, hlast-rlast


def composite_grid_timing(pairs, heatwaves, ridge_by_date, calendar, labels, lat, lon, dest,
                          ridge_centers=None, blocking=False, summer=False, draw=True,
                          colorbar_limit=None, grid_differences=None):
    ridge_centered = ridge_centers is not None
    half_lon, half_lat = (30, 20) if ridge_centered else (COMPOSITE_HALF_WIDTH, COMPOSITE_HALF_WIDTH)
    minimum_count = 10 if blocking else 50
    x_offsets = np.arange(-half_lon, half_lon+GRID_STEP/2, GRID_STEP)
    y_offsets = np.arange(-half_lat, half_lat+GRID_STEP/2, GRID_STEP)
    np.testing.assert_allclose(lat, np.arange(-90, 90+GRID_STEP/2, GRID_STEP))
    np.testing.assert_allclose(lon, np.arange(0, 360, GRID_STEP))
    if ridge_centered:
        peaks = ridge_centers[['peak_core_centroid_lat', 'peak_core_centroid_lon']]
        used = peaks.loc[sorted({rid for rid, _ in pairs})]
    else:
        peaks = heatwaves.set_index('event_id', verify_integrity=True)
        used = peaks.loc[sorted({hid for _, hid in pairs}), ['peak_centroid_lat', 'peak_centroid_lon']]
    if not np.isfinite(used.to_numpy()).all():
        invalid = (~np.isfinite(used.to_numpy())).any(axis=1)
        raise ValueError(f'{invalid.sum()} matched events have missing peak centers')

    shape = (len(y_offsets), len(x_offsets))
    cells_by_center = {}
    for event_id, (peak_lat, peak_lon) in zip(used.index, used.to_numpy()):
        yy, xx = np.meshgrid(peak_lat+y_offsets, peak_lon+x_offsets, indexing='ij')
        north, south = yy > 90, yy < -90
        yy[north], yy[south] = 180-yy[north], -180-yy[south]
        xx[north | south] += 180
        y = np.rint((yy+90)/GRID_STEP).astype(int)
        x = np.rint((xx % 360)/GRID_STEP).astype(int) % len(lon)
        cells_by_center[event_id] = (y*len(lon)+x).ravel()

    totals = np.zeros((2, np.prod(shape)), dtype=float)
    counts = np.zeros(np.prod(shape), dtype=int)
    used_pairs = 0
    if grid_differences is None:
        grid_differences = pair_grid_differences(pairs, heatwaves, ridge_by_date, calendar, labels)
    for rid, hid, cells, first, last in grid_differences:
        target = cells_by_center[rid if ridge_centered else hid]
        i = np.searchsorted(cells, target)
        i = np.minimum(i, len(cells)-1)
        available = cells[i] == target
        if available.any():
            used_pairs += 1
        values = np.stack((first[i[available]], last[i[available]]))
        totals[:, available] += values
        counts += available
    assert (counts <= used_pairs).all() and used_pairs <= len(pairs)
    keep = counts >= minimum_count
    composite = np.divide(totals, counts, out=np.full_like(totals, np.nan), where=keep)
    composite = composite.reshape(2, *shape)
    count_field = counts.reshape(shape)
    print(f'{used_pairs}/{len(pairs)} pairs contribute; per-cell count {counts.min()}–{counts.max()}; '
          f'displayed cells {np.count_nonzero(keep)}/{len(counts)}', flush=True)
    if not draw:
        return x_offsets, y_offsets, composite, count_field
    ridge_timing_figure = ridge_centered and not blocking
    bound = (colorbar_limit if colorbar_limit is not None else
             2 if ridge_centered else max(1, int(np.ceil(np.nanmax(abs(composite))))))
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 6.5 if ridge_timing_figure else 5.8),
                             sharex=True, sharey=True, layout='constrained')
    if ridge_timing_figure:
        fig.get_layout_engine().set(h_pad=.16)
    image = draw_composite_row(axes, x_offsets, y_offsets, composite, count_field, bound, minimum_count,
                               cmap_name='PiYG_r' if ridge_centered else 'RdBu_r',
                               show_spatial_mean=ridge_centered)
    if ridge_centered:
        print('Spatial means (first, last):', np.nanmean(composite, axis=(1, 2)), flush=True)
    axes[0].set_ylabel('Latitude offset (°)')
    system = 'blocking' if blocking else 'ridge'
    center = system if ridge_centered else 'heatwave'
    colorbar_options = {'extend': 'both', 'ticks': np.linspace(-bound, bound, 5)} if ridge_centered else {}
    colorbar_label = ('Mean local timing difference (heatwave - ridge) (days)' if ridge_timing_figure
                      else f'Mean local timing difference (days) · Heatwave minus {system}')
    bar = fig.colorbar(image, ax=list(axes), location='bottom', shrink=.76,
                       pad=.14 if ridge_timing_figure else .08,
                       label=colorbar_label, **colorbar_options)
    if ridge_timing_figure:
        bar.ax.tick_params(labelsize=13)
        bar.ax.xaxis.label.set_size(14)
        y = 1.55
        for text, tip, text_x, align in (
            ('heatwave leads ridge', .02, .16, 'left'),
            ('heatwave lags ridge', .98, .84, 'right'),
        ):
            bar.ax.annotate(text, xy=(tip, y), xytext=(text_x, y), xycoords='axes fraction',
                            ha=align, va='center', fontsize=12, annotation_clip=False,
                            arrowprops={'arrowstyle': '-|>', 'color': '.2', 'linewidth': 1.1,
                                        'relpos': (0 if align == 'left' else 1, .5)})
    support_note = f' · Light gray: <{minimum_count} pairs' if ridge_centered else f' · Masked below {minimum_count} pairs'
    group_label = center
    period_label = ' · Both events peak in MJJAS' if summer else ''
    title = fig.suptitle(f'Local timing relative to the {group_label} peak-day center{period_label}\n'
                         f'{used_pairs:,} of {len(pairs):,} pairs contribute in the box · Gray contours: pair count{support_note}')
    if ridge_timing_figure:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        gap = title.get_window_extent(renderer).y0 - max(
            ax.title.get_window_extent(renderer).y1 for ax in axes)
        assert gap > .20*fig.dpi, f'Title gap is only {gap/fig.dpi:.2f} inches'
        print(f'Title gap: {gap/fig.dpi:.2f} inches', flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    stem = STEM.replace('minus_ridge_', 'minus_blocking_type1_') if blocking else STEM
    prefix = 'Fig2_' if ridge_timing_figure else ''
    suffix = '_summer' if summer else ''
    path = dest/f'{prefix}{stem}_{center}_peak_composite_lonpm{half_lon}_latpm{half_lat}{suffix}.png'
    fig.savefig(path, dpi=200, bbox_inches='tight', pad_inches=.15)
    plt.close(fig)
    print(path, flush=True)
    return x_offsets, y_offsets, composite, count_field


def draw_composite_row(axes, x, y, mean, counts, bound, minimum_count, row_label=None, cmap_name='RdBu_r',
                       show_spatial_mean=False, contour_label_size=8):
    xstep = 10 if x[-1] > 15 else 5
    ystep = 10 if y[-1] > 15 else 5
    xticks = np.arange(x[0], x[-1]+1, xstep)
    yticks = np.arange(y[0], y[-1]+1, ystep)
    cmap = plt.colormaps[cmap_name].with_extremes(bad='#eeeeee')
    levels = [level for level in (25, 50, 100, *COUNT_CONTOUR_LEVELS)
              if minimum_count <= level and counts.min() < level < counts.max()]
    support = np.ma.masked_less(counts, minimum_count)
    for ax, values, title in zip(axes, mean, ('First coverage', 'Last coverage')):
        image = ax.pcolormesh(x, y, values, shading='nearest', cmap=cmap, vmin=-bound, vmax=bound)
        if levels:
            contour = ax.contour(x, y, support, levels=levels, colors='#666666', linewidths=.85)
            ax.clabel(contour, fmt='%d', fontsize=contour_label_size, inline_spacing=3)
        ax.axhline(0, color='.35', ls='--', lw=.6)
        ax.axvline(0, color='.35', ls='--', lw=.6)
        ax.plot(0, 0, '+', color='black', ms=8, mew=1.2)
        panel_title = f'{row_label} · {title}' if row_label else title
        if show_spatial_mean:
            panel_title += f' · Spatial mean: {np.nanmean(values):+.2f} days'
        ax.set(title=panel_title, xlabel='Longitude offset (°)', xticks=xticks, yticks=yticks,
               xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), aspect='equal')
    return image


def draw_combined_composite(heatwave, ridge, dest):
    bound = 2
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.6), layout='constrained',
                             gridspec_kw={'height_ratios': [1, .87]})
    for row, data, label in zip(axes, (heatwave, ridge), ('Heatwave-centered', 'Ridge-centered')):
        image = draw_composite_row(row, *data, bound, 50, row_label=label)
        row[0].set_ylabel('Latitude offset (°)')
    fig.colorbar(image, ax=list(axes.flat), location='bottom', shrink=.78, pad=.06,
                 extend='both', ticks=np.arange(-bound, bound+1),
                 label='Mean local timing difference (days) · Heatwave minus ridge')
    fig.suptitle('Local timing of co-occurring heatwaves and ridges\n'
                 'Centers aligned on peak day · Gray contours: pair count · Masked below 50 pairs')
    path = dest/f'{STEM}_heatwave_and_ridge_peak_composites_nmin50.png'
    fig.savefig(path, dpi=200, bbox_inches='tight', pad_inches=.15)
    plt.close(fig)
    print(path, flush=True)

