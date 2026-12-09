"""Fig. 2 peak-relative LWA, temperature and heatwave coverage for summer ridges."""

import argparse
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from netCDF4 import Dataset
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S1_peak_t2m_distribution import CONFIG, ROOT
from S2_ridge_frequency import FREQUENCY_STEM
from S5_peak_ridge_evolution import grid_cell_areas
import matplotlib.pyplot as plt

FIGURE = 'NH_summer_ridge_peak_LWA_T2m_heatwave_coverage_land_ocean.png'
GROUPS = ('ocean', 'land')
T2M_COLOR = '#bd2d25'
LWA_COLOR = '#116da3'
COVERAGE_COLOR = '#bcbcbc'
BOOTSTRAP_SEED = 20261202
BOOTSTRAP_ROUNDS = 2000


def summer_climatology(field, months):
    calendar = pd.DatetimeIndex(field.time.values)
    total = np.zeros((field.sizes['lat'], field.sizes['lon']))
    count = 0
    selected = calendar.month.isin(months)
    chunks = field.encoding.get('chunksizes')
    chunk = chunks[field.get_axis_num('time')] if chunks else 31
    block_size = max(31, chunk)
    for start in range(0, len(calendar), block_size):
        summer_days = selected[start:start+block_size]
        if not summer_days.any():
            continue
        block = field.isel(time=slice(start, start+block_size)).transpose('time', 'lat', 'lon')
        daily = block.to_numpy()[summer_days]
        if not np.isfinite(daily).all():
            raise ValueError(f'Nonfinite {field.name} in climatology source near {calendar[start].date()}')
        total += daily.sum(axis=0, dtype=np.float64)
        count += int(summer_days.sum())
    print(f'{field.name} climatology: {count:,} days, {calendar.year.min()}–{calendar.year.max()}', flush=True)
    return total/count


def extract(events, sample_dates, half_width, temperature, north, south, hw_path, hw_ids, climatology_months=None, centers=None, anticyclonic=False):
    temperature = temperature.sortby('lat')
    north, south = north.sortby('lat'), south.sortby('lat').isel(lat=slice(None, -1))
    lat, lon = temperature.lat.values, temperature.lon.values
    calendar = pd.DatetimeIndex(temperature.time.values)
    np.testing.assert_array_equal(np.r_[south.lat, north.lat], lat)
    for field in (north, south):
        np.testing.assert_array_equal(field.lon, lon)
        np.testing.assert_array_equal(field.time, calendar)
    assert temperature.units == 'K' and north.units == south.units == 'm2'
    with xr.open_dataset(hw_path) as source:
        np.testing.assert_array_equal(source.lat, lat)
        np.testing.assert_array_equal(source.lon, lon)
        np.testing.assert_array_equal(source.time, calendar)
        assert source.event_id.dims == ('time', 'lat', 'lon')

    cell_area = grid_cell_areas(lat, lon, 6371.)
    cells, weights = [], []
    if centers is None:
        centers = events[['peak_core_centroid_lat', 'peak_core_centroid_lon']].to_numpy()[:, None, :]
    coordinates, box_ids = np.unique(centers.reshape(-1, 2), axis=0, return_inverse=True)
    box_ids = np.broadcast_to(box_ids.reshape(centers.shape[:2]), sample_dates.shape)
    for center_lat, center_lon in coordinates:
        dx = (lon-center_lon+180) % 360 - 180
        dy = lat-center_lat
        iy = np.flatnonzero((dy >= -half_width['lat']) & (dy < half_width['lat']))
        ix = np.flatnonzero((dx >= -half_width['lon']) & (dx < half_width['lon']))
        indices = (iy[:, None]*len(lon)+ix).ravel()
        assert len(indices) and cell_area[indices].sum() > 0
        cells.append(indices)
        weights.append(cell_area[indices]/cell_area[indices].sum())
    climatology = None
    if climatology_months is not None:
        fields = [summer_climatology(field, climatology_months) for field in (south, north)]
        grid_climatology = np.concatenate(fields, axis=0)
        if anticyclonic:
            grid_climatology = grid_climatology / np.cos(np.deg2rad(lat))[:, None]
        grid_climatology = grid_climatology.ravel()
        climatology = np.array([grid_climatology[ix]@w for ix, w in zip(cells, weights)])[box_ids[:, 0]]
    by_day = {}
    indices = calendar.get_indexer(sample_dates.ravel()).reshape(sample_dates.shape)
    if (indices < 0).any():
        raise ValueError(f'{np.count_nonzero(indices < 0)} event-days fall outside the source calendar')
    for (i, j), index in np.ndenumerate(indices):
        by_day.setdefault(index, []).append((i, j))
    result = np.full((*sample_dates.shape, 3), np.nan)
    requested = np.array(sorted(by_day))
    chunk = temperature.encoding['chunksizes'][temperature.get_axis_num('time')]
    issues = []
    with Dataset(hw_path) as hw:
        for block in np.unique(requested//chunk):
            start = block*chunk
            times = requested[requested//chunk == block]
            temps = temperature.isel(time=slice(start, start+chunk)).transpose('time', 'lat', 'lon').to_numpy()
            months = calendar[times].to_period('M')
            for month in months.unique():
                indices = times[months == month]
                southern, northern = [
                    field.isel(time=indices).transpose('time', 'lat', 'lon').to_numpy()
                    for field in (south, north)
                ]
                for k, index in enumerate(indices):
                    t2m = temps[index-start].ravel()
                    lwa_grid = np.concatenate((southern[k], northern[k]), axis=0)
                    if anticyclonic:
                        lwa_grid = lwa_grid / np.cos(np.deg2rad(lat))[:, None]
                    lwa = lwa_grid.ravel()
                    labels = hw['event_id'][index].ravel()
                    if np.ma.getmaskarray(labels).any():
                        issues.append((str(calendar[index].date()), 'heatwave mask', int(np.ma.getmaskarray(labels).sum())))
                        continue
                    covered = np.isin(np.asarray(labels), hw_ids)
                    for i, j in by_day[index]:
                        box = box_ids[i, j]
                        ix, w = cells[box], weights[box]
                        missing = [int(np.count_nonzero(~np.isfinite(field[ix]))) for field in (t2m, lwa)]
                        if any(missing):
                            issues.append((int(events.event_id.iat[i]), str(calendar[index].date()), *missing))
                            continue
                        result[i, j] = (t2m[ix]@w, lwa[ix]@w, covered[ix]@w)
            print(f'Processed dates through {calendar[times[-1]].date()}', flush=True)
    if issues:
        raise ValueError(f'{len(issues)} missing samples (T2m/LWA counts or missing heatwave-mask cells): {issues[:20]}')
    assert np.isfinite(result).all()
    assert ((0 <= result[:, :, 2]) & (result[:, :, 2] <= 1+1e-12)).all()
    return result, climatology


def draw(events, lags, result, dest, extremes=None, end_aligned=False, ranking_scores=None, heatwave_ridge_ids=None, climatology=None, moving_center=False, anticyclonic=False, drop_values=None, figure_prefix='', phase_shading=True, paper_layout=False, temperature_halves=False):
    if extremes or temperature_halves:
        if ranking_scores is None:
            day0, = np.flatnonzero(lags == 0)
            ranking_scores = result[:, day0, 0]
        ranking = events[['event_id']].assign(score=ranking_scores, position=np.arange(len(events)))
        ranking = ranking.sort_values(['score', 'event_id'])
        if temperature_halves:
            split = len(ranking)//2
            cohorts = {'colder half': ranking.iloc[:split], 'hotter half': ranking.iloc[split:]}
        else:
            assert len(ranking) >= 2*extremes
            cohorts = {'coldest': ranking.head(extremes), 'hottest': ranking.tail(extremes)}
        groups = {label: cohort.position.to_numpy() for label, cohort in cohorts.items()}
        for label, cohort in cohorts.items():
            print(label, 'T2m ranking range (K)', cohort.score.min(), cohort.score.max(), flush=True)
    elif heatwave_ridge_ids is not None:
        matched = events.event_id.isin(heatwave_ridge_ids)
        controls = np.flatnonzero(~matched)
        eligible = np.flatnonzero(matched)
        assert len(controls) and len(eligible)
        groups = {'without co-occurring heatwaves': controls, 'with co-occurring heatwaves': eligible}
        resample_size = len(controls)
    else:
        groups = {group: np.flatnonzero(events.surface.eq(group)) for group in GROUPS}
    if drop_values is not None:
        for label, positions in groups.items():
            assert np.isfinite(drop_values[positions]).all()
            kept = positions[drop_values[positions] >= 0]
            assert len(kept)
            groups[label] = kept
            print(f'{label}: retained {len(kept)}/{len(positions)} events', flush=True)
        if heatwave_ridge_ids is not None:
            resample_size = len(groups['without co-occurring heatwaves'])
    composites = {group: result[positions].mean(axis=0) for group, positions in groups.items()}
    pooled = np.stack(list(composites.values()))
    bands = {}
    axis_values = pooled[..., :2]
    if heatwave_ridge_ids is not None:
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        for label, positions in groups.items():
            n = len(positions)
            trajectories = result[positions, :, :2]
            weights = rng.multinomial(resample_size, np.full(n, 1/n), size=BOOTSTRAP_ROUNDS)
            draws = (weights @ trajectories.reshape(n, -1)/resample_size).reshape(
                BOOTSTRAP_ROUNDS, len(lags), 2)
            bands[label] = np.percentile(draws, [2.5, 97.5], axis=0)
        axis_values = np.concatenate((axis_values, *bands.values()))
    temperatures = axis_values[..., 0].ravel()
    temp_lo = min(0, np.floor(temperatures.min()))
    temp_hi = max(1, np.ceil(temperatures.max()+.1))
    lwa_hi = np.ceil(axis_values[..., 1].max()/1e8*2+.1)/2
    group_climatology = {}
    if climatology is not None:
        group_climatology = {group: climatology[positions].mean()/1e8 for group, positions in groups.items()}
        lwa_hi = max(lwa_hi, np.ceil(max(group_climatology.values())*2+.1)/2)
    coverage_tick = max(1, int(np.ceil(100*pooled[..., 2].max()/2)))
    coverage_hi = 6*coverage_tick

    show_coverage = heatwave_ridge_ids is None
    fig, panels = plt.subplots(1, 2, figsize=(12.8, 5.25 if show_coverage else 3.85), layout='constrained')
    panel_groups = list(reversed(groups)) if paper_layout else groups
    for ax, group in zip(panels, panel_groups):
        data = composites[group]
        title = f'{group.capitalize()} ridges · n = {len(groups[group]):,}'
        if group_climatology:
            baseline = group_climatology[group]
            title += f'\nMJJAS climatological LWA: {baseline:.3f} × 10⁸ m²'
            print(group, 'MJJAS climatological LWA (10⁸ m²)', baseline, flush=True)
        if paper_layout:
            title = 'with heatwave' if group == 'with co-occurring heatwaves' else 'without heatwave'
        if show_coverage:
            coverage = ax.twinx()
            coverage.set_zorder(ax.get_zorder()-1)
            ax.patch.set_visible(False)
            if phase_shading and not (extremes or temperature_halves) and heatwave_ridge_ids is None:
                ax.axvspan(lags.min()-.5, 0, color='#f8e8c2', alpha=.58, zorder=-1)
            coverage.bar(lags, 100*data[:, 2], width=.86, color=COVERAGE_COLOR, edgecolor='.63', alpha=.62)
            coverage.set_ylim(0, coverage_hi)
            coverage.set_yticks([0, coverage_tick, 2*coverage_tick])
            coverage.spines['left'].set_position(('outward', 51))
            coverage.spines[['right', 'top', 'bottom']].set_visible(False)
            coverage.yaxis.set_label_position('left')
            coverage.yaxis.tick_left()
            coverage.set_ylabel('Heatwave coverage (%)', color='.35')
            coverage.tick_params(axis='y', colors='.35', labelsize=8)
        if bands:
            low, high = bands[group]
            ax.fill_between(lags, low[:, 0], high[:, 0], color=T2M_COLOR, alpha=.20, linewidth=0)
        ax.plot(lags, data[:, 0], color=T2M_COLOR, marker='^', ms=4, lw=1.8)
        ax.set(xlim=(lags.min()-.5, lags.max()+.5), ylim=(temp_lo, temp_hi),
               xticks=lags[::2], xlabel='Days relative to ridge end' if end_aligned else 'Days relative to ridge peak',
               title=title)
        ax.set_ylabel('T2m anomaly (K)', color=T2M_COLOR)
        ax.tick_params(axis='y', colors=T2M_COLOR)
        ax.axvline(0, color='.4', ls='--', lw=1)
        if show_coverage:
            ax.axhline(0, color='.65', ls=':', lw=.7)
        right = ax.twinx()
        if bands:
            right.fill_between(lags, low[:, 1]/1e8, high[:, 1]/1e8, color=LWA_COLOR, alpha=.18, linewidth=0)
        if group_climatology:
            right.axhline(baseline, color=LWA_COLOR, ls='--', lw=1, alpha=.8)
        right.plot(lags, data[:, 1]/1e8, color=LWA_COLOR, marker='o', ms=4, lw=2)
        lwa_lo = 0 if show_coverage else min(.4, np.floor(min(group_climatology.values())*5)/5)
        right.set_ylim(lwa_lo, lwa_hi)
        right.set_ylabel('Anticyclonic Z500 LWA (10⁸ m²)' if anticyclonic else 'Z500 LWA (10⁸ m²)',
                         color=LWA_COLOR)
        right.tick_params(axis='y', colors=LWA_COLOR)
        if not show_coverage:
            ticks = np.arange(lwa_lo, lwa_hi+.001, .2)
            right.set_yticks(ticks)
        if paper_layout:
            ax.title.set_fontsize(15)
            weight = 'normal'
            ax.title.set_fontweight(weight)
            for axis in (ax.xaxis, ax.yaxis, right.yaxis):
                axis.label.set_fontsize(13)
                axis.label.set_fontweight(weight)
                axis.set_tick_params(labelsize=12, width=1.2)
                for tick in axis.get_ticklabels():
                    tick.set_fontweight(weight)
        print(group, 'Day 0 T2m, LWA, HW coverage', data[lags == 0][0],
              'max HW coverage (%)', 100*data[:, 2].max(), flush=True)
    handles = [
        Line2D([], [], color=LWA_COLOR, marker='o', lw=2, label='Anticyclonic Z500 LWA' if anticyclonic else 'Z500 LWA'),
        Line2D([], [], color=T2M_COLOR, marker='^', lw=2, label='T2m anomaly'),
    ]
    if show_coverage:
        handles.append(Patch(facecolor=COVERAGE_COLOR, edgecolor='.63', alpha=.62, label='Heatwave coverage'))
    fig.legend(handles=handles, loc='outside lower center' if paper_layout else 'outside upper center',
               ncols=len(handles), frameon=False)
    subtitle = ('Ranked by peak-day T2m anomaly in the ±10° box' if extremes or temperature_halves
                else 'Fixed peak-day core centroid · ±10° longitude and latitude')
    if moving_center:
        subtitle = 'Ranked by lifetime-mean T2m anomaly'
        subtitle += '\nDaily core centroid · onset/end centroid held outside the event · ±10° lon/lat'
    if bands:
        subtitle += (f'\nPointwise 95% bootstrap range · {BOOTSTRAP_ROUNDS:,} resamples of '
                     f'{resample_size:,} events per group')
    if group_climatology and not paper_layout:
        subtitle += '\nDashed blue: 1980–2025 MJJAS LWA climatology in each group’s ridge boxes'
    if drop_values is not None:
        subtitle += '\nFixed-box anticyclonic LWA dropPercent ≥ 0 at end +3 days'
    heading = '' if paper_layout else 'Northern Hemisphere summer ridge evolution (MJJAS)\n'
    fig.suptitle(heading + subtitle)
    dest.mkdir(parents=True, exist_ok=True)
    filename = FIGURE.replace('land_ocean', f'coldest{extremes}_hottest{extremes}') if extremes else FIGURE
    if temperature_halves:
        filename = filename.replace('land_ocean', 'colder_half_hotter_half')
    if end_aligned:
        filename = filename.replace('_ridge_peak_', '_ridge_end_')
    if heatwave_ridge_ids is not None:
        filename = 'Fig2_' + filename.replace('land_ocean', 'without_with_cooccurred_heatwave')
    if moving_center:
        filename = filename.replace('.png', '_moving_center.png')
    if anticyclonic and end_aligned:
        filename = filename.replace('.png', '_LWA_A.png')
    if drop_values is not None:
        filename = filename.replace('.png', '_dropPercent_A_endp3_nonnegative.png')
    path = dest/f'{figure_prefix}{filename}'
    fig.savefig(path, dpi=200, bbox_inches='tight', pad_inches=.15)
    plt.close(fig)
    print(path, flush=True)


def plot_drop_percent(events, result, fig_dir, moving_center=False, ranking_scores=None, anticyclonic=False, figure_prefix=''):
    temperature = result[:, 0, 0] if ranking_scores is None else ranking_scores
    peak, end, end_plus3 = result[:, :, 1].T
    ranked = np.lexsort((events.event_id, temperature))
    groups = [('Coldest 100', ranked[:100], LWA_COLOR),
              ('Hottest 100', ranked[-100:], T2M_COLOR)]
    fig, ax = plt.subplots(figsize=(8, 5.5), layout='constrained')
    ax.axhline(0, color='.5', lw=.8, ls='--', zorder=0)
    for label, indices, color in groups:
        assert (peak[indices] > 0).all()
        drop = 100*(end[indices]-end_plus3[indices])/peak[indices]
        ax.scatter(temperature[indices], drop, color=color, alpha=.65, s=22,
                   label=f'{label} (mean {drop.mean():.1f}%)')
        print(label, f'n = {len(drop)}, mean dropPercent = {drop.mean():.3f}%', flush=True)
    ax.set(xlabel='Ridge peak-day T2m anomaly (K)', ylabel='dropPercent (%)',
           title='Three-day LWA decline after ridge termination')
    ax.legend(frameon=False)
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = 'NH_summer_ridge_peak_T2m_anomaly_vs_LWA_dropPercent_coldest100_hottest100'
    if moving_center:
        stem += '_moving_center'
        ax.set_xlabel('Lifetime-mean T2m anomaly (K)')
        ax.set_title('Three-day LWA decline after ridge termination\n'
                     'Peak-day box at peak · end-day box from termination onward')
    if anticyclonic:
        stem += '_LWA_A'
        ax.set_title(ax.get_title().replace('LWA decline', 'anticyclonic LWA decline'))
    path = fig_dir/f'{figure_prefix}{stem}.png'
    fig.savefig(path, dpi=200)
    print(path, flush=True)
    plt.close(fig)


def plot_negative_drop_cases(events, lags, result, temperature, fig_dir):
    order = np.lexsort((events.event_id, temperature))
    cold = np.r_[order[:100], order[-100:]]
    peak = result[cold, 0, 1]
    lwa = result[cold, 1:, 1]
    end, = np.flatnonzero(lags == 0)
    end_plus5, = np.flatnonzero(lags == 5)
    assert (peak > 0).all()
    drop = 100*(lwa[:, end]-lwa[:, end_plus5])/peak
    cases = np.argsort(drop, kind='stable')[:3]
    assert (drop[cases] < 0).all()
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(12, 3.65), layout='constrained')
    for ax, case in zip(axes, cases):
        event = events.iloc[cold[case]]
        values = lwa[case]/1e8
        ax.plot(lags, values, color=LWA_COLOR, marker='o', ms=3)
        for day in (0, 5):
            ax.axvline(day, color='.5', ls='--', lw=.8)
        ax.scatter([0, 5], values[[end, end_plus5]], color=T2M_COLOR, s=33, zorder=3)
        ax.set(title=f'Ridge {event.event_id} · ended {event.end:%Y-%m-%d}\n'
                     f'dropPercent = {drop[case]:.1f}%',
               xlabel='Days relative to ridge end')
        print(f'Ridge {event.event_id}, {event.end:%Y-%m-%d}: {drop[case]:.3f}% '
              f'({values[end]:.4f} to {values[end_plus5]:.4f} × 10⁸ m²)', flush=True)
    axes[0].set_ylabel('Anticyclonic Z500 LWA (10⁸ m²)')
    fig.suptitle('Three summer ridges with the lowest anticyclonic LWA dropPercent')
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = 'NH_summer_ridge_end_LWA_A_lowest_dropPercent_three_cases_moving_center'
    path = fig_dir/f'{stem}.png'
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(path, flush=True)


def run(extremes=None, ridge_end=False, heatwave_ridge_ids=None, drop_percent=False, moving_center=False, negative_drop_cases=False, anticyclonic=False, exclude_negative_drop=False, ridge_config=None, figure_prefix='', phase_shading=True, show_climatology=False, paper_layout=False, temperature_halves=False):
    cfg = yaml.safe_load((CONFIG/'AGUA_analysis_summer_ridge_peak_box_timeseries.yaml').read_text())
    match = yaml.safe_load((CONFIG/cfg['ridge_heatwave_config']).read_text())
    rc = yaml.safe_load((ridge_config or CONFIG/match['ridge_config']).read_text())
    hc = yaml.safe_load((CONFIG/match['heatwave_config']).read_text())
    ref = yaml.safe_load((CONFIG/cfg['reference_config']).read_text())
    scope = rc['output']['directory']
    nh = scope.replace('JRA3Q_', 'JRA3Q_NH_', 1)
    out = Path(ref['input']['scratch_root'])/'AGUA_analysis'/nh
    events = pd.read_csv(out/f'{FREQUENCY_STEM}_events.csv', parse_dates=['peak_date'])
    events = events.loc[events.hemisphere.eq(cfg['region']) & events.peak_date.dt.month.isin(cfg['peak_months'])]
    assert events.event_id.is_unique and events.surface.isin(GROUPS).all()
    if ridge_end or drop_percent or exclude_negative_drop:
        ridge = Path(rc['output']['root'])/scope
        dates = ['start', 'end'] if moving_center else ['end']
        ends = pd.read_csv(ridge/f'events_{scope}.csv', usecols=['event_id', *dates], parse_dates=dates)
        events = events.merge(ends, on='event_id', how='left', validate='one_to_one')
        assert events.end.ge(events.peak_date).all()
    assert np.isfinite(events[['peak_core_centroid_lat', 'peak_core_centroid_lon']]).all().all()
    hw_scope = hc['output']['directory']
    hw_stem = f"heatwave_{hw_scope}_{hc['output']['suffix']}"
    hw_dir = Path(hc['output']['data_root'])/hw_scope
    heatwaves = pd.read_csv(hw_dir/f'{hw_stem}.csv', parse_dates=['peak_date'])
    hw_ids = heatwaves.loc[heatwaves.hemisphere.eq(cfg['region'])
                           & heatwaves.peak_date.dt.month.isin(cfg['peak_months']), 'event_id'].to_numpy()
    assert len(hw_ids) and len(np.unique(hw_ids)) == len(hw_ids)
    lwa_root = Path(ref['peak_evolution']['z500_lwa_root'])
    folders = [ref['input']['scope'].replace('JRA3Q_', f'JRA3Q_{h}_', 1) for h in ('NH', 'SH')]
    sources = yaml.safe_load((CONFIG/ref['input']['t2m_source_config']).read_text())['input']
    lag_start, lag_end = cfg['heatwave_group_lag_days'] if heatwave_ridge_ids is not None else cfg['lag_days']
    lags = np.arange(lag_start, lag_end+1)
    peak_dates = events.peak_date.to_numpy()[:, None]
    anchors = events.end.to_numpy()[:, None] if ridge_end else peak_dates
    sample_dates = anchors + lags*np.timedelta64(1, 'D')
    rank_at_peak = ridge_end and (extremes is not None or temperature_halves)
    if rank_at_peak:
        sample_dates = np.concatenate((peak_dates, sample_dates), axis=1)
    if drop_percent or exclude_negative_drop:
        drop_dates = np.column_stack((events.peak_date, events.end, events.end + pd.Timedelta(days=3)))
    if drop_percent:
        sample_dates = drop_dates
    centers = None
    if moving_center:
        duration = (events.end-events.start).dt.days.to_numpy()+1
        offsets = np.arange(duration.max())
        lifecycle = offsets < duration[:, None]
        lifetime_dates = events.start.to_numpy()[:, None] + np.minimum(
            offsets, duration[:, None]-1)*np.timedelta64(1, 'D')
        plot_samples = sample_dates.shape[1]
        sample_dates = np.concatenate((sample_dates, lifetime_dates), axis=1)
        tracks = pd.read_csv(ridge/f'event_days_{scope}.csv', parse_dates=['date'],
                             usecols=['event_id', 'date', 'core_centroid_lat', 'core_centroid_lon'])
        tracks = tracks.set_index(['event_id', 'date'], verify_integrity=True)
        center_dates = np.clip(sample_dates, events.start.to_numpy()[:, None], events.end.to_numpy()[:, None])
        keys = pd.MultiIndex.from_arrays([np.repeat(events.event_id, sample_dates.shape[1]),
                                         center_dates.ravel()], names=tracks.index.names)
        centers = tracks.reindex(keys).to_numpy().reshape(*sample_dates.shape, 2)
        if not np.isfinite(centers).all():
            raise ValueError(f'{(~np.isfinite(centers).all(axis=2)).sum()} event-days missing a core centroid')
        np.testing.assert_allclose(
            centers[:, 0], events[['peak_core_centroid_lat', 'peak_core_centroid_lon']].to_numpy(),
            rtol=0, atol=1e-6)
    with (xr.open_dataset(sources['t2m_anomaly']) as ts,
          xr.open_dataset(lwa_root/folders[0]/f'LWA_{folders[0]}.nc') as ns,
          xr.open_dataset(lwa_root/folders[1]/f'LWA_{folders[1]}.nc') as ss):
        variable = 'LWA_A' if anticyclonic else 'LWA'
        result, climatology = extract(events, sample_dates, cfg['box_half_width_degrees'], ts.t2m_anomaly, ns[variable], ss[variable],
                         hw_dir/f'{hw_stem}.nc', hw_ids,
                         climatology_months=cfg['peak_months'] if show_climatology or heatwave_ridge_ids is not None else None,
                         centers=centers, anticyclonic=anticyclonic)
        drop_values = None
        if exclude_negative_drop:
            samples, _ = extract(events, drop_dates, cfg['box_half_width_degrees'], ts.t2m_anomaly,
                                 ns.LWA_A, ss.LWA_A, hw_dir/f'{hw_stem}.nc', hw_ids, anticyclonic=True)
            peak, end, later = samples[:, :, 1].T
            drop_values = np.divide(100*(end-later), peak, out=np.full(len(events), np.nan), where=peak > 0)
    ranking_scores = None
    if moving_center:
        lifetime_t2m = result[:, plot_samples:, 0]
        ranking_scores = np.sum(lifetime_t2m, axis=1, where=lifecycle)/duration
        result = result[:, :plot_samples]
    if negative_drop_cases:
        plot_negative_drop_cases(events, lags, result, ranking_scores, ROOT/'figs/AGUA_analysis'/nh/'ridgeLWAevolution')
        return
    if drop_percent:
        plot_drop_percent(events, result, ROOT/'figs/AGUA_analysis'/nh,
                          moving_center=moving_center, ranking_scores=ranking_scores, anticyclonic=anticyclonic,
                          figure_prefix=figure_prefix)
        return
    if rank_at_peak and not moving_center:
        ranking_scores = result[:, 0, 0]
    if rank_at_peak:
        result = result[:, 1:]
    draw(events, lags, result, ROOT/'figs/AGUA_analysis'/nh, extremes=extremes,
         end_aligned=ridge_end, ranking_scores=ranking_scores, heatwave_ridge_ids=heatwave_ridge_ids,
         climatology=climatology, moving_center=moving_center, anticyclonic=anticyclonic,
         drop_values=drop_values, figure_prefix=figure_prefix, phase_shading=phase_shading, paper_layout=paper_layout, temperature_halves=temperature_halves)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--temperature-extremes', type=int, choices=(100,),
                        help='Compare the 100 coldest and 100 hottest summer ridges')
    parser.add_argument('--ridge-end', action='store_true')
    parser.add_argument('--drop-percent', action='store_true')
    parser.add_argument('--moving-center', action='store_true')
    parser.add_argument('--negative-drop-cases', action='store_true')
    parser.add_argument('--anticyclonic', action='store_true')
    parser.add_argument('--exclude-negative-drop', action='store_true')
    parser.add_argument('--ridge-config', type=Path)
    parser.add_argument('--figure-prefix', default='')
    parser.add_argument('--no-phase-shading', action='store_true')
    parser.add_argument('--show-climatology', action='store_true')
    parser.add_argument('--temperature-halves', action='store_true')
    args = parser.parse_args()
    if args.temperature_halves and (not args.ridge_end or args.temperature_extremes
                                   or args.drop_percent or args.moving_center):
        parser.error('--temperature-halves requires --ridge-end and fixed peak-center sampling')
    if args.show_climatology and args.moving_center:
        parser.error('--show-climatology requires a fixed center')
    if args.exclude_negative_drop and (not args.temperature_extremes or args.moving_center
                                       or args.anticyclonic or args.ridge_end or args.drop_percent):
        parser.error('--exclude-negative-drop requires the fixed-center peak-aligned temperature composite')
    if args.drop_percent and (not args.anticyclonic or args.moving_center):
        parser.error('--drop-percent requires --anticyclonic and a fixed center')
    if args.negative_drop_cases and not (args.anticyclonic and args.moving_center and args.ridge_end and args.temperature_extremes):
        parser.error('--negative-drop-cases requires --anticyclonic --moving-center --ridge-end --temperature-extremes 100')
    if args.anticyclonic and not (args.drop_percent or args.ridge_end or args.temperature_extremes):
        parser.error('--anticyclonic requires --drop-percent, --ridge-end, or --temperature-extremes')
    if not (args.drop_percent or args.ridge_end or args.temperature_extremes):
        parser.error('choose --ridge-end, --temperature-extremes, or --drop-percent')
    if args.moving_center and not (args.drop_percent or (args.ridge_end and args.temperature_extremes)):
        parser.error('--moving-center requires --drop-percent or both --ridge-end and --temperature-extremes')
    run(extremes=args.temperature_extremes, ridge_end=args.ridge_end,
        drop_percent=args.drop_percent, moving_center=args.moving_center,
        negative_drop_cases=args.negative_drop_cases, anticyclonic=args.anticyclonic,
        exclude_negative_drop=args.exclude_negative_drop, ridge_config=args.ridge_config,
        figure_prefix=args.figure_prefix, phase_shading=not args.no_phase_shading,
        show_climatology=args.show_climatology, temperature_halves=args.temperature_halves)


if __name__ == '__main__':
    main()
