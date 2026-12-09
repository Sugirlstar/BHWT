"""Area-weighted lifetime T2m anomaly and NH seasonal land/ocean PDFs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import xarray as xr
import yaml

from S1_peak_t2m_distribution import CONFIG, ROOT, SURFACES, STEM as CLASSIFICATION_STEM
from S2_ridge_frequency import FREQUENCY_STEM

STEM = 'NH_ridge_lifecycle_T2m_anomaly_land_ocean_summer_winter_pdf'
SERIES_STEM = 'NH_ridge_peakm5p7_Z500_LWA_ridge_T2m_timeseries'
QGPV_SERIES_STEM = 'NH_ridge_peakm5p7_QGPV_column_LWA_ridge_T2m_timeseries'
COLORS = {'land': '#278344', 'ocean': '#22669c'}
MONTHS = {'Summer': 'MJJAS', 'Winter': 'NDJFM'}


def extract(events, ridge, scope, t2m_path, variable, radius):
    daily = pd.read_csv(ridge/f'event_days_{scope}.csv', parse_dates=['date'],
                        usecols=['event_id', 'date', 'mask_observation', 'area_km2'])
    daily = daily.loc[daily.event_id.isin(events.event_id)].copy()
    assert not daily.duplicated(['date', 'event_id']).any()
    ids = events.set_index('event_id')
    daily_counts = daily.groupby('event_id').size().reindex(ids.index)
    np.testing.assert_array_equal(daily_counts, ids.duration_days)
    endpoints = daily.groupby('event_id').date.agg(['min', 'max']).reindex(ids.index)
    np.testing.assert_array_equal(endpoints['min'], ids.start)
    np.testing.assert_array_equal(endpoints['max'], ids.end)
    daily['event_index'] = ids.index.get_indexer(daily.event_id)
    by_date = dict(tuple(daily.groupby('date', sort=True)))
    dates = pd.DatetimeIndex(by_date)
    total = np.zeros(len(events))
    total_area = np.zeros(len(events))
    with xr.open_dataset(ridge/f'event_masks_{scope}.nc') as mask:
        lat, lon = mask.lat.values, mask.lon.values
        starts = mask.area_start.values
        ends = starts + mask.area_count.values
        pixels = mask.area_grid_index.values
        obs = daily.mask_observation.to_numpy()
        np.testing.assert_array_equal(mask.event_id.values[obs], daily.event_id)
        np.testing.assert_array_equal(mask.time.values[obs], daily.date.to_numpy())
    dy, dx = abs(lat[1]-lat[0]), abs(lon[1]-lon[0])
    edges = np.clip(lat[:, None] + [-dy/2, dy/2], -90, 90)
    bands = radius**2*np.deg2rad(dx)*np.diff(np.sin(np.deg2rad(edges)), axis=1).ravel()
    weights = np.repeat(bands, len(lon))
    with xr.open_dataset(t2m_path) as source:
        field = source[variable]
        assert field.units == 'K'
        chunk = field.encoding['chunksizes'][field.get_axis_num('time')]
        np.testing.assert_array_equal(field.lat.values, lat)
        np.testing.assert_array_equal(field.lon.values, lon)
        field = field.transpose('time', 'lat', 'lon')
        ix = pd.DatetimeIndex(field.time.values).get_indexer(dates)
        assert (ix >= 0).all()
        for block in np.unique(ix//chunk):
            start = block*chunk
            data = field.isel(time=slice(start, start+chunk)).to_numpy()
            missing = []
            for k in np.flatnonzero(ix//chunk == block):
                values = data[ix[k]-start].ravel()
                for row in by_date[dates[k]].itertuples():
                    obs = row.mask_observation
                    cells = pixels[starts[obs]:ends[obs]]
                    area = weights[cells]
                    anomalies = values[cells]
                    count = int(np.count_nonzero(~np.isfinite(anomalies)))
                    if count:
                        missing.append((row.event_id, str(row.date.date()), count))
                        continue
                    weight = area.sum()
                    np.testing.assert_allclose(weight, row.area_km2, rtol=1e-10)
                    total[row.event_index] += np.dot(area, anomalies)
                    total_area[row.event_index] += weight
            if missing:
                raise ValueError(f'Missing T2m on event days (event ID, date, cell count): {missing}')
            print(f'T2m block {block}: {(ix//chunk == block).sum()} dates', flush=True)
            del data
    assert np.all(total_area > 0)
    return events.assign(lifecycle_t2m_anomaly_K=total/total_area,
                         area_day_weight_km2_days=total_area)


def plot(samples, dest, series=None, seasons=MONTHS, event_counts=False):
    field = 'lifecycle_t2m_anomaly_K'
    values = samples[field].to_numpy()
    assert np.isfinite(values).all()
    bandwidth = np.sqrt(gaussian_kde(values).covariance[0, 0])
    support = np.linspace(values.min()-4*bandwidth, values.max()+4*bandwidth, 900)
    width = 10.5 if len(seasons) > 1 else 7.2
    fig = plt.figure(figsize=(width + (0.65 if event_counts else 0), 4 if series is None else 7),
                     layout='constrained')
    grid = fig.add_gridspec(1 if series is None else 2, len(seasons))
    left = fig.add_subplot(grid[0, 0])
    axes = [left] + [fig.add_subplot(grid[0, i], sharex=left, sharey=left)
                     for i in range(1, len(seasons))]
    for ax, (season, months) in zip(axes, seasons.items()):
        for surface in SURFACES:
            group = samples.loc[samples.season.eq(season) & samples.surface.eq(surface), field].to_numpy()
            kde = gaussian_kde(group, bw_method=bandwidth/group.std(ddof=1))
            density = kde(support)
            np.testing.assert_allclose(np.trapz(density, support), 1, atol=1e-4)
            color = COLORS[surface]
            mean = group.mean()
            ax.plot(support, density, lw=2, color=color,
                    label=f'{surface.capitalize()} (n = {len(group):,})')
            ax.axvline(mean, color=color, ls='--', lw=1.1)
            label_height = .84 if surface == 'land' else .72
            ax.annotate(f'Mean {mean:+.2f} K', xy=(mean, label_height),
                        xycoords=ax.get_xaxis_transform(), xytext=(4, 0),
                        textcoords='offset points', color=color, va='center', fontsize=8,
                        bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1, 'alpha': .85})
        ax.axvline(0, color='.45', ls='--', lw=.8)
        ax.set_title(f'{season} ({months})' if months else season)
        ax.set_xlabel('Lifetime ridge-area mean T2m anomaly (K)')
        ax.set_ylim(bottom=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
        ax.legend(loc='upper left', frameon=False, fontsize=8, handlelength=1.5)
    axes[0].set_ylabel('Probability density (K⁻¹)')
    title = ('Northern Hemisphere ridges · Area-weighted lifetime T2m anomaly\n'
             f'Gaussian KDE · Shared Scott bandwidth from pooled events: {bandwidth:.3f} K')
    if series is not None:
        title += '\nPeak-relative evolution uses tracked days only · T2m area-weighted over the full ridge'
    fig.suptitle(title)
    if series is not None:
        plot_evolution(fig, [fig.add_subplot(grid[1, i]) for i in range(len(seasons))], series,
                       seasons=seasons, event_counts=event_counts)
    fig.savefig(dest, dpi=200)
    plt.close(fig)


def plot_evolution(fig, axes, series, anchor='peak', domain_label='Ridge-area', seasons=MONTHS,
                   event_counts=False, lwa_metric=None, legend=True):
    twins = [ax.twinx() for ax in axes]
    for twin in twins[1:]:
        twin.sharey(twins[0])
    count_axes = [ax.twinx() for ax in axes] if event_counts else [None] * len(axes)
    if event_counts:
        counts = series.loc[series.season.isin(seasons), 'event_count'].to_numpy()
        assert np.isfinite(counts).all() and np.all(counts >= 0) and np.all(counts % 1 == 0)
        count_top = 1.1 * counts.max()
        assert count_top > 0
        for ax, count_axis in zip(axes, count_axes):
            count_axis.set_zorder(ax.get_zorder() - 1)
            ax.patch.set_visible(False)
            count_axis.spines[:].set_visible(False)
            count_axis.set_ylim(0, count_top)
            count_axis.tick_params(right=False, labelright=False)
        scale = count_axes[-1]
        scale.spines['right'].set_position(('outward', 48))
        scale.spines['right'].set_visible(True)
        scale.spines['right'].set_color('.45')
        scale.tick_params(right=True, labelright=True, labelsize=8, colors='.4')
        scale.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        scale.set_ylabel('Event count (bars)', color='.4')
    lags = np.sort(series.lag.unique())
    if lwa_metric is not None:
        lwa_field, lwa_ylabel, lwa_scale = lwa_metric
        lwa_label = 'QGPV column LWA'
    elif 'qgpv_lwa_sum_m_s' in series:
        lwa_field, lwa_label, lwa_scale = 'qgpv_lwa_sum_m_s', 'QGPV column LWA', 1e3
        lwa_ylabel = f'{domain_label} {lwa_label} sum (10³ m s⁻¹)'
    else:
        lwa_field, lwa_label, lwa_scale = 'z500_lwa_sum_m2', 'Z500-LWA', 1e11
        lwa_ylabel = f'{domain_label} {lwa_label} sum (10¹¹ m²)'
    for ax, twin, count_axis, (season, months) in zip(axes, twins, count_axes, seasons.items()):
        for offset, surface in zip((-.18, .18), SURFACES):
            data = series.loc[series.season.eq(season) & series.surface.eq(surface)].sort_values('lag')
            np.testing.assert_array_equal(data.lag, lags)
            color = COLORS[surface]
            if count_axis is not None:
                count_axis.bar(lags + offset, data.event_count, width=.34, color=color,
                               alpha=.23, linewidth=0)
            ax.plot(lags, data[lwa_field]/lwa_scale, 'o-', color=color, lw=1.6, ms=3,
                    label=f'{surface.capitalize()} {lwa_label}')
            twin.plot(lags, data.ridge_t2m_anomaly_K, 's--', color=color, lw=1.3, ms=3,
                      label=f'{surface.capitalize()} ridge · T2m')
        period = f'{season} ({months})' if months else season
        ax.set(title=f'{period} · {anchor.capitalize()}-relative evolution',
               xlabel=f'Days from ridge {anchor}',
               xticks=lags)
        ax.axvline(0, color='.5', ls=':', lw=.8)
        ax.grid(axis='y', alpha=.18)
    for ax in axes:
        ax.set_ylabel(lwa_ylabel)
    for twin in twins[:-1]:
        twin.tick_params(labelright=False)
    twins[-1].set_ylabel('T2m anomaly (K)')
    if legend:
        handles, labels = axes[0].get_legend_handles_labels()
        other, other_labels = twins[0].get_legend_handles_labels()
        fig.legend(handles+other, labels+other_labels, fontsize=8, ncol=4 if len(axes) > 1 else 2,
                   frameon=False, loc='outside lower center')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ridge-config', type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load((CONFIG/'AGUA_analysis_NH_peak_t2m.yaml').read_text())
    ridge_cfg = yaml.safe_load(args.ridge_config.read_text())
    scope = ridge_cfg['output']['directory']
    ridge = Path(ridge_cfg['output']['root'])/scope
    nh_scope = scope.replace('JRA3Q_', 'JRA3Q_NH_', 1)
    out = Path(cfg['input']['scratch_root'])/'AGUA_analysis'/nh_scope
    events_path = out/f'{FREQUENCY_STEM}_events.csv'
    if not events_path.exists():
        events_path = out/f'{CLASSIFICATION_STEM}_events.csv'
    events = pd.read_csv(events_path, parse_dates=['peak_date'])
    catalogue = pd.read_csv(ridge/f'events_{scope}.csv', parse_dates=['peak_date', 'start', 'end'],
                            usecols=['event_id', 'peak_date', 'hemisphere', 'start', 'end', 'duration_days'])
    samples = events.drop(columns='hemisphere').merge(
        catalogue, on=['event_id', 'peak_date'], how='left', validate='one_to_one')
    assert samples.hemisphere.eq(cfg['selection']['hemisphere']).all()
    t2m = yaml.safe_load((CONFIG/cfg['input']['t2m_source_config']).read_text())['input']['t2m_anomaly']
    result = extract(samples, ridge, scope, t2m, cfg['lifecycle_t2m']['variable'],
                     ridge_cfg['identification']['earth_radius_km'])
    dest = ROOT/'figs/AGUA_analysis'/nh_scope/f'{STEM}.png'
    series_path = out/f'{QGPV_SERIES_STEM}.csv'
    if not series_path.exists():
        series_path = out/f'{SERIES_STEM}.csv'
    series = pd.read_csv(series_path) if series_path.exists() else None
    plot(result, dest, series=series, event_counts=series is not None and 'event_count' in series)
    result.to_csv(out/f'{STEM}_events.csv', index=False)
    print(result.groupby(['season', 'surface']).lifecycle_t2m_anomaly_K.agg(['count', 'mean', 'median']))
    print(dest)


if __name__ == '__main__':
    main()
