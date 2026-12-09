"""Seasonal land/ocean ridge-area QGPV LWA state and eight budget terms."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S1_peak_t2m_distribution import CONFIG, ROOT, SURFACES
from S4_lifecycle_t2m_pdfs import COLORS, MONTHS, QGPV_SERIES_STEM, SERIES_STEM
from S5_peak_ridge_evolution import grid_cell_areas

STEM = 'NH_ridge_peakm5p7_QGPV_column_LWA_budget_land_ocean'
CLOSURE_STEM = 'NH_ridge_peakm5p7_QGPV_LWA_budget_closure'
RESIDUAL = 'residual_m_s_day'
GROUPS = ['season', 'surface', 'lag']
SUMMER_HEATMAP_BOUND = 1.8
RIDGE_EXTREME_BOX_HALF_WIDTH = 15
T2M_ANOMALY = 'ridge_t2m_anomaly_K'
T2M_COLOR = '#a83417'
TERMS = {
    'F_div_column': ('Zonal flux convergence', '#b84c0c', '-'),
    'Fm_div_column': ('Meridional momentum flux', '#8c5f43', '--'),
    'Fh_div_column': ('Lower-boundary heat flux', '#7644a3', '-'),
    'dAdt_CNVHR_column': ('Convective heating', '#ba3d3b', '-'),
    'dAdt_LRGHR_column': ('Large-scale condensation', '#2377a8', '-'),
    'dAdt_VDFHR_column': ('Vertical diffusion', '#39834d', '-'),
    'dAdt_TTSWR_column': ('Shortwave heating', '#a76900', ':'),
    'dAdt_TTLWR_column': ('Longwave heating', '#267f81', '--'),
}


RADIATION_COMPONENTS = ('dAdt_TTSWR_column', 'dAdt_TTLWR_column')
PLOT_TERMS = {name: style for name, style in TERMS.items() if name not in RADIATION_COMPONENTS}
PLOT_TERMS['radiation'] = ('Radiation heating', '#267f81', '--')
PLOT_TERMS[RESIDUAL] = ('Residual (fixed mask)', '#292929', (0, (5, 2.2)))


def with_radiation(data):
    shortwave, longwave = RADIATION_COMPONENTS
    return data.assign(radiation=data[shortwave]+data[longwave])


def with_residual(summary, path):
    """Join the fixed-mask event-day residual on the budget composite's samples."""
    fields = ['LWA_column', *TERMS]
    closure = pd.read_csv(path, usecols=[
        *GROUPS, 'event_id', *fields, 'observed_fixed_m_s_day', RESIDUAL])
    if closure.duplicated(['event_id', 'lag']).any():
        raise ValueError('The closure table has duplicate event-day samples')
    if not np.isfinite(closure[[*fields, 'observed_fixed_m_s_day', RESIDUAL]]).all().all():
        raise ValueError('The closure table contains missing values')
    np.testing.assert_allclose(closure[RESIDUAL],
                               closure.observed_fixed_m_s_day-closure[list(TERMS)].sum(axis=1),
                               rtol=1e-12, atol=1e-9)
    grouped = closure.groupby(GROUPS)
    pd.testing.assert_index_equal(grouped.size().index, summary.index)
    np.testing.assert_array_equal(grouped.size(), summary.event_count)
    np.testing.assert_allclose(grouped[fields].mean(), summary[fields], rtol=1e-12, atol=1e-9)
    return summary.assign(**{RESIDUAL: grouped[RESIDUAL].mean()})


def extract(daily, ridge, scope, budget, variables=None):
    by_day = daily.groupby('date', sort=True).indices
    dates = pd.DatetimeIndex(by_day)
    months = dates.to_period('M')
    with xr.open_dataset(ridge/f'event_masks_{scope}.nc') as masks:
        obs = daily.mask_observation.to_numpy()
        np.testing.assert_array_equal(masks.event_id.values[obs], daily.event_id)
        np.testing.assert_array_equal(masks.time.values[obs], daily.date.to_numpy())
        starts = masks.area_start.values[obs]
        ends = starts + masks.area_count.values[obs]
        lat, lon = masks.lat.values, masks.lon.values
        pixels = masks.area_grid_index.values
    cells = {day: np.concatenate([pixels[starts[i]:ends[i]] for i in indices])
             for day, indices in by_day.items()}
    offsets = {day: np.r_[0, np.cumsum((ends-starts)[indices])[:-1]]
               for day, indices in by_day.items()}
    root = Path(budget['budget_root'])
    data = {}
    issues = []
    if variables is None:
        variables = ('LWA_column', *TERMS)
    for name in variables:
        sums = np.full(len(daily), np.nan)
        state = name == 'LWA_column'
        with xr.open_dataset(root/f"{name}_{budget['budget_period']}.nc") as ds:
            field = ds[name].transpose('time', 'lat', 'lon')
            assert field.units == ('m s-1' if state else 'm s-2')
            np.testing.assert_array_equal(field.lat, lat)
            np.testing.assert_array_equal(field.lon, lon)
            assert dates.isin(field.time.values).all()
            for month in months.unique():
                wanted = dates[months == month]
                for day, grid in zip(wanted, field.sel(time=wanted).to_numpy()):
                    patch = grid.ravel()[cells[day]]
                    if not np.isfinite(patch).all():
                        bad = np.add.reduceat(~np.isfinite(patch), offsets[day])
                        for i, n in zip(by_day[day], bad):
                            if n:
                                issues.append((name, int(daily.event_id.iloc[i]), str(day.date()), int(n)))
                    sums[by_day[day]] = np.add.reduceat(patch, offsets[day], dtype=np.float64)
        data[name] = sums if state else sums*86400
        print(name, 'complete', flush=True)
    if issues:
        audit = pd.DataFrame(issues, columns=['variable', 'event_id', 'date', 'missing_cells'])
        print(audit.groupby('variable').agg(event_days=('date', 'size'),
              events=('event_id', 'nunique'), min_missing=('missing_cells', 'min'),
              max_missing=('missing_cells', 'max')), flush=True)
        raise ValueError(f'{audit.event_id.nunique()} events contain missing source values')
    assert all(np.isfinite(values).all() for values in data.values())
    return daily.assign(**data)


def plot(summary, season, dest):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5), sharex=True, sharey=True, layout='constrained')
    twins = [ax.twinx() for ax in axes]
    twins[1].sharey(twins[0])
    for ax, twin, surface in zip(axes, twins, SURFACES):
        data = summary.xs((season, surface)).sort_index()
        data = with_radiation(data)
        for column, (label, color, linestyle) in PLOT_TERMS.items():
            if column in data:
                ax.plot(data.index, data[column]/1e3, color=color, label=label, ls=linestyle,
                        lw=2.2 if column == RESIDUAL else 1.5)
        twin.plot(data.index, data.LWA_column/1e3, 'o-', color='black',
                  label='Total QGPV column LWA (right axis)', lw=1.8, ms=3.2)
        ax.axhline(0, color='.62', lw=.7)
        ax.axvline(0, color='.45', lw=.8, ls=':')
        ax.grid(axis='y', alpha=.2)
        ax.set(xticks=data.index, xlabel='Days from ridge peak',
               title=f'{surface.capitalize()} ridges · Day 0 n = {int(data.loc[0, "event_count"]):,}')
    axes[0].set_ylabel('Ridge-area tendency sums (10³ m s⁻¹ day⁻¹)')
    twins[0].tick_params(labelright=False)
    twins[-1].set_ylabel('Ridge-area LWA sum (10³ m s⁻¹)')
    handles, labels = axes[0].get_legend_handles_labels()
    state, state_labels = twins[0].get_legend_handles_labels()
    fig.legend(handles+state, labels+state_labels, fontsize=8, ncol=3,
               loc='outside lower center', frameon=False)
    fig.suptitle(f'NH {season.lower()} ({MONTHS[season]}) · QGPV column LWA budget\n'
                 'Peak-day alignment · Daily tracked ridge area')
    fig.savefig(dest, dpi=190)
    plt.close(fig)


HEATING_TERMS = {
    'dAdt_CNVHR_column': 'Convective heating',
    'dAdt_LRGHR_column': 'Large-scale condensation heating',
    'dAdt_VDFHR_column': 'Vertical diffusion heating',
    'Fh_div_column': 'Surface eddy heat flux',
}


def extract_fixed_peak_box_budget(events, budget, half_width, terms=HEATING_TERMS, *,
                                  polar_singular_terms=(), lags=range(-5, 8)):
    daily = events[['end']].reset_index().merge(pd.DataFrame({'lag': lags}), how='cross')
    daily['date'] = daily.end + pd.to_timedelta(daily.lag, unit='D')
    by_date = daily.groupby('date', sort=True).indices
    dates = pd.DatetimeIndex(by_date)
    months = dates.to_period('M')
    root = Path(budget['budget_root'])
    for term in terms:
        path = root/f"{term}_{budget['budget_period']}.nc"
        with xr.open_dataset(path) as source:
            field = source[term].transpose('time', 'lat', 'lon')
            assert field.units == 'm s-2'
            assert dates.isin(field.time.values).all()
            if term == next(iter(terms)):
                lat, lon = field.lat.values, field.lon.values
                area = grid_cell_areas(lat, lon, 6371.)
                boxes = {}
                for event in events.itertuples():
                    dx = (lon-event.peak_core_centroid_lon+180) % 360 - 180
                    dy = lat-event.peak_core_centroid_lat
                    ix = np.flatnonzero((dx >= -half_width) & (dx < half_width))
                    iy = np.flatnonzero((dy >= -half_width) & (dy < half_width))
                    cells = (iy[:, None]*len(lon)+ix).ravel()
                    assert len(cells)
                    boxes[event.Index] = cells, area[cells]/area[cells].sum()
            else:
                np.testing.assert_array_equal(field.lat, lat)
                np.testing.assert_array_equal(field.lon, lon)
            term_boxes = boxes
            if term in polar_singular_terms:
                term_boxes = {}
                affected = set()
                for event, (cells, weights) in boxes.items():
                    valid = np.abs(lat[cells//len(lon)]) < 90
                    assert valid.any()
                    if not valid.all():
                        affected.add(event)
                    term_boxes[event] = cells[valid], weights[valid]/weights[valid].sum()
                print(term, 'polar coordinates excluded for', len(affected), 'events and',
                      int(daily.event_id.isin(affected).sum()), 'event-days', flush=True)
            values = np.full(len(daily), np.nan)
            missing_days = 0
            for month in months.unique():
                days = dates[months == month]
                for date, grid in zip(days, field.sel(time=days).to_numpy()):
                    flat = grid.ravel()
                    for row in by_date[date]:
                        cells, weights = term_boxes[daily.event_id.iat[row]]
                        patch = flat[cells]
                        if not np.isfinite(patch).all():
                            missing_days += 1
                            continue
                        values[row] = patch @ weights * 86400
            if missing_days:
                raise ValueError(f'{term}: {missing_days} event-days contain missing grid cells')
            daily[term] = values
            print(term, 'complete', flush=True)
    assert np.isfinite(daily[list(terms)]).all().all()
    return daily


def plot_heatwave_budget(events, dest, heatwave_ridge_ids, budget, half_width=15):
    daily = extract_fixed_peak_box_budget(events, budget, half_width)
    daily['with_heatwave'] = daily.event_id.isin(heatwave_ridge_ids)

    suffix = '' if half_width == 15 else f'_lonpm{half_width}_latpm{half_width}'
    path = dest/f'a_Fig4_NH_ridge_endm5p7_QGPV_column_LWA_budget_without_with_heatwave_summer{suffix}.png'
    groups = [('Without heatwave', daily.loc[~daily.with_heatwave]),
              ('With heatwave', daily.loc[daily.with_heatwave])]
    draw_heating_comparison(groups, path, 'end', 'Area-mean LWA tendency (m s⁻¹ day⁻¹)',
                            f'Fixed ridge peak-day center · ±{half_width}° lon/lat',
                            resample_size=groups[0][1].event_id.nunique())


def draw_heating_comparison(groups, path, anchor, ylabel, domain_label, scale=1, resample_size=None,
                            last_lag=7, period='summer (MJJAS)', styles=None):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), sharex=True, sharey=True, layout='constrained')
    rng = np.random.default_rng(20261202)
    rounds = 2000
    if styles is None:
        styles = {term: (label, *TERMS[term][1:]) for term, label in HEATING_TERMS.items()}
    for ax, (label, sample) in zip(axes, groups):
        means = sample.groupby('lag')[list(styles)].mean()/scale
        np.testing.assert_array_equal(means.index, np.arange(-5, last_lag+1))
        count = sample.loc[sample.lag.eq(0), 'event_id'].nunique()
        if resample_size is not None:
            trajectories = sample.pivot(index='event_id', columns='lag', values=list(styles))
            columns = pd.MultiIndex.from_product([styles, means.index])
            trajectories = trajectories.reindex(columns=columns).to_numpy()/scale
            assert np.isfinite(trajectories).all()
            n = len(trajectories)
            weights = rng.multinomial(resample_size, np.full(n, 1/n), size=rounds)
            draws = (weights @ trajectories/resample_size).reshape(rounds, len(styles), len(means))
            intervals = dict(zip(styles, np.percentile(draws, [2.5, 97.5], axis=0).transpose(1, 0, 2)))
            print(f'{label}: {rounds:,} bootstrap resamples of {resample_size:,} from {n:,} ridges', flush=True)
        for term, (term_label, color, linestyle) in styles.items():
            if resample_size is not None:
                ax.fill_between(means.index, *intervals[term], color=color, alpha=.17, linewidth=0)
            ax.plot(means.index, means[term], color=color, ls=linestyle, lw=1.6, label=term_label)
        ax.axhline(0, color='.62', lw=.7)
        ax.axvline(0, color='.45', lw=.8, ls=':')
        ax.grid(axis='y', alpha=.2)
        ax.set(xticks=means.index, xlabel=f'Days from ridge {anchor}', title=f'{label} · n = {count:,}')
        print(label, f'{count:,} Day 0 ridges', flush=True)
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=2, frameon=False)
    if resample_size is not None:
        domain_label += f'\nPointwise 95% bootstrap range · {rounds:,} resamples of {resample_size:,} events per group'
    fig.suptitle(f'NH {period} · QGPV column LWA tendencies\n{domain_label}')
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=190)
    plt.close(fig)
    print(path, flush=True)


def rank_summer_peak_temperature(cfg, out, *, width=None):
    box_cfg = yaml.safe_load((CONFIG/'AGUA_analysis_summer_ridge_peak_box_timeseries.yaml').read_text())
    sources = yaml.safe_load((CONFIG/cfg['input']['t2m_source_config']).read_text())['input']
    events = pd.read_csv(out/'NH_ridge_day_frequency_land_ocean_summer_winter_events.csv',
                         parse_dates=['peak_date'])
    events = events.loc[events.hemisphere.eq(box_cfg['region'])
                        & events.peak_date.dt.month.isin(box_cfg['peak_months'])].reset_index(drop=True)
    if width is None:
        width = box_cfg['box_half_width_degrees']
    return rank_peak_temperature(events, sources['t2m_anomaly'], width)


def rank_peak_temperature(events, source, width, variable='t2m_anomaly', score_column='score'):
    scores = np.full(len(events), np.nan)
    with xr.open_dataset(source) as ds:
        field = ds[variable].sortby('lat').transpose('time', 'lat', 'lon')
        assert field.units == 'K'
        lat, lon = field.lat.values, field.lon.values
        areas = grid_cell_areas(lat, lon, 6371.)
        calendar = pd.DatetimeIndex(field.time.values)
        dates = calendar.get_indexer(events.peak_date)
        assert (dates >= 0).all()
        chunk = field.encoding['chunksizes'][field.get_axis_num('time')]
        for block in np.unique(dates//chunk):
            start = block*chunk
            grids = field.isel(time=slice(start, start+chunk)).to_numpy()
            for i in np.flatnonzero(dates//chunk == block):
                event = events.iloc[i]
                dx = (lon-event.peak_core_centroid_lon+180) % 360 - 180
                dy = lat-event.peak_core_centroid_lat
                ix = np.flatnonzero((dx >= -width['lon']) & (dx < width['lon']))
                iy = np.flatnonzero((dy >= -width['lat']) & (dy < width['lat']))
                cells = (iy[:, None]*len(lon)+ix).ravel()
                values = grids[dates[i]-start].ravel()[cells]
                scores[i] = values @ (areas[cells]/areas[cells].sum())
    invalid = ~np.isfinite(scores)
    if invalid.any():
        raise ValueError(f'Nonfinite peak {variable} values for {invalid.sum():,} of {len(events):,} ridges')
    return events.assign(**{score_column: scores}).sort_values([score_column, 'event_id'])



def rank_annual_peak_temperature(cfg, out, ridge, scope):
    from S7_annual_ridge_t2m import STEM as ANNUAL_STEM

    cohort = out/f'{ANNUAL_STEM}_cohort.csv'
    if not cohort.exists():
        cohort = out/f'{ANNUAL_STEM}_events.csv'
    events = pd.read_csv(cohort, usecols=['event_id', 'peak_date', 'hemisphere'], parse_dates=['peak_date'])
    columns = ['event_id', 'peak_date', 'peak_core_centroid_lat', 'peak_core_centroid_lon']
    centers = pd.read_csv(ridge/f'events_{scope}.csv', usecols=columns, parse_dates=['peak_date'])
    events = events.merge(centers, on=['event_id', 'peak_date'], validate='one_to_one', how='left')
    assert events.hemisphere.eq('NH').all()
    assert np.isfinite(events[columns[-2:]]).all().all()
    rank_cfg = yaml.safe_load((CONFIG/'AGUA_analysis_summer_ridge_peak_box_timeseries.yaml').read_text())
    source = yaml.safe_load((CONFIG/cfg['input']['t2m_source_config']).read_text())['input']
    return rank_peak_temperature(events, source['t2m_anomaly'], rank_cfg['box_half_width_degrees'])


def annual_extreme_budget(cfg, ranked, ridge, scope):
    selected = pd.concat([ranked.head(100), ranked.tail(100)], ignore_index=True)
    assert len(selected) == 200 and selected.event_id.is_unique
    daily = pd.read_csv(ridge/f'event_days_{scope}.csv', parse_dates=['date'],
                        usecols=['event_id', 'date', 'mask_observation'])
    daily = daily.merge(selected[['event_id', 'peak_date']], on='event_id', validate='many_to_one')
    daily['lag'] = (daily.date - daily.peak_date).dt.days
    daily = daily.loc[daily.lag.between(*cfg['peak_evolution']['lags_days'])].reset_index(drop=True)
    assert not daily.duplicated(['event_id', 'lag']).any() and daily.lag.eq(0).sum() == len(selected)
    print(f'{len(ranked):,} annual NH ridge events ranked · {len(daily):,} selected event-days', flush=True)
    budget = yaml.safe_load((CONFIG/cfg['peak_lwa_budget']['source_config']).read_text())['input']
    return extract(daily, ridge, scope, budget, variables=HEATING_TERMS)


def plot_temperature_extremes(cfg, out, dest, ridge, scope, end_aligned=False, half_width=15, annual=False):
    if annual:
        ranked = rank_annual_peak_temperature(cfg, out, ridge, scope)
        daily = annual_extreme_budget(cfg, ranked, ridge, scope)
    else:
        ranked = rank_summer_peak_temperature(cfg, out)
    if end_aligned:
        selected = pd.concat([ranked.head(100), ranked.tail(100)]).set_index('event_id')
        ends = pd.read_csv(ridge/f'events_{scope}.csv', usecols=['event_id', 'end'], parse_dates=['end'])
        selected = selected.join(ends.set_index('event_id'), validate='one_to_one')
        assert selected.end.notna().all()
        budget = yaml.safe_load((CONFIG/cfg['peak_lwa_budget']['source_config']).read_text())['input']
        daily = extract_fixed_peak_box_budget(selected, budget, half_width)
    elif not annual:
        daily = pd.read_csv(out/f'{CLOSURE_STEM}_event_days.csv', usecols=[*GROUPS, 'event_id', *HEATING_TERMS])
        daily = daily.loc[daily.season.eq('Summer')]
        assert not daily.duplicated(['event_id', 'lag']).any()
        reference = pd.read_csv(out/f'{STEM}.csv').set_index(GROUPS).xs('Summer')
        grouped = daily.groupby(['surface', 'lag'])
        np.testing.assert_array_equal(grouped.size(), reference.event_count)
        np.testing.assert_allclose(grouped[list(HEATING_TERMS)].mean(), reference[list(HEATING_TERMS)],
                                   rtol=1e-12, atol=1e-9)
    groups = []
    for label, cohort in [('Coldest', ranked.head(100)), ('Hottest', ranked.tail(100))]:
        sample = daily.loc[daily.event_id.isin(cohort.event_id)]
        assert sample.loc[sample.lag.eq(0), 'event_id'].nunique() == 100
        print(label, 'peak-day T2m anomaly range (K)', cohort.score.min(), cohort.score.max(), flush=True)
        groups.append((label, sample))
    window = 'endm5p7' if end_aligned else 'peakm5p7'
    suffix = f'_lonpm{half_width}_latpm{half_width}' if end_aligned else ''
    season = 'annual' if annual else 'summer'
    path = dest/f'a_Fig4_NH_ridge_{window}_QGPV_column_LWA_budget_coldest100_hottest100_{season}{suffix}.png'
    if end_aligned:
        draw_heating_comparison(groups, path, 'end', 'Area-mean LWA tendency (m s⁻¹ day⁻¹)',
                                f'Fixed ridge peak-day center · ±{half_width}° lon/lat · Ranked by peak-day T2m anomaly',
                                resample_size=groups[0][1].event_id.nunique())
    else:
        draw_heating_comparison(groups, path, 'peak', 'Ridge-area tendency sums (10³ m s⁻¹ day⁻¹)',
                                'Daily tracked ridge area · Ranked by peak-day T2m anomaly', scale=1e3,
                                period='annual' if annual else 'summer (MJJAS)')


def plot_surface_end_budget(cfg, out, dest, ridge, scope, half_width):
    from S2_ridge_frequency import FREQUENCY_STEM

    events = pd.read_csv(out/f'{FREQUENCY_STEM}_events.csv', parse_dates=['peak_date']).set_index('event_id')
    events = events.loc[events.hemisphere.eq('NH') & events.peak_date.dt.month.isin([5, 6, 7, 8, 9])]
    assert events.index.is_unique and events.surface.isin(SURFACES).all()
    ends = pd.read_csv(ridge/f'events_{scope}.csv', usecols=['event_id', 'end'], parse_dates=['end'])
    events = events.join(ends.set_index('event_id'), validate='one_to_one')
    assert events.end.ge(events.peak_date).all()
    budget = yaml.safe_load((CONFIG/cfg['peak_lwa_budget']['source_config']).read_text())['input']
    daily = extract_fixed_peak_box_budget(events, budget, half_width)
    daily['surface'] = daily.event_id.map(events.surface)
    groups = [(surface.capitalize(), daily.loc[daily.surface.eq(surface)]) for surface in ('ocean', 'land')]
    n = min(sample.event_id.nunique() for _, sample in groups)
    path = dest/(f'a_Fig4_NH_ridge_endm5p7_QGPV_column_LWA_budget_ocean_land_summer'
                 f'_lonpm{half_width}_latpm{half_width}.png')
    draw_heating_comparison(groups, path, 'end', 'Area-mean LWA tendency (m s⁻¹ day⁻¹)',
                            f'Fixed ridge peak-day center · ±{half_width}° lon/lat', resample_size=n)


def plot_heatmaps(summary, seasons, dest, *, first_row_only=False):
    summary = with_radiation(summary.loc[list(seasons)])
    combined = len(seasons) > 1
    panels = [(season, surface) for season in seasons for surface in SURFACES]
    terms = [name for name in PLOT_TERMS if name in summary]
    bounds = {
        season: SUMMER_HEATMAP_BOUND if season == 'Summer'
        else np.ceil(summary.xs(season)[terms].abs().to_numpy().max()/500)/2
        for season in seasons
    }
    assert all(np.isfinite(bound) and bound > 0 for bound in bounds.values())
    meshes = {}
    if first_row_only:
        fig, axes = plt.subplots(1, len(panels), figsize=(19, 3.4),
                                 squeeze=False, layout='constrained')
    else:
        fig, axes = plt.subplots(2, len(panels), figsize=(19, 7.2) if combined else (11.7, 6.8),
                                 sharex='col', layout='constrained',
                                 gridspec_kw={'height_ratios': [1, 1.6]})
    temperature_axes = []
    nterms = len(terms)
    for j, (season, surface) in enumerate(panels):
        upper = axes[0, j]
        if j % len(SURFACES):
            upper.sharey(axes[0, j - j % len(SURFACES)])
        data = summary.xs((season, surface)).sort_index()
        lags = data.index.to_numpy()
        upper.plot(lags, data.LWA_column/1e3, 'o-', color=COLORS[surface], lw=1.8, ms=3.5)
        if T2M_ANOMALY in data:
            temperature = upper.twinx()
            if temperature_axes:
                temperature.sharey(temperature_axes[0])
            temperature_axes.append(temperature)
            temperature.plot(lags, data[T2M_ANOMALY], 's--', color=T2M_COLOR, lw=1.5, ms=3)
            last_panel = j == len(panels)-1
            temperature.tick_params(axis='y', right=last_panel, labelright=last_panel, colors=T2M_COLOR)
            if last_panel:
                temperature.set_ylabel('Ridge T2m anomaly (K)', color=T2M_COLOR)
        upper.axvline(0, color='.45', ls='--', lw=.8)
        upper.grid(axis='y', alpha=.22)
        panel_season = f'{season} ({MONTHS[season]}) · ' if combined else ''
        upper.set_title(f'{panel_season}{surface.capitalize()} ridges · Day 0 n = {int(data.loc[0, "event_count"]):,}')
        if j % len(SURFACES) == 0:
            upper.set_ylabel('QGPV column LWA sum\n(10³ m s⁻¹)')
        else:
            upper.tick_params(axis='y', labelleft=False)
        if first_row_only:
            upper.set(xlabel='Days from ridge peak', xticks=lags)
            upper.set_xlim(lags[0]-.5, lags[-1]+.5)
            continue
        lower = axes[1, j]
        if j:
            lower.sharey(axes[1, 0])
        bound = bounds[season]
        meshes[season] = lower.pcolormesh(
            np.r_[lags-.5, lags[-1]+.5], np.arange(nterms+1)-.5, data[terms].to_numpy().T/1e3,
            cmap='RdBu_r', vmin=-bound, vmax=bound, shading='flat',
            edgecolors='white', linewidth=.35)
        lower.axvline(0, color='.25', ls='--', lw=.8)
        if RESIDUAL in terms:
            lower.axhline(terms.index(RESIDUAL)-.5, color='.4', lw=.8)
        lower.set(ylim=(nterms-.5, -.5), yticks=np.arange(nterms),
                  xlabel='Days from ridge peak', xticks=lags)
        if j == 0:
            lower.set_yticklabels([PLOT_TERMS[name][0] for name in terms])
        else:
            lower.tick_params(axis='y', labelleft=False, left=False)
    for i, season in enumerate([] if first_row_only else seasons):
        colorbar_options = {}
        if season == 'Summer':
            bound = bounds[season]
            colorbar_options.update(extend='both', ticks=np.linspace(-bound, bound, 7))
        if combined:
            colorbar_options.update(location='bottom', pad=.07, extend='both')
        first_col = i*len(SURFACES)
        fig.colorbar(meshes[season], ax=list(axes[1, first_col:first_col+len(SURFACES)]), shrink=.83,
                     label='LWA tendency sum (10³ m s⁻¹ day⁻¹)', **colorbar_options)
    region = 'NH' if combined else f'NH {season.lower()} ({MONTHS[season]})'
    topic = 'QGPV column LWA and ridge T2m lifecycle' if first_row_only else 'QGPV column LWA lifecycle and budget'
    fig.suptitle(f'{region} · {topic}\n'
                 'Daily tracked ridge area · Day 0 = ridge peak')
    if combined:
        fig.savefig(dest, dpi=190, bbox_inches='tight', pad_inches=.25)
    else:
        fig.savefig(dest, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ridge-config', type=Path, required=True)
    parser.add_argument('--heatmaps', action='store_true', help='Render only heatmaps from the saved composite')
    parser.add_argument('--with-residual', action='store_true',
                        help='Render plots from the saved composite and fixed-mask event-day closure')
    parser.add_argument('--combined-heatmaps', action='store_true',
                        help='Render summer and winter heatmaps together from the saved composite')
    parser.add_argument('--first-row-only', action='store_true',
                        help='Save only the upper lifecycle panels of the combined figure')
    parser.add_argument('--season', choices=[s.lower() for s in MONTHS], help='Render only the selected season')
    extremes = parser.add_mutually_exclusive_group()
    extremes.add_argument('--temperature-extremes', action='store_true')
    extremes.add_argument('--annual-temperature-extremes', action='store_true',
                          help='Draw the annual coldest and hottest 100 peak-aligned budgets')
    parser.add_argument('--ridge-end', action='store_true')
    parser.add_argument('--budget-half-width', type=int, choices=(10, 15), default=15)
    parser.add_argument('--surface-end-budget', action='store_true')
    args = parser.parse_args()
    if args.ridge_end and not args.temperature_extremes:
        parser.error('--ridge-end requires --temperature-extremes')
    if args.first_row_only and not args.combined_heatmaps:
        parser.error('--first-row-only requires --combined-heatmaps')
    if args.combined_heatmaps and args.season:
        parser.error('--combined-heatmaps uses both seasons')
    cfg = yaml.safe_load((CONFIG/'AGUA_analysis_NH_peak_t2m.yaml').read_text())
    rc = yaml.safe_load(args.ridge_config.read_text())
    scope = rc['output']['directory']
    nh = scope.replace('JRA3Q_', 'JRA3Q_NH_', 1)
    ridge = Path(rc['output']['root'])/scope
    out = Path(cfg['input']['scratch_root'])/'AGUA_analysis'/nh
    dest = ROOT/'figs/AGUA_analysis'/nh
    if args.surface_end_budget:
        plot_surface_end_budget(cfg, out, dest, ridge, scope, args.budget_half_width)
        return
    if args.temperature_extremes or args.annual_temperature_extremes:
        plot_temperature_extremes(cfg, out, dest, ridge, scope, end_aligned=args.ridge_end,
                                  half_width=args.budget_half_width, annual=args.annual_temperature_extremes)
        return
    seasons = [season for season in MONTHS if args.season in (None, season.lower())]
    if args.heatmaps or args.with_residual or args.combined_heatmaps:
        summary = pd.read_csv(out/f'{STEM}.csv').set_index(GROUPS).sort_index()
        if args.with_residual:
            summary = with_residual(summary, out/f'{CLOSURE_STEM}_event_days.csv')
        if args.combined_heatmaps:
            temperature = pd.read_csv(out/f'{QGPV_SERIES_STEM}.csv').set_index(GROUPS).sort_index()
            pd.testing.assert_index_equal(summary.index, temperature.index)
            np.testing.assert_array_equal(summary.event_count, temperature.event_count)
            np.testing.assert_allclose(summary.LWA_column, temperature.qgpv_lwa_sum_m_s, rtol=1e-12)
            missing = (~np.isfinite(temperature[T2M_ANOMALY])).sum()
            if missing:
                raise ValueError(f'T2m anomaly contains {missing} non-finite composite values')
            summary = summary.join(temperature[T2M_ANOMALY])
            suffix = '_first_row' if args.first_row_only else ''
            path = dest/f'{STEM}_summer_winter_heatmaps{suffix}.png'
            plot_heatmaps(summary, seasons, path, first_row_only=args.first_row_only)
            print(path)
            return
        for season in seasons:
            if not args.heatmaps:
                path = dest/f'{STEM}_{season.lower()}.png'
                plot(summary, season, path)
                print(path)
            path = dest/f'{STEM}_{season.lower()}_heatmap.png'
            plot_heatmaps(summary, [season], path)
            print(path)
        return
    daily = pd.read_csv(out/f'{SERIES_STEM}_event_days.csv', parse_dates=['date'],
                        usecols=['event_id', 'date', 'lag', 'season', 'surface', 'mask_observation'])
    assert not daily.duplicated(['event_id', 'lag']).any()
    budget = yaml.safe_load((CONFIG/cfg['peak_lwa_budget']['source_config']).read_text())['input']
    data = extract(daily, ridge, scope, budget)
    columns = ['LWA_column', *TERMS]
    grouped = data.groupby(GROUPS)
    summary = grouped[columns].mean().assign(event_count=grouped.size())
    lo, hi = cfg['peak_evolution']['lags_days']
    for _, group in summary.groupby(level=['season', 'surface']):
        np.testing.assert_array_equal(group.index.get_level_values('lag'), np.arange(lo, hi+1))
    old = pd.read_csv(out/f'{QGPV_SERIES_STEM}.csv').set_index(GROUPS).sort_index()
    np.testing.assert_array_equal(summary.index, old.index)
    np.testing.assert_array_equal(summary.event_count, old.event_count)
    np.testing.assert_allclose(summary.LWA_column, old.qgpv_lwa_sum_m_s, rtol=1e-12)
    for season in seasons:
        path = dest/f'{STEM}_{season.lower()}.png'
        plot(summary, season, path)
        print(path, flush=True)
    summary.to_csv(out/f'{STEM}.csv')


if __name__ == '__main__':
    main()
