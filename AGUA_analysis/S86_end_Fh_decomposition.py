"""End-aligned Fh split and all-season NH ridge delta-Fh1 scatter."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S5_peak_ridge_evolution import grid_cell_areas
from S8_ridge_budget import CONFIG, settings
from S17_peak_lwa_budget import (
    HEATING_TERMS, TERMS, draw_heating_comparison, extract_fixed_peak_box_budget, rank_peak_temperature)
from S85_plot_peak_Fh_decomposition import F0, F1, F2, FH, LAT, LON

HALF_WIDTH = 15
DELTA_LAG = 2
PERIOD = ('1980-01-01', '2025-12-31')
END_STEM = 'a_Fig4_NH_ridge_endm5p7_QGPV_column_LWA_budget_coldest100_hottest100_summer_lonpm15_latpm15_Fh_decomposition'
SCATTER_STEM = 'NH_all_ridge_endp2_minus_endm2_Fh1_vs_peak_T2m_anomaly_colored_by_T2m'


def box_weights(events, half_width=HALF_WIDTH):
    areas = grid_cell_areas(LAT, LON, 6371.)
    boxes = {}
    for e in events.itertuples():
        dy = LAT-e.peak_core_centroid_lat
        dx = (LON-e.peak_core_centroid_lon+180) % 360-180
        y = np.flatnonzero((dy >= -half_width) & (dy < half_width))
        x = np.flatnonzero((dx >= -half_width) & (dx < half_width))
        cells = (y[:, None]*len(LON)+x).ravel()
        assert cells.size
        boxes[e.event_id] = (cells, areas[cells]/areas[cells].sum())
    return boxes


def read_year(rows, boxes, state):
    out = np.full((len(rows), 2), np.nan)
    missing = np.zeros(len(rows), dtype='int32')
    for day, idx in rows.groupby('date').indices.items():
        path = state/str(day.year)/f'theta_Fh_decomposition_JRA3Q_{day:%Y%m%d}_6hourly_1p25deg_AS.nc'
        with Dataset(path) as source:
            assert source.complete == 1 and source.daily_date == day.strftime('%Y-%m-%d')
            np.testing.assert_array_equal(source['lat'][:], LAT)
            np.testing.assert_array_equal(source['lon'][:], LON)
            assert all(source[key].units == 'm s-2' for key in FH)
            fields = np.stack([np.ma.asarray(source[key][:], dtype='float64').filled(np.nan).ravel() for key in FH])
        for i in idx:
            cells, weights = boxes[rows.event_id.iat[i]]
            patch = fields[:, cells]
            missing[i] = (~np.isfinite(patch).all(axis=0)).sum()
            if missing[i] == 0:
                out[i] = patch @ weights * 86400
    return pd.DataFrame({F1: out[:, 0], F2: out[:, 1], 'missing_box_cells': missing}, index=rows.index)


def sample_flux(requests, events, state, *, half_width=HALF_WIDTH):
    days = requests.loc[:, ['event_id', 'date']].drop_duplicates().reset_index(drop=True)
    in_archive = days.date.between(*PERIOD)
    selected = days.loc[in_archive]
    boxes = box_weights(events, half_width)
    print(len(days), 'unique event-days;', selected.date.nunique(), 'distinct archived dates;',
          int((~in_archive).sum()), 'event-days outside archive', flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(read_year, rows, {event: boxes[event] for event in rows.event_id.unique()}, state)
                for _, rows in selected.groupby(selected.date.dt.year)]
        sampled = pd.concat([job.result() for job in jobs]).sort_index()
    return days.join(sampled).assign(in_archive=in_archive)


def draw_scatter(events, target, *, fit=False, delta='delta_Fh1', symbol=r'F_{h1}', period='all seasons'):
    valid = events[['score', delta, 'peak_T2m_C']].notna().all(axis=1)
    points = events.loc[valid].sample(frac=1, random_state=20261204)
    fig, ax = plt.subplots(figsize=(7.9, 5.4), layout='constrained')
    ax.axhline(0, color='.55', lw=.8)
    ax.axvline(0, color='.65', lw=.7, ls=':')
    image = ax.scatter(points.score, points[delta], c=points.peak_T2m_C, cmap='plasma',
                       s=13, alpha=.70, linewidths=0)
    ranked = points.sort_values(['score', 'event_id'])
    assert ranked.event_id.is_unique and len(ranked) >= 200
    for label, cohort, edge in (
            ('Coldest 100', ranked.head(100), '#122348'),
            ('Hottest 100', ranked.tail(100), '#6c2620')):
        colors = image.cmap(image.norm(cohort.peak_T2m_C))
        ax.scatter(cohort.score, cohort[delta], marker='*', s=56, facecolors=colors,
                   edgecolors=edge, linewidths=.75, zorder=6, label=label)
        print(f'{period} {label}: {len(cohort)} events, anomalies '
              f'{cohort.score.min():+.2f} to {cohort.score.max():+.2f} K')
    legend_title = None
    if fit:
        x = points.score.to_numpy()
        y = points[delta].to_numpy()
        slope, intercept = np.polyfit(x, y, 1)
        r = np.corrcoef(x, y)[0, 1]
        domain = np.array([x.min(), x.max()])
        ax.plot(domain, intercept+slope*domain, color='white', lw=4.2, zorder=4)
        ax.plot(domain, intercept+slope*domain, color='#202020', lw=2.2, zorder=5, label='Linear fit')
        legend_title = f'Pearson r = {r:.3f}\n$R^2$ = {r*r:.3f}'
        print(f'OLS n={len(points)}, slope={slope:.8f}, intercept={intercept:.8f}, r={r:.8f}, R²={r*r:.8f}')
    ax.legend(loc='upper right', frameon=True, framealpha=.95, title=legend_title)
    ax.set(xlabel='Peak-day T2m anomaly (K)',
           ylabel=rf'${symbol}(\mathrm{{end}}+2)-{symbol}(\mathrm{{end}}-2)$ (m s$^{{-1}}$ day$^{{-1}}$)',
           title=f'NH ridges · {period} (n = {len(points):,})')
    ax.grid(alpha=.19)
    fig.colorbar(image, ax=ax, label='Peak-day actual T2m (°C)')
    fig.savefig(target, dpi=220)
    plt.close(fig)
    return valid


def total_fh_scatter(cfg, source, out, dest):
    saved = pd.read_csv(out/f'{SCATTER_STEM}.csv', parse_dates=['end', 'peak_date'])
    ridge = yaml.safe_load((CONFIG/cfg['ridge_config']).read_text())['output']
    scope = ridge['directory']
    catalogue = pd.read_csv(Path(ridge['root'])/scope/f'events_{scope}.csv')
    centers = catalogue.loc[catalogue.hemisphere.eq('NH'), [
        'event_id', 'peak_core_centroid_lat', 'peak_core_centroid_lon']]
    events = saved.merge(centers, on='event_id', validate='one_to_one')
    np.testing.assert_array_equal(events.event_id, saved.event_id)
    boxes = box_weights(events)
    target_dates = events.end.to_numpy()[:, None]+np.array([-DELTA_LAG, DELTA_LAG])*np.timedelta64(1, 'D')
    values = np.full(target_dates.size, np.nan)
    archive = Path(source['budget_root'])/f"{F0}_{source['budget_period']}.nc"
    with xr.open_dataset(archive) as data:
        field = data[F0]
        assert field.dims == ('time', 'lat', 'lon') and field.units == 'm s-2'
        np.testing.assert_array_equal(field.lat, LAT)
        np.testing.assert_array_equal(field.lon, LON)
        records = pd.DatetimeIndex(field.time.values).get_indexer(target_dates.ravel())
        np.testing.assert_array_equal((records.reshape(target_dates.shape)>=0).all(axis=1),
                                      events.both_endpoints_in_archive)
        requested = pd.DataFrame({'slot': np.flatnonzero(records>=0), 'date_index': records[records>=0]})
        by_day = requested.groupby('date_index').indices
        date_indices = np.array(sorted(by_day))
        for block in np.unique(date_indices//128):
            days = date_indices[date_indices//128==block]
            grids = field.isel(time=days).values
            for day, grid in zip(days, grids):
                for row in by_day[day]:
                    slot = requested.slot.iat[row]
                    event = events.event_id.iat[slot//2]
                    cells, weights = boxes[event]
                    patch = grid.ravel()[cells]
                    assert np.isfinite(patch).all(), (event, day)
                    values[slot] = patch @ weights * 86400
    events[['Fh_end_minus_2', 'Fh_end_plus_2']] = values.reshape(target_dates.shape)
    events['delta_Fh'] = events.Fh_end_plus_2-events.Fh_end_minus_2
    np.testing.assert_array_equal(events.delta_Fh.notna(), saved.plotted)
    stem = SCATTER_STEM.replace('Fh1_vs', 'Fh_vs')
    dest_png = dest/f'{stem}_linear_fit.png'
    draw_scatter(events, dest_png, fit=True, delta='delta_Fh', symbol=r'F_h')
    events[['event_id', 'peak_date', 'end', 'score', 'peak_T2m_K', 'peak_T2m_C', 'Fh_end_minus_2',
            'Fh_end_plus_2', 'delta_Fh', 'plotted']].to_csv(out/f'{stem}.csv', index=False)
    print(dest_png)


def redraw_scatter_figures(out, dest, *, all_seasons):
    selection = yaml.safe_load((CONFIG/'AGUA_analysis_summer_ridge_peak_box_timeseries.yaml').read_text())
    stems = (SCATTER_STEM, SCATTER_STEM.replace('Fh1_vs', 'Fh_vs'))
    parts = [pd.read_csv(out/f'{stem}.csv', parse_dates=['peak_date']) for stem in stems]
    for key in ('event_id', 'peak_date', 'score', 'peak_T2m_C', 'plotted'):
        pd.testing.assert_series_equal(parts[0][key], parts[1][key])
    warm = parts[0].peak_date.dt.month.isin(selection['peak_months'])
    for rows, stem, delta, symbol in zip(parts, stems, ('delta_Fh1', 'delta_Fh'), ('F_{h1}', 'F_h')):
        target = dest/f"{stem.replace('NH_all_ridge', 'NH_MJJAS_ridge')}_linear_fit.png"
        use = rows.loc[warm]
        valid = draw_scatter(use, target, fit=True, delta=delta, symbol=symbol, period='summer (MJJAS)')
        np.testing.assert_array_equal(valid, use.plotted)
        print(target)
        if all_seasons:
            target = dest/f'{stem}_linear_fit.png'
            valid = draw_scatter(rows, target, fit=True, delta=delta, symbol=symbol)
            np.testing.assert_array_equal(valid, rows.plotted)
            print(target)
    if all_seasons:
        target = dest/f'{SCATTER_STEM}.png'
        valid = draw_scatter(parts[0], target)
        np.testing.assert_array_equal(valid, parts[0].plotted)
        print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--fit-only', action='store_true', help='Add a linear fit using the saved event CSV')
    modes.add_argument('--total-fh', action='store_true', help='Plot the total Fh change for the same events')
    modes.add_argument('--summer-fits', action='store_true', help='Fit the Fh1 and total Fh summer subsets')
    modes.add_argument('--redraw-scatters', action='store_true', help='Refresh all five scatter figures from their CSVs')
    args = parser.parse_args()
    cfg, source, out, dest, _ = settings()
    if args.summer_fits or args.redraw_scatters:
        redraw_scatter_figures(out, dest, all_seasons=args.redraw_scatters)
        return
    if args.total_fh:
        total_fh_scatter(cfg, source, out, dest)
        return
    if args.fit_only:
        saved = pd.read_csv(out/f'{SCATTER_STEM}.csv')
        valid = saved[['score', 'delta_Fh1', 'peak_T2m_C']].notna().all(axis=1)
        np.testing.assert_array_equal(valid, saved.plotted)
        target = dest/f'{SCATTER_STEM}_linear_fit.png'
        draw_scatter(saved, target, fit=True)
        print(target)
        return
    ridge_cfg = yaml.safe_load((CONFIG/cfg['ridge_config']).read_text())['output']
    scope = ridge_cfg['directory']
    theta_cfg = yaml.safe_load((CONFIG/'QGPVLWA_theta_Fh_decomposition.yaml').read_text())['output']
    state = Path(theta_cfg['root'])/theta_cfg['state_scope']
    catalogue = pd.read_csv(Path(ridge_cfg['root'])/scope/f'events_{scope}.csv', parse_dates=['peak_date', 'end'])
    events = catalogue.loc[catalogue.hemisphere.eq('NH')].copy()
    assert events.event_id.is_unique
    t2m_cfg = yaml.safe_load((CONFIG/'Heatwave_global_daily_AS_1980_2025.yaml').read_text())['input']
    rank_cfg = yaml.safe_load((CONFIG/'AGUA_analysis_summer_ridge_peak_box_timeseries.yaml').read_text())
    width = rank_cfg['box_half_width_degrees']
    ranked = rank_peak_temperature(events, source['t2m_anomaly'], width)
    actual = rank_peak_temperature(events, t2m_cfg['file'], width,
                                   variable=t2m_cfg['variable'], score_column='peak_T2m_K')
    events = ranked.merge(actual[['event_id', 'peak_T2m_K']], on='event_id', validate='one_to_one')
    events['peak_T2m_C'] = events.peak_T2m_K-273.15
    summer = events.loc[events.peak_date.dt.month.isin(rank_cfg['peak_months'])]
    labels = pd.Series(['Coldest']*100+['Hottest']*100, index=pd.concat([summer.head(100), summer.tail(100)]).event_id)
    assert labels.index.is_unique
    figure_events = events.set_index('event_id').loc[labels.index]
    daily = extract_fixed_peak_box_budget(figure_events, source, HALF_WIDTH)
    requests = events[['event_id', 'end']].merge(pd.DataFrame({'lag': [-DELTA_LAG, DELTA_LAG]}), how='cross')
    requests['date'] = requests.end+pd.to_timedelta(requests.lag, unit='D')
    flux = sample_flux(pd.concat([daily[['event_id','date']], requests[['event_id','date']]]), events, state)
    daily = daily.merge(flux, on=['event_id', 'date'], validate='one_to_one')
    assert daily.in_archive.all() and (daily.missing_box_cells==0).all()
    np.testing.assert_allclose(daily[F1]+daily[F2], daily[F0], rtol=3e-5, atol=1e-4)
    daily['temperature_group'] = daily.event_id.map(labels)
    groups = [(name, daily.loc[daily.temperature_group.eq(name)]) for name in ('Coldest','Hottest')]
    styles = {term: (label, *TERMS[term][1:]) for term, label in HEATING_TERMS.items() if term != F0}
    styles.update({F1: (FH[F1], '#7644a3', '-'), F2: (FH[F2], '#168a8a', '--')})
    draw_heating_comparison(groups, dest/f'{END_STEM}.png', 'end', 'Area-mean LWA tendency (m s⁻¹ day⁻¹)',
                            'Fixed ridge peak-day center · ±15° lon/lat · Ranked by peak-day T2m anomaly',
                            resample_size=100, styles=styles)
    requests = requests.merge(flux, on=['event_id', 'date'], validate='one_to_one')
    fh1 = requests.pivot(index='event_id', columns='lag', values=F1)
    endpoints = fh1.rename(columns={-DELTA_LAG:'Fh1_end_minus_2', DELTA_LAG:'Fh1_end_plus_2'})
    events = events.set_index('event_id').join(endpoints, validate='one_to_one')
    events['delta_Fh1'] = events.Fh1_end_plus_2-events.Fh1_end_minus_2
    events['both_endpoints_in_archive'] = requests.groupby('event_id').in_archive.all()
    events['missing_box_cells_both_days'] = requests.groupby('event_id').missing_box_cells.sum(min_count=1)
    scatter = events[['peak_date', 'end', 'score', 'peak_T2m_K', 'peak_T2m_C', 'Fh1_end_minus_2',
                      'Fh1_end_plus_2', 'delta_Fh1', 'both_endpoints_in_archive', 'missing_box_cells_both_days']]
    scatter = scatter.reset_index()
    plotted = draw_scatter(scatter, dest/f'{SCATTER_STEM}.png')
    scatter.assign(plotted=plotted).to_csv(out/f'{SCATTER_STEM}.csv', index=False)
    daily.to_csv(out/f'{END_STEM}_event_days.csv', index=False)
    print('Missing endpoint-box samples', int((requests.missing_box_cells>0).sum()), flush=True)
    print('Unplotted', scatter.loc[~plotted, ['end','both_endpoints_in_archive','missing_box_cells_both_days']], flush=True)
    print('Scatter points', int(plotted.sum()), 'T2m range (°C)',
          scatter.loc[plotted, 'peak_T2m_C'].agg(['min','max']).to_dict(), flush=True)
    print('Max end-aligned Fh reconstruction difference', float(abs(daily[F1]+daily[F2]-daily[F0]).max()), flush=True)


if __name__ == '__main__':
    main()
