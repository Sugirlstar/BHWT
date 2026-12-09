"""Merge annual peak-day sufficient statistics and draw Figures 2 and 3."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S8_ridge_budget import CONFIG, ROOT, STEM, SURFACES, sample_geometry, sample_patch, settings

sys.path.insert(0, str(ROOT/'hotcoldRidge'))
from S5_plot_budget import PROCESS_TITLES, levels


EXTREME_COUNT = 100
EXTREME_GROUPS = ('coldest100', 'hottest100')


def peak_composite(events, cfg, source, variable, units, selection=None, southern_source=None, groups=SURFACES):
    dates = pd.DatetimeIndex(sorted(events.peak_date.unique()))
    grouped = {date: list(rows.itertuples()) for date, rows in events.groupby('peak_date')}
    geom = {r.event_id: sample_geometry(r.peak_core_centroid_lat, r.peak_core_centroid_lon, cfg)[0]
            for r in events.itertuples()}
    shape = sample_patch(np.zeros((145, 288)), next(iter(geom.values()))).shape
    sums = np.zeros((len(groups), *shape))
    with ExitStack() as stack:
        field = stack.enter_context(xr.open_dataset(source))[variable]
        if selection is not None:
            field = field.sel(selection, drop=True)
        field = field.transpose('time', 'lat', 'lon')
        assert field.units == units
        if southern_source is None:
            np.testing.assert_array_equal(field.lat, np.arange(-90, 90.01, 1.25))
        else:
            field = field.sortby('lat')
            south = stack.enter_context(xr.open_dataset(southern_source))[variable].sortby('lat')
            south = south.sel(lat=slice(-90, -1.25)).transpose('time', 'lat', 'lon')
            assert south.units == units
            np.testing.assert_array_equal(south.lon, field.lon)
            np.testing.assert_array_equal(south.time, field.time)
            np.testing.assert_array_equal(np.r_[south.lat, field.lat], np.arange(-90, 90.01, 1.25))
        np.testing.assert_array_equal(field.lon, np.arange(0, 360, 1.25))
        indices = pd.DatetimeIndex(field.time.values).get_indexer(dates)
        assert (indices >= 0).all()
        chunksizes = field.encoding.get('chunksizes')
        chunk = chunksizes[0] if chunksizes else 1
        batch = max(chunk, 31)
        for block in np.unique(indices//batch):
            members = np.flatnonzero(indices//batch == block)
            if chunk > 31:
                start = block*batch
                data = field.isel(time=slice(start, start+batch)).to_numpy()[indices[members]-start]
            else:
                data = field.isel(time=indices[members]).to_numpy()
            if southern_source is not None:
                data = np.concatenate([south.isel(time=indices[members]).to_numpy(), data], axis=1)
            for date, grid in zip(dates[members], data):
                for r in grouped[date]:
                    patch = sample_patch(grid, geom[r.event_id])
                    invalid = np.count_nonzero(~np.isfinite(patch))
                    if invalid:
                        raise ValueError(f'{variable}: {invalid} nonfinite cells in the peak map for ridge {r.event_id}')
                    sums[groups.index(r.surface)] += patch
            del data
    return sums / events.surface.value_counts().reindex(groups).to_numpy()[:, None, None]


def merge(events, out, stem=STEM):
    total = None
    for year, members in events.groupby(events.peak_date.dt.year):
        with xr.open_dataset(out/f'{stem}_{year}.nc') as source:
            yearly = source.load()
        np.testing.assert_array_equal(yearly.event_count,
                                      members.surface.value_counts().reindex(SURFACES, fill_value=0))
        total = yearly if total is None else total+yearly
    np.testing.assert_array_equal(total.event_count, events.surface.value_counts().reindex(SURFACES))
    result = xr.Dataset(coords=total.coords)
    result['event_count'] = total.event_count
    for name in total.data_vars:
        if not name.endswith('_sum'):
            continue
        key = name.removesuffix('_sum')
        weight = total[f'{key}_weight']
        assert ((weight >= 0) & (weight <= total.event_count)).all()
        result[key] = total[name]/weight.where(weight > 0)
        result[f'{key}_valid_events'] = weight.astype('int32')
        units = '1' if 'fill_fraction' in key else ('K day-1' if key.startswith('heating') else 'm s-1 day-1')
        result[key].attrs['units'] = units
    return result


def draw(result, cfg, dest, tendency_latlon_only=False, season=None, products=None, shared_scales=None,
         group_labels=None, fh_columns=None, stem_suffix=''):
    x, y = result.relative_lon.values, result.relative_lat.values
    groups = SURFACES if group_labels is None else tuple(group_labels)
    if fh_columns is None:
        fh_columns = {'Fh_div_column': 'Fh · Lower boundary (lat–lon)'}
    for kind, number in [('heating', 2), ('tendency', 3)]:
        for geometry in ('latlon', 'lonheight'):
            if tendency_latlon_only and (kind, geometry) != ('tendency', 'latlon'):
                continue
            if products is not None and (kind, geometry) not in products:
                continue
            if geometry == 'lonheight':
                profile = result.pressure >= cfg['budget']['displayed_minimum_pressure_hpa']
                z = result.height.where(profile, drop=True).values/1000
            overlay_z500 = geometry == 'latlon' and (kind == 'tendency' or 'z500_anomaly' in result)
            if overlay_z500:
                z500 = result.z500_anomaly
                interval = 40
                edge = int(np.ceil(float(abs(z500).max()) / interval))
                contours = np.arange(-edge, edge+1) * interval
                contours = contours[contours != 0]
                print('Z500 anomaly contour levels (m):', contours, flush=True)
            ncols = 3 if kind == 'heating' else 3 + len(fh_columns)
            fh_levels = (levels(np.stack([result[key].values for key in fh_columns]))
                         if kind == 'tendency' and len(fh_columns) > 1 else None)
            fig, axs = plt.subplots(2, ncols, figsize=(4.15*ncols, 6.1), layout='constrained')
            for col in range(ncols):
                is_fh = col >= 3
                key = list(fh_columns)[col-3] if is_fh else None
                is_profile = geometry == 'lonheight' and not is_fh
                yy = z if is_profile else y
                field = result[key] if is_fh else result[f'{kind}_{geometry}'].isel(process=col)
                if is_profile:
                    field = field.where(profile, drop=True)
                contour_levels = levels(field) if shared_scales is None else shared_scales[kind, geometry][col]
                if is_fh and fh_levels is not None:
                    contour_levels = fh_levels
                for row, surface in enumerate(groups):
                    ax = axs[row, col]
                    image = ax.contourf(x, yy, field.sel(surface=surface), levels=contour_levels,
                                        cmap='RdBu_r', extend='both')
                    if overlay_z500:
                        field_z500 = z500.sel(surface=surface)
                        active = contours[(contours > float(field_z500.min())) &
                                          (contours < float(field_z500.max()))]
                        if len(active):
                            lines = ax.contour(x, y, field_z500, levels=active, colors='black', linewidths=.65)
                            ax.clabel(lines, fmt='%g', fontsize=7)
                    ax.axvline(0, lw=.5, color='.4')
                    if not is_profile:
                        ax.axhline(0, lw=.5, color='.4')
                        ax.plot(0, 0, 'k+', ms=4)
                    ylabel = 'Pseudoheight (km)' if is_profile else 'Latitude offset (°)'
                    if col == 0:
                        count = result.event_count.sel(surface=surface).item()
                        group = surface.capitalize() if group_labels is None else group_labels[surface]
                        ax.set_ylabel(f'{group} (n = {count:,})\n{ylabel}')
                    elif is_fh and geometry == 'lonheight':
                        ax.set_ylabel(ylabel)
                    if row == 1:
                        ax.set_xlabel('Longitude offset (°)')
                    else:
                        ax.set_title(fh_columns[key] if is_fh else PROCESS_TITLES[col])
                unit = 'K day⁻¹' if kind == 'heating' else 'm s⁻¹ day⁻¹'
                fig.colorbar(image, ax=list(axs[:, col]), orientation='horizontal', shrink=.86,
                             ticks=np.linspace(contour_levels[0], contour_levels[-1], 5), label=unit)
            metric = 'Heating rates' if kind == 'heating' else 'LWA tendencies'
            period = {'summer': 'summer (MJJAS)', 'winter': 'winter (NDJFM)'}.get(season, 'annual')
            title = f'NH {period} land and ocean ridges · {metric} on the ridge peak day'
            group_stem = 'land_ocean'
            if group_labels is not None:
                group_stem = '_'.join(groups)
                title = f'NH {period} coldest and hottest ridges · {metric} on the ridge peak day'
            if overlay_z500:
                title += '\nContours: Z500 anomaly (m)'
            fig.suptitle(title)
            label = season or 'annual'
            path = dest/f'Fig{number}_NH_{label}_{group_stem}_peak_{kind}_{geometry}{stem_suffix}.png'
            fig.savefig(path, dpi=170)
            plt.close(fig)
            print(path, flush=True)



def draw_temperature_extremes(events, cfg, source, out, dest, season=None):
    from S17_peak_lwa_budget import rank_peak_temperature, rank_summer_peak_temperature

    if season == 'summer':
        temperature_cfg = yaml.safe_load((CONFIG/'AGUA_analysis_NH_peak_t2m.yaml').read_text())
        ranked = rank_summer_peak_temperature(temperature_cfg, out)
        columns = ['event_id', 'peak_date', 'peak_core_centroid_lat', 'peak_core_centroid_lon']
        catalogue = events.set_index('event_id').loc[ranked.event_id].reset_index()
        pd.testing.assert_frame_equal(ranked[columns].reset_index(drop=True), catalogue[columns])
    else:
        rank_cfg = yaml.safe_load((CONFIG/'AGUA_analysis_summer_ridge_peak_box_timeseries.yaml').read_text())
        ranked = rank_peak_temperature(events, source['t2m_anomaly'], rank_cfg['box_half_width_degrees'])
    cold = ranked.head(EXTREME_COUNT).assign(surface=EXTREME_GROUPS[0])
    hot = ranked.tail(EXTREME_COUNT).assign(surface=EXTREME_GROUPS[1])
    selected = pd.concat([cold, hot], ignore_index=True)
    assert len(selected) == 2 * EXTREME_COUNT and selected.event_id.is_unique
    ranking = selected.groupby('surface').score.agg(['size', 'min', 'max', 'mean'])
    period_label = 'MJJAS' if season == 'summer' else 'annual'
    print(f'{len(ranked):,} {period_label} NH events ranked by peak-day T2m anomaly (K)', flush=True)
    print(ranking.to_string(), flush=True)
    result = temperature_extreme_fields(selected, cfg, source)
    dest.mkdir(parents=True, exist_ok=True)
    draw(result, cfg, dest, tendency_latlon_only=True, season=season,
         group_labels=dict(zip(EXTREME_GROUPS, ('Coldest', 'Hottest'))))


def temperature_extreme_fields(selected, cfg, source):
    """Build the fields used by both versions of the original extreme-cohort map."""
    domain = cfg['domain']
    step = domain['resolution_degrees']
    x = np.arange(-domain['longitude_half_width'], domain['longitude_half_width'] + step/2, step)
    y = np.arange(-domain['latitude_half_width'], domain['latitude_half_width'] + step/2, step)
    processes = cfg['budget']['processes']
    dimensions = ('surface', 'relative_lat', 'relative_lon')
    result = xr.Dataset(coords={'surface': list(EXTREME_GROUPS), 'process': processes,
                                'relative_lat': y, 'relative_lon': x})
    counts = selected.surface.value_counts().reindex(EXTREME_GROUPS)
    result['event_count'] = ('surface', counts.to_numpy())
    root = Path(source['budget_root'])
    period = source['budget_period']
    column_tendencies = []
    variables = [f'dAdt_{process}_column' for process in processes]
    for variable in [*variables, 'Fh_div_column']:
        path = root/f'{variable}_{period}.nc'
        field = peak_composite(selected, cfg, path, variable, 'm s-2', groups=EXTREME_GROUPS) * 86400
        column_tendencies.append(field)
        print(f'{variable}: {len(selected)} peak-day maps composited', flush=True)
    result['tendency_latlon'] = (('process', *dimensions), np.stack(column_tendencies[:-1]))
    result['Fh_div_column'] = (dimensions, column_tendencies[-1])
    result['z500_anomaly'] = (
        dimensions, peak_composite(selected, cfg, source['z500_anomaly'], 'Z_anomaly', 'm',
                                   {'pressure_level': 500}, groups=EXTREME_GROUPS))
    return result


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--redraw-tendency-latlon', action='store_true')
    mode.add_argument('--temperature-extremes', action='store_true',
                      help='Draw the annual coldest and hottest 100 peak-day tendency maps')
    mode.add_argument('--summer-temperature-extremes', action='store_true',
                      help='Use the MJJAS coldest and hottest 100 group definitions from Fig4')
    args = parser.parse_args()
    cfg, source, out, dest, events = settings()
    if args.temperature_extremes or args.summer_temperature_extremes:
        season = 'summer' if args.summer_temperature_extremes else None
        draw_temperature_extremes(events, cfg, source, out, dest, season=season)
        return
    path = out/f'{STEM}_composites.nc'
    if args.redraw_tendency_latlon:
        with xr.open_dataset(path) as saved:
            result = saved.load()
        np.testing.assert_array_equal(result.event_count, events.surface.value_counts().reindex(SURFACES))
    else:
        result = merge(events, out)
    state_path = out/'NH_annual_land_ocean_peak_Z500_T2m_anomaly_latlon.nc'
    if state_path.exists():
        with xr.open_dataset(state_path) as state:
            for name in ('surface', 'relative_lat', 'relative_lon', 'event_count'):
                np.testing.assert_array_equal(result[name], state[name])
            for name in ('t2m_anomaly', 'z500_anomaly'):
                result[name] = state[name].load()
    else:
        if 't2m_anomaly' not in result:
            result['t2m_anomaly'] = (('surface', 'relative_lat', 'relative_lon'),
                                     peak_composite(events, cfg, source['t2m_anomaly'], 't2m_anomaly', 'K'), {'units': 'K'})
        if 'z500_anomaly' not in result:
            result['z500_anomaly'] = (
                ('surface', 'relative_lat', 'relative_lon'),
                peak_composite(events, cfg, source['z500_anomaly'], 'Z_anomaly', 'm', {'pressure_level': 500}),
                {'units': 'm'})
    assert np.isfinite(result.z500_anomaly).all()
    result.attrs.update(alignment='Day 0 = ridge peak, fixed tracked core centroid',
                        weighting='equal events; store valid event counts per grid cell',
                        heating_missing=cfg['budget']['heating'])
    temporary = path.with_suffix('.partial.nc')
    result.to_netcdf(temporary)
    temporary.replace(path)
    dest.mkdir(parents=True, exist_ok=True)
    draw(result, cfg, dest, tendency_latlon_only=args.redraw_tendency_latlon)


if __name__ == '__main__':
    main()
