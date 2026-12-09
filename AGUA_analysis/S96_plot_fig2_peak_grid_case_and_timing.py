"""Plot Fig. 2 with a local case, shared-grid composites, or fixed peak-center box composites."""

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
from netCDF4 import Dataset
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S5_peak_ridge_evolution import grid_cell_areas
from S53_plot_cooccurred_grid_timing import (
    STEM, composite_grid_timing, draw_composite_row, pair_grid_coverage,
)
from S57_eulerian_temperature import SCRATCH
from S92_plot_ridge_end_lwa_evolution_budget import CONFIG, ROOT, RIDGE_CONFIG
from S95_plot_ridge_8243_temperature_and_lwa_budgets import (
    RIDGE_ID, HEATWAVE_ID, LWA_COLOR, T2M_COLOR,
)

CASE_POINT = (56.25, 45.0)
MINIMUM_CASE_HEATWAVE_DAYS = 3
TARGET = f"Fig2_{STEM}_ridge_peak_composite_lonpm30_latpm20_summer.png"
PAIR_PATH = SCRATCH/"NH_MJJAS_ridge_heatwave_pairs_z100_area500000_watershed.csv"
TIMING_LIMIT = 2.5
TIMING_CMAP = "PiYG_r"
AXIS_LABEL_SIZE = 14
TICK_SIZE = 12
PANEL_LABEL_SIZE = 17
MAP_LABEL_PAD = 18
PAPER_MAP_SCALE = 1.10
PAPER_MAP_X_SHIFT = (-.040, .012)
BOOTSTRAP_ROUNDS = 2000
BOOTSTRAP_SEED = 20261202
BOOTSTRAP_QUANTILES = (.025, .975)
CONFIDENCE_ALPHA = .20
TIMING_TEXT_SIZE = 13
RIDGE_SHADING = "#59bbed"
HEATWAVE_SHADING = "#ff8797"
RELATIVE_DAYS = np.arange(-5, 6)
PEAK_BOX_HALF_WIDTH = 15
BAR_COLOR = "#d5c8e1"
LWA_LABEL = r"LWA$_{\mathrm{A}}$ (10⁸ m²)"
ACTIVE_LWA_LABEL = r"LWA$_{\mathrm{A}}$ within active heatwaves (10⁸ m²)"
T2M_LABEL = "T2m anomaly (K)"
ACTIVE_T2M_LABEL = "T2m anomaly within active heatwaves (K)"
BAR_WIDTH = .73
TIMING_SUMMARY_COLORS = ("#c0dc9c", "#e9e9e9", "#efbfd8")
TIMING_SUMMARY_HEIGHT = .50
RIDGE_ALPHA = .38
HEATWAVE_ALPHA = .50


def source_paths(reference):
    scope = reference["output"]["scope"]
    lwa_file = Path(reference["peak_evolution"]["z500_lwa_root"])/scope/f"LWA_{scope}.nc"
    t2m_file = yaml.safe_load((CONFIG/reference["input"]["t2m_source_config"]).read_text()
                             )["input"]["t2m_anomaly"]
    return lwa_file, t2m_file


def load_case(point, reference, coverage):
    ridge_first, ridge_last = pd.to_datetime(coverage[0])
    dates = pd.date_range(ridge_first-pd.Timedelta(days=1), ridge_last+pd.Timedelta(days=1))
    lwa_file, t2m_file = source_paths(reference)
    point_index = dict(lat=point[0], lon=point[1], time=dates)
    with xr.open_dataset(lwa_file) as data, xr.open_dataset(t2m_file) as temperature:
        assert data.LWA_A.units == "m2" and temperature.t2m_anomaly.units == "K"
        lwa = data.LWA_A.sel(point_index).values/np.cos(np.deg2rad(point[0]))/1e8
        t2m = temperature.t2m_anomaly.sel(point_index).values
    assert np.isfinite(lwa).all() and np.isfinite(t2m).all()
    print(f"Grid point: {point} · Plot dates {dates[0]:%F} to {dates[-1]:%F}", flush=True)
    print(pd.DataFrame({"LWA_1e8_m2": lwa, "T2m_K": t2m}, index=dates).to_string(), flush=True)
    return dates, lwa, t2m


def draw_case(fig, section, case, coverage, timing_image):
    dates, lwa, t2m = case
    ridge, wave = mdates.date2num(coverage)
    grid = section.subgridspec(2, 1, height_ratios=(2.14, .64), hspace=.02)
    ax = fig.add_subplot(grid[0])
    timing = fig.add_subplot(grid[1], sharex=ax)
    temp = ax.twinx()
    days = mdates.date2num(dates)
    ax.set_xlim(days[0]-.38, days[-1]+.38)
    timing.set(ylim=(.25, 1.2), yticks=[])
    timing.spines[:].set_visible(False)
    timing.tick_params(axis="x", bottom=False, labelbottom=False)
    coverage_shadings = []
    for endpoints, label, color, alpha in ((ridge, "Ridge coverage", RIDGE_SHADING, RIDGE_ALPHA),
                                            (wave, "Heatwave coverage", HEATWAVE_SHADING, HEATWAVE_ALPHA)):
        assert endpoints[0] >= days[0] and endpoints[-1] <= days[-1]
        coverage_shadings.append(ax.axvspan(*endpoints, color=color, alpha=alpha,
                                            linewidth=0, zorder=-10, label=label))
    for phase, r_date, h_date in zip(("onset", "termination"), ridge, wave, strict=True):
        difference = h_date-r_date
        unit = "day" if abs(difference) == 1 else "days"
        amount = f"{difference:+.0f}" if difference else "0"
        label = f"{phase} timing difference = {amount} {unit}"
        color = timing_image.to_rgba(difference)
        text_color = np.asarray(color[:3])*.58 if difference else ".35"
        if difference:
            timing.hlines(1.08, min(r_date, h_date), max(r_date, h_date), color=color, lw=2.0)
            timing.vlines([r_date, h_date], .99, 1.17, color=color, lw=2.0)
        timing.text((r_date+h_date)/2, .82, label, color=text_color, ha="center", va="center",
                    fontsize=TIMING_TEXT_SIZE, fontweight="semibold")
    line_lwa, = ax.plot(days, lwa, "-o", lw=1.8, ms=3.6, color=LWA_COLOR,
                        label=r"LWA$_{\mathrm{A}}$")
    line_t, = temp.plot(days, t2m, "-^", lw=1.7, ms=3.6, color=T2M_COLOR, label="T2m anomaly")
    ax.set_ylabel("LWA (10⁸ m²)", color=LWA_COLOR, fontsize=AXIS_LABEL_SIZE)
    temp.set_ylabel("T2m anomaly (K)", color=T2M_COLOR, fontsize=AXIS_LABEL_SIZE)
    temp.set_ylim(bottom=t2m.min()-.04*np.ptp(t2m))
    ax.tick_params(axis="y", colors=LWA_COLOR, labelsize=TICK_SIZE)
    temp.tick_params(axis="y", colors=T2M_COLOR, labelsize=TICK_SIZE)
    ax.grid(axis="y", alpha=.22)
    ax.legend(handles=[line_lwa, line_t, *coverage_shadings], loc="upper left",
              ncols=1, fontsize=11, frameon=False)
    ax.set_xticks(days, [f"{date:%b %d}" for date in dates])
    ax.tick_params(axis="x", labelsize=TICK_SIZE)
    return ax


def load_maps(ridges, observations, masks_path, heatwaves, hw_path, dest, point,
              composite_reference=None, peak_box=False, active_fields=(), bootstrap_weighting=None):
    table = pd.read_csv(PAIR_PATH)
    pairs = set(table[["ridge_id", "heatwave_id"]].itertuples(index=False, name=None))
    assert len(pairs) == len(table) == 1937 and (RIDGE_ID, HEATWAVE_ID) in pairs
    assert ridges.loc[table.ridge_id].peak_date.dt.month.between(5, 9).all()
    assert heatwaves.loc[table.heatwave_id].peak_date.dt.month.between(5, 9).all()
    matched = observations.loc[observations.event_id.isin(table.ridge_id)]
    by_date = {}
    with xr.open_dataset(masks_path) as masks:
        lat, lon = masks.lat.values, masks.lon.values
        idx = matched.mask_observation.to_numpy()
        np.testing.assert_array_equal(masks.event_id.values[idx], matched.event_id)
        np.testing.assert_array_equal(masks.time.values[idx], matched.date)
        starts, counts = masks.area_start.values[idx], masks.area_count.values[idx]
        pixels = masks.area_grid_index.values
        for obs, start, size in zip(matched.itertuples(), starts, counts, strict=True):
            by_date.setdefault(obs.date, []).append((obs.event_id, 0, np.unique(pixels[start:start+size])))
    with xr.open_dataset(hw_path) as nc:
        np.testing.assert_array_equal(nc.lat, lat)
        np.testing.assert_array_equal(nc.lon, lon)
        calendar = pd.DatetimeIndex(nc.time.values)
    heatwave_events = heatwaves.reset_index()
    with Dataset(hw_path) as nc:
        labels = nc["event_id"]
        differences = None
        if composite_reference is not None:
            local_coverage = list(pair_grid_coverage(pairs, heatwave_events, by_date, calendar, labels))
            differences = [(rid, hid, cells, hfirst-rfirst, hlast-rlast)
                           for rid, hid, cells, rfirst, rlast, hfirst, hlast in local_coverage]
        maps = composite_grid_timing(pairs, heatwave_events, by_date, calendar,
                                     labels, lat, lon, dest, ridge_centers=ridges,
                                     summer=True, draw=False, grid_differences=differences)
        # The original figure's lower panels show these spatial means.
        np.testing.assert_array_equal(np.round(np.nanmean(maps[2], axis=(1, 2)), 2), [1.42, -.26])
        if composite_reference is not None:
            bars = cumulative_timing(differences)
            if peak_box:
                states = composite_peak_box_states(local_coverage, ridges, calendar, lat, lon,
                                                   composite_reference)
            else:
                years = None
                if bootstrap_weighting is not None:
                    years = ridges.loc[[pair[0] for pair in local_coverage], "peak_date"].dt.year.to_numpy()
                    wave_years = heatwaves.loc[[pair[1] for pair in local_coverage], "peak_date"].dt.year
                    np.testing.assert_array_equal(years, wave_years.to_numpy())
                states = composite_states(local_coverage, calendar, lat, lon, composite_reference,
                                          active_labels=labels if active_fields else None,
                                          active_fields=active_fields, peak_years=years,
                                          bootstrap_weighting=bootstrap_weighting)
                if bootstrap_weighting is not None:
                    means, bounds = states
                    return maps, (bars, means, bounds)
            return maps, (bars, states)

        iy, = np.flatnonzero(lat == point[0])
        ix, = np.flatnonzero(lon == point[1])
        cell = iy*len(lon)+ix
        ridge_dates = sorted(date for date, masks in by_date.items()
                             if any(rid == RIDGE_ID and cell in cells for rid, _, cells in masks))
        event = heatwaves.loc[HEATWAVE_ID]
        hw_dates = calendar[(calendar >= event.start) & (calendar <= event.end)]
        point_labels = labels[calendar.get_indexer(hw_dates), iy, ix]
        assert not np.ma.getmaskarray(point_labels).any()
        wave_dates = hw_dates[point_labels == HEATWAVE_ID]
        assert len(wave_dates) >= MINIMUM_CASE_HEATWAVE_DAYS
        assert wave_dates.intersection(ridge_dates).size > 0
        for local_dates in (pd.DatetimeIndex(ridge_dates), wave_dates):
            np.testing.assert_array_equal(local_dates, pd.date_range(local_dates[0], local_dates[-1]))
    coverage = np.array([[ridge_dates[0], ridge_dates[-1]], [wave_dates[0], wave_dates[-1]]],
                        dtype="datetime64[D]")
    print(f"First and last local coverage (rows: ridge, heatwave): {coverage.tolist()}", flush=True)
    return maps, coverage


def cumulative_timing(differences):
    sizes = np.array([cells.size for _, _, cells, _, _ in differences])
    # At lag d a cell counts if its heatwave date minus its ridge date is <= d.
    # Keep the full footprint in each denominator, including lags outside the display window.
    counts = np.array([
        [np.searchsorted(np.sort(offsets), RELATIVE_DAYS, side="right") for offsets in (first, last)]
        for _, _, _, first, last in differences
    ])
    assert (sizes > 0).all() and (counts <= sizes[:, None, None]).all()
    assert (np.diff(counts, axis=-1) >= 0).all()
    pooled = counts.sum(axis=0) / sizes.sum()
    pair_mean = (counts / sizes[:, None, None]).mean(axis=0)
    print(f"{sizes.size:,} pairs, {sizes.sum():,} pair–grid-cell samples "
          f"({sizes.min():,}–{sizes.max():,} per pair)", flush=True)
    for name, curves in (("Grid-cell weighted", pooled), ("Event-pair weighted", pair_mean)):
        print(f"{name} (%):", flush=True)
        print(pd.DataFrame((100 * curves).T, index=RELATIVE_DAYS,
                           columns=["onset", "termination"]).round(2).to_string(), flush=True)
    return pooled, pair_mean


def composite_states(coverage, calendar, lat, lon, reference, active_labels=None,
                     active_fields=("t2m_anomaly",), peak_years=None, bootstrap_weighting=1):
    sizes = np.array([pair[2].size for pair in coverage])
    cells = np.concatenate([pair[2] for pair in coverage])
    iy, ix = np.divmod(cells, lon.size)
    first_row, last_row = iy.min(), iy.max()
    lwa_scale = np.cos(np.deg2rad(lat.astype(np.float64))) * 1e8
    # The mean of the pair means gives every cell in pair i weight 1/(n * size_i).
    pair_weights = np.repeat(1 / (sizes.size * sizes), sizes)
    np.testing.assert_allclose(pair_weights.sum(), 1)
    heatwave_ids = np.repeat([pair[1] for pair in coverage], sizes)
    if peak_years is not None:
        years, year_indices = np.unique(peak_years, return_inverse=True)
        year_ids = np.repeat(year_indices, sizes)
        yearly_totals = np.zeros((years.size, 2, 2, len(RELATIVE_DAYS)))
        yearly_weights = np.zeros_like(yearly_totals)
    phases = []
    for index in (3, 4):
        days = np.concatenate([pair[index] for pair in coverage])
        order = np.argsort(days, kind="stable")
        phases.append((days[order], iy[order], ix[order], pair_weights[order], heatwave_ids[order],
                       year_ids[order] if peak_years is not None else None))
    first = min(days[0] for days, *_ in phases) + RELATIVE_DAYS[0]
    last = max(days[-1] for days, *_ in phases) + RELATIVE_DAYS[-1]
    if first < 0 or last >= len(calendar):
        raise ValueError(f"Requested index range {first}–{last} exceeds the {len(calendar)} daily records.")
    print(f"Compositing daily fields over {calendar[first]:%F}–{calendar[last]:%F}, "
          f"sample latitudes {lat[first_row]:.2f}° to {lat[last_row]:.2f}°", flush=True)

    lwa_file, t2m_file = source_paths(reference)
    # Dimensions are weighting, ridge phase, field and relative day.
    means = np.zeros((2, 2, 2, len(RELATIVE_DAYS)))
    active_weights = np.zeros_like(means)
    for v, (path, name, units) in enumerate(((lwa_file, "LWA_A", "m2"),
                                            (t2m_file, "t2m_anomaly", "K"))):
        with xr.open_dataset(path, cache=False) as source:
            field = source[name].transpose("time", "lat", "lon")
            assert field.units == units
            np.testing.assert_array_equal(field.time.values, calendar.to_numpy())
            np.testing.assert_array_equal(field.lon.values, lon)
            source_rows = pd.Index(field.lat.values).get_indexer(lat[first_row:last_row+1])
            if (source_rows < 0).any():
                raise ValueError(f"{name} grid does not cover sample latitudes "
                                 f"{lat[first_row]:.2f}° to {lat[last_row]:.2f}°.")
            if np.all(np.diff(source_rows) == -1):
                field = field.isel(lat=slice(None, None, -1))
                source_rows = field.sizes["lat"] - 1 - source_rows
            np.testing.assert_array_equal(np.diff(source_rows), 1)
            lat_slice = slice(source_rows[0], source_rows[-1]+1)
            if name == "LWA_A" and (np.abs(lat[iy]) == 90).any():
                raise ValueError(f"LWA_A latitude correction is undefined for "
                                 f"{np.count_nonzero(np.abs(lat[iy]) == 90)} polar samples.")
            chunk = max(365, (field.encoding.get("chunksizes") or (365,))[0])
            missing = np.zeros((2, len(RELATIVE_DAYS)), dtype=int)
            sampled = np.zeros_like(missing)
            mask_missing = np.zeros_like(missing)
            condition_field = active_labels is not None and name in active_fields
            for start in range(first // chunk * chunk, last+1, chunk):
                stop = min(start+chunk, last+1)
                data = field.isel(time=slice(start, stop), lat=lat_slice).values
                if condition_field:
                    labels = active_labels[start:stop, first_row:last_row+1, :]
                for phase, (days, rows, cols, weights, ids, sample_years) in enumerate(phases):
                    for j, lag in enumerate(RELATIVE_DAYS):
                        left, right = np.searchsorted(days, [start-lag, stop-lag])
                        part = slice(left, right)
                        values = data[days[part]+lag-start, rows[part]-first_row, cols[part]]
                        if name == "LWA_A":
                            values = values / lwa_scale[rows[part]]
                        missing[phase, j] += np.count_nonzero(~np.isfinite(values))
                        sampled[phase, j] += values.size
                        selected_weights = weights[part]
                        if condition_field:
                            cell_labels = labels[days[part]+lag-start, rows[part]-first_row, cols[part]]
                            mask_missing[phase, j] += np.count_nonzero(np.ma.getmaskarray(cell_labels))
                            active = np.asarray(cell_labels) == ids[part]
                            values = values[active]
                            selected_weights = selected_weights[active]
                            active_weights[0, phase, v, j] += values.size
                            active_weights[1, phase, v, j] += selected_weights.sum()
                        means[0, phase, v, j] += values.sum(dtype=np.float64)
                        means[1, phase, v, j] += np.dot(selected_weights, values)
                        if sample_years is not None:
                            selected_years = sample_years[part]
                            if condition_field:
                                selected_years = selected_years[active]
                            sample_weights = selected_weights if bootstrap_weighting == 1 else np.ones_like(values)
                            yearly_totals[:, phase, v, j] += np.bincount(
                                selected_years, weights=sample_weights*values, minlength=years.size)
                            yearly_weights[:, phase, v, j] += np.bincount(
                                selected_years, weights=sample_weights, minlength=years.size)
            np.testing.assert_array_equal(sampled, np.full_like(sampled, cells.size))
            if mask_missing.any():
                raise ValueError(f"Heatwave labels have {mask_missing.sum():,} missing values by phase "
                                 f"and lag {RELATIVE_DAYS.tolist()}: {mask_missing.tolist()}")
            if missing.any():
                raise ValueError(f"{name} has {missing.sum():,} non-finite sample values by phase "
                                 f"and lag {RELATIVE_DAYS.tolist()}: {missing.tolist()}")
        print(f"{name}: all {sampled.sum():,} phase–lag samples are finite", flush=True)
        if condition_field:
            if (active_weights[:, :, v] <= 0).any():
                raise ValueError(f"No active matched heatwave cells for at least one {name} phase and lag.")
            means[:, :, v] /= active_weights[:, :, v]
        else:
            means[0, :, v] /= cells.size
    if active_labels is not None:
        if "LWA_A" in active_fields and "t2m_anomaly" in active_fields:
            np.testing.assert_allclose(active_weights[:, :, 0], active_weights[:, :, 1], rtol=1e-12)
        for phase, values in zip(("onset", "termination"), means[1], strict=True):
            print(f"{phase}: event-pair-weighted LWA_A (10⁸ m²) and T2m anomaly (K)", flush=True)
            print(pd.DataFrame(values.T, index=RELATIVE_DAYS,
                               columns=["LWA_A", "T2m anomaly"]).round(3).to_string(), flush=True)
    print(f"Day-zero LWA_A (10⁸ m²) and T2m anomaly (K), by weighting and phase:\n"
          f"{means[..., RELATIVE_DAYS == 0].squeeze(-1).round(3)}", flush=True)
    if peak_years is None:
        return means

    np.testing.assert_allclose(yearly_totals.sum(axis=0)/yearly_weights.sum(axis=0),
                               means[bootstrap_weighting], rtol=1e-12)
    bounds = bootstrap_year_blocks(yearly_totals, yearly_weights)
    print(f"{BOOTSTRAP_ROUNDS:,} bootstrap draws over {years.size} summer years "
          f"({years[0]}–{years[-1]}), pointwise 95% bounds", flush=True)
    print(f"Day-zero intervals by phase and field:\n{bounds[..., RELATIVE_DAYS == 0].squeeze(-1).round(3)}",
          flush=True)
    return means, bounds


def bootstrap_year_blocks(totals, weights):
    # Retain all pairs within each sampled summer and renormalize the selected
    # sample weights in every draw, including for heatwave-conditioned T2m.
    n_years = len(totals)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.multinomial(n_years, np.full(n_years, 1/n_years), size=BOOTSTRAP_ROUNDS)
    numerators = draws @ totals.reshape(n_years, -1)
    denominators = draws @ weights.reshape(n_years, -1)
    if (denominators <= 0).any():
        raise ValueError("A summer-year bootstrap draw has zero weight in at least one phase, field or lag.")
    values = (numerators/denominators).reshape(BOOTSTRAP_ROUNDS, *totals.shape[1:])
    return np.quantile(values, BOOTSTRAP_QUANTILES, axis=0)


def composite_peak_box_states(coverage, ridges, calendar, lat, lon, reference):
    ridge_windows = {}
    for rid, _, _, rfirst, rlast, _, _ in coverage:
        first = rfirst.min() + RELATIVE_DAYS[0]
        stop = rlast.max() + RELATIVE_DAYS[-1] + 1
        previous_first, previous_stop = ridge_windows.get(rid, (first, stop))
        ridge_windows[rid] = min(first, previous_first), max(stop, previous_stop)
    first_day = min(first for first, _ in ridge_windows.values())
    last_day = max(stop for _, stop in ridge_windows.values()) - 1
    if first_day < 0 or last_day >= len(calendar):
        raise ValueError(f"Requested indices {first_day}–{last_day} exceed the {len(calendar)} daily records.")

    centers = ridges.loc[list(ridge_windows), ["peak_core_centroid_lat", "peak_core_centroid_lon"]]
    cell_area = grid_cell_areas(lat.astype(np.float64), lon.astype(np.float64), 6371.).reshape(lat.size, lon.size)
    boxes = {}
    daily_means = {}
    for rid, (center_lat, center_lon) in zip(centers.index, centers.to_numpy(), strict=True):
        dx = (lon-center_lon+180) % 360 - 180
        dy = lat-center_lat
        width = PEAK_BOX_HALF_WIDTH
        yi = np.flatnonzero((dy >= -width) & (dy < width))
        xi = np.flatnonzero((dx >= -width) & (dx < width))
        rows, cols = np.meshgrid(yi, xi, indexing="ij")
        rows, cols = rows.ravel(), cols.ravel()
        weights = cell_area[rows, cols]
        assert weights.size > 0 and (weights > 0).all()
        boxes[rid] = rows, cols, weights/weights.sum()
        first, stop = ridge_windows[rid]
        daily_means[rid] = np.full((2, stop-first), np.nan)

    first_row = min(rows.min() for rows, _, _ in boxes.values())
    last_row = max(rows.max() for rows, _, _ in boxes.values())
    print(f"Fixed ±{PEAK_BOX_HALF_WIDTH}° boxes for {len(boxes):,} unique ridges and "
          f"{len(coverage):,} pairs; grid latitudes {lat[first_row]:.2f}° to {lat[last_row]:.2f}°",
          flush=True)

    lwa_file, t2m_file = source_paths(reference)
    # LWA_A carries the diagnostic kernel's latitude factor, including at the pole.
    # Use the same cosine correction as the project's fixed-box time series.
    lwa_scale = np.cos(np.deg2rad(lat.astype(np.float64))) * 1e8
    for v, (path, name, units) in enumerate(((lwa_file, "LWA_A", "m2"),
                                            (t2m_file, "t2m_anomaly", "K"))):
        issues = []
        with xr.open_dataset(path, cache=False) as source:
            field = source[name].transpose("time", "lat", "lon")
            assert field.units == units
            np.testing.assert_array_equal(field.time.values, calendar.to_numpy())
            np.testing.assert_array_equal(field.lon.values, lon)
            source_rows = pd.Index(field.lat.values).get_indexer(lat[first_row:last_row+1])
            if (source_rows < 0).any():
                raise ValueError(f"{name} is missing box latitudes: {lat[first_row:last_row+1][source_rows < 0]}")
            np.testing.assert_array_equal(np.diff(source_rows), 1)
            lat_slice = slice(source_rows[0], source_rows[-1]+1)
            chunk = max(365, (field.encoding.get("chunksizes") or (365,))[0])
            for start in range(first_day // chunk * chunk, last_day+1, chunk):
                stop = min(start+chunk, last_day+1)
                data = field.isel(time=slice(start, stop), lat=lat_slice).values
                for rid, (first, end) in ridge_windows.items():
                    left, right = max(first, start), min(end, stop)
                    if left >= right:
                        continue
                    rows, cols, weights = boxes[rid]
                    values = data[left-start:right-start, rows-first_row, cols]
                    if name == "LWA_A":
                        values = values / lwa_scale[rows]
                    missing = np.count_nonzero(~np.isfinite(values), axis=1)
                    if missing.any():
                        issues.extend((rid, str(calendar[left+k].date()), missing[k])
                                      for k in np.flatnonzero(missing))
                    daily_means[rid][v, left-first:right-first] = values @ weights
        if issues:
            raise ValueError(f"{name}: {sum(row[2] for row in issues):,} non-finite box cells across "
                             f"{len(issues):,} ridge-days (ridge, date, count): {issues[:12]}")
        assert all(np.isfinite(values[v]).all() for values in daily_means.values())
        print(f"{name}: {sum(values.shape[1] for values in daily_means.values()):,} finite daily box means",
              flush=True)

    # Each pair contributes one curve per phase. Its local anchor dates are weighted
    # by the number of shared cells with that date, using the same daily box series.
    pair_curves = np.empty((len(coverage), 2, 2, len(RELATIVE_DAYS)))
    for i, (rid, _, _, rfirst, rlast, _, _) in enumerate(coverage):
        first, _ = ridge_windows[rid]
        for phase, anchor in enumerate((rfirst, rlast)):
            days, counts = np.unique(anchor, return_counts=True)
            dates = days[:, None] + RELATIVE_DAYS - first
            pair_curves[i, phase] = np.average(daily_means[rid][:, dates], axis=1, weights=counts)
    composite = pair_curves.mean(axis=0)
    for phase, values in zip(("onset", "termination"), composite, strict=True):
        print(f"Fixed box, {phase} (LWA_A in 10⁸ m², T2m anomaly in K):", flush=True)
        print(pd.DataFrame(values.T, index=RELATIVE_DAYS, columns=["LWA_A", "T2m anomaly"]).round(3)
              .to_string(), flush=True)
    return composite


def draw_local_composites(fig, section, bars, states, limits, lwa_label, temperature_label, bounds,
                          event_label="ridge"):
    axes = []
    for index, (label, phase, verb) in enumerate(zip(
            ("(a)", "(b)"), ("onset", "termination"), ("started", "ended"), strict=True)):
        ax = fig.add_subplot(section[0, index])
        axes.append(ax)
        ax.bar(RELATIVE_DAYS, bars[index], width=BAR_WIDTH, color=BAR_COLOR,
               label="Cumulative heatwave fraction")
        ax.axvline(0, color=".40", lw=.85, ls="--")
        ax.set(xlabel=f"Days from local {event_label} {phase}",
               xlim=(RELATIVE_DAYS[0] - .58, RELATIVE_DAYS[-1] + .58), xticks=RELATIVE_DAYS,
               ylim=(0, 1), yticks=np.linspace(0, 1, 5))
        ax.set_ylabel(f"Heatwave {verb} by this day", fontsize=AXIS_LABEL_SIZE)
        ax.xaxis.label.set_size(AXIS_LABEL_SIZE)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.tick_params(labelsize=TICK_SIZE)
        ax.grid(axis="y", color=".88", linewidth=.8)
        ax.set_axisbelow(True)
        ax.set_title(label, loc="left", fontsize=PANEL_LABEL_SIZE)

        lines = []
        for v, (color, marker, name) in enumerate((
                (LWA_COLOR, "o", lwa_label),
                (T2M_COLOR, "^", temperature_label))):
            state_ax = ax.twinx()
            state_ax.patch.set_visible(False)
            for side in ("left", "top", "bottom"):
                state_ax.spines[side].set_visible(False)
            state_ax.spines["right"].set_position(("outward", 37 * v))
            state_ax.spines["right"].set_color(color)
            state_ax.set_ylim(limits[:, v])
            state_ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            state_ax.tick_params(axis="y", colors=color, labelsize=TICK_SIZE)
            if bounds is not None:
                lower, upper = bounds[:, index, v]
                state_ax.fill_between(RELATIVE_DAYS, lower, upper, color=color,
                                      alpha=CONFIDENCE_ALPHA, linewidth=0, zorder=1)
            line, = state_ax.plot(RELATIVE_DAYS, states[index, v], color=color,
                                  lw=2, marker=marker, ms=4, label=name)
            lines.append(line)
        if index == 0:
            fig.legend(handles=[ax.containers[0], *lines], loc="upper center",
                       bbox_to_anchor=(.5, .957), ncols=3, frameon=False, fontsize=12)
    return axes


def draw_timing_summary(fig, panel, cumulative, top, bottom, event_label="ridge"):
    before, by_day_zero = cumulative[np.searchsorted(RELATIVE_DAYS, [-1, 0])]
    after = 1-by_day_zero
    height = TIMING_SUMMARY_HEIGHT / fig.get_figheight()
    position = panel.get_position()
    y = (top + bottom) / (2 * fig.bbox.height) - height / 2
    summary = fig.add_axes((position.x0, y, position.width, height))
    xmin, xmax = panel.get_xlim()
    summary.set(xlim=(xmin, xmax), ylim=(0, 1))
    summary.set_axis_off()

    # Align the colored time categories with the day axis. The labels give the fractions.
    edges = (xmin, -BAR_WIDTH/2, BAR_WIDTH/2, xmax)
    for left, width, color in zip(edges[:-1], np.diff(edges), TIMING_SUMMARY_COLORS, strict=True):
        summary.barh(.68, width, left=left, height=.59, color=color, edgecolor="white", linewidth=.6)
    summary.text((xmin+edges[1])/2, .68, f"Before {event_label}  {before:.1%}",
                 ha="center", va="center", fontsize=10.5)
    summary.text((xmax+edges[2])/2, .68, f"After {event_label}  {after:.1%}",
                 ha="center", va="center", fontsize=10.5)


def render(case, maps, coverage, path, bars=None, states=None, limits=None, weighting=None,
           lwa_label=LWA_LABEL, temperature_label=T2M_LABEL, paper_layout=False, bounds=None,
           event_label="ridge", minimum_count=50):
    fig = plt.figure(figsize=(12.4, 9.5) if bars is None else (13.8, 10.4), layout="constrained")
    layout_options = ({"rect": (0, 0, 1, .95)} if bars is None else
                      {"rect": (.025, .025, .95, .91)})
    fig.get_layout_engine().set(**layout_options)
    if bars is None:
        layout = fig.add_gridspec(2, 1, height_ratios=(3.0, 4.65))
        upper = layout[0].subgridspec(1, 3, width_ratios=(1, 10, 1))
    else:
        layout = fig.add_gridspec(3, 1, height_ratios=(3.0, .76, 4.65))
        upper = layout[0].subgridspec(1, 2, wspace=.10)
        upper_axes = draw_local_composites(fig, upper, bars, states, limits, lwa_label, temperature_label,
                                           bounds, event_label=event_label)
        if bounds is not None:
            weighting += " · Shading: 95% pointwise CIs (summer-year bootstrap)"
        fig.suptitle(weighting, fontsize=15)
    subgrid = layout[-1].subgridspec(1, 4, width_ratios=(.65, 4, 4, .65), wspace=.055)
    axes = [fig.add_subplot(subgrid[0, j]) for j in (1, 2)]
    image = draw_composite_row(axes, *maps, TIMING_LIMIT, minimum_count, cmap_name=TIMING_CMAP,
                               contour_label_size=11)
    for ax, heading in zip(axes, ("onset", "termination"), strict=True):
        ax.set_title(heading, fontsize=15, pad=7)
        ax.xaxis.label.set_size(AXIS_LABEL_SIZE)
        ax.tick_params(labelsize=TICK_SIZE)
    axes[0].set_ylabel("Latitude offset (°)", fontsize=AXIS_LABEL_SIZE, labelpad=MAP_LABEL_PAD)
    axes[1].tick_params(axis="y", labelleft=False)
    if bars is None:
        time_ax = draw_case(fig, upper[0, 1], case, coverage, image)
    bar = fig.colorbar(image, ax=axes, location="bottom", shrink=.89, pad=.075,
                       extend="both", ticks=np.linspace(-TIMING_LIMIT, TIMING_LIMIT, 5))
    bar.set_label(f"Mean local timing difference (heatwave − {event_label}; days)", fontsize=AXIS_LABEL_SIZE)
    bar.ax.tick_params(labelsize=TICK_SIZE)
    for tip, label, start, align in ((-.07, f"Heatwave leads {event_label}", .10, "left"),
                                     (1.07, f"Heatwave lags {event_label}", .90, "right")):
        bar.ax.annotate(label, xy=(tip, 1.43), xytext=(start, 1.43), xycoords="axes fraction",
                        ha=align, va="center", fontsize=15, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-|>", color=".25", linewidth=2.0,
                                        mutation_scale=16, relpos=(0 if align=="left" else 1, .5)))
    fig.canvas.draw()
    fig.set_layout_engine("none")
    if paper_layout:
        # Freeze the colorbar before enlarging the equal-aspect maps.
        colorbar_position = bar.ax.get_position().frozen()
        for ax, shift in zip(axes, PAPER_MAP_X_SHIFT, strict=True):
            position = ax.get_position()
            width = position.width * PAPER_MAP_SCALE
            height = position.height * PAPER_MAP_SCALE
            ax.set_position([position.x0 + shift - (width-position.width)/2,
                             position.y0, width, height])
        axes[1].set_ylabel("Latitude offset (°)", fontsize=AXIS_LABEL_SIZE, labelpad=MAP_LABEL_PAD)
        axes[1].tick_params(axis="y", labelleft=True)
        for ax in upper_axes:
            ax.set_title("", loc="left")
        fig.canvas.draw()
        np.testing.assert_allclose(bar.ax.get_position().bounds, colorbar_position.bounds, atol=1e-9)
    renderer = fig.canvas.get_renderer()
    lat_label = axes[0].yaxis.label.get_window_extent(renderer)
    onset_title = axes[0].title.get_window_extent(renderer)
    left = (lat_label.x0+lat_label.x1)/2/fig.bbox.width
    lower_y = onset_title.y0/fig.bbox.height
    if bars is None:
        upper_y = time_ax.get_position().y1 + 8/(72*fig.get_figheight())
        year = case[0][0].year
        fig.text(left, upper_y, f"(a) Western Russia ({CASE_POINT[0]:.0f}°N, {CASE_POINT[1]:.0f}°E), {year}",
                 fontsize=PANEL_LABEL_SIZE, ha="left", va="bottom")
        fig.text(left, lower_y, "(b)", fontsize=PANEL_LABEL_SIZE, ha="left", va="bottom")
    else:
        top = min(ax.xaxis.label.get_window_extent(renderer).y0 for ax in upper_axes)
        bottom = max(ax.title.get_window_extent(renderer).y1 for ax in axes)
        assert top - bottom >= (TIMING_SUMMARY_HEIGHT + .08) * fig.dpi
        for panel, cumulative in zip(upper_axes, bars, strict=True):
            draw_timing_summary(fig, panel, cumulative, top, bottom, event_label=event_label)
        if paper_layout:
            for ax, label in zip(upper_axes, ("(a)", "(b)"), strict=True):
                title = ax.yaxis.label.get_window_extent(renderer)
                x = title.x0 / fig.bbox.width
                y = max(title.y1 / fig.bbox.height, ax.get_position().y1) + 2/(72*fig.get_figheight())
                fig.text(x, y, label, fontsize=PANEL_LABEL_SIZE, ha="left", va="bottom")
            for ax, label in zip(axes, ("(c)", "(d)"), strict=True):
                x = ax.yaxis.label.get_window_extent(renderer).x0 / fig.bbox.width
                fig.text(x, lower_y, label, fontsize=PANEL_LABEL_SIZE, ha="left", va="bottom")
        else:
            for ax, label in zip(axes, ("(c)", "(d)"), strict=True):
                fig.text(ax.get_position().x0, lower_y, label,
                         fontsize=PANEL_LABEL_SIZE, ha="left", va="bottom")
    tmp = path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=260)
    tmp.replace(path)
    plt.close(fig)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local-composites", action="store_true",
                      help="Write grid-cell-weighted and event-pair-weighted cumulative Fig. 2 variants.")
    mode.add_argument("--peak-box-composite", action="store_true",
                      help="Write an event-pair-weighted variant with fixed peak-center box means.")
    mode.add_argument("--active-heatwave-temperature", action="store_true",
                      help="Write the event-pair-weighted variant with temperature within active heatwaves.")
    mode.add_argument("--active-heatwave-sampling", action="store_true",
                      help="Write the event-pair-weighted variant with both fields within active heatwaves.")
    parser.add_argument("--grid-cell-weighted", action="store_true",
                        help="Give each shared cell within each pair equal weight in the active-temperature figure.")
    args = parser.parse_args()
    if args.grid_cell_weighted and not args.active_heatwave_temperature:
        parser.error("--grid-cell-weighted requires --active-heatwave-temperature")
    weighting_index = 0 if args.grid_cell_weighted else 1
    cfg = yaml.safe_load(RIDGE_CONFIG.read_text())["output"]
    match = yaml.safe_load((CONFIG/"AGUA_analysis_ridge_heatwave_frequency.yaml").read_text())
    hw = yaml.safe_load((CONFIG/match["heatwave_config"]).read_text())["output"]
    scope = cfg["directory"]
    directory = Path(cfg["root"])/scope
    hw_path = Path(hw["data_root"])/hw["directory"]/f"heatwave_{hw['directory']}_{hw['suffix']}.nc"
    dest = ROOT/"figs/AGUA_analysis"/scope.replace("JRA3Q_", "JRA3Q_NH_", 1)/"displacement"
    ridges = pd.read_csv(directory/f"events_{scope}.csv", parse_dates=["start", "end", "peak_date"]
                         ).set_index("event_id", verify_integrity=True)
    observations = pd.read_csv(directory/f"event_days_{scope}.csv", parse_dates=["date"],
                               usecols=["date", "event_id", "mask_observation", "peak_lat", "peak_lon"])
    heatwaves = pd.read_csv(hw_path.with_suffix(".csv"), parse_dates=["start", "end", "peak_date"],
                            usecols=["event_id", "start", "end", "peak_date"]).set_index("event_id", verify_integrity=True)
    ref = yaml.safe_load((CONFIG/"AGUA_analysis_NH_peak_t2m.yaml").read_text())
    active_fields = ()
    if args.active_heatwave_sampling:
        active_fields = ("LWA_A", "t2m_anomaly")
    elif args.active_heatwave_temperature:
        active_fields = ("t2m_anomaly",)
    composite_reference = ref if args.local_composites or args.peak_box_composite or active_fields else None
    maps, timing = load_maps(ridges, observations, directory/f"event_masks_{scope}.nc",
                             heatwaves, hw_path, dest, CASE_POINT, composite_reference,
                             peak_box=args.peak_box_composite, active_fields=active_fields,
                             bootstrap_weighting=weighting_index if args.active_heatwave_temperature else None)
    if args.peak_box_composite:
        bar_sets, states = timing
        low = states.min(axis=(0, 2))
        high = states.max(axis=(0, 2))
        padding = .12*(high-low)
        limits = np.stack((low-padding, high+padding))
        path = dest/f"{Path(TARGET).stem}_local_cumulative_event_pair_weighted_peak_box_lonlat{PEAK_BOX_HALF_WIDTH}.png"
        render(None, maps, None, path, bars=bar_sets[1], states=states, limits=limits,
               weighting=f"Equal weight per ridge–heatwave pair · Fixed ridge peak-center box (±{PEAK_BOX_HALF_WIDTH}°)")
    elif args.local_composites or active_fields:
        bar_sets, states, *intervals = timing
        bounds = intervals[0] if intervals else None
        low = states.min(axis=(0, 1, 3))
        high = states.max(axis=(0, 1, 3))
        if bounds is not None:
            low = np.minimum(low, bounds[0].min(axis=(0, 2)))
            high = np.maximum(high, bounds[1].max(axis=(0, 2)))
        padding = .12*(high-low)
        limits = np.stack((low-padding, high+padding))
        pair_label = "Equal weight per ridge–heatwave pair"
        if active_fields:
            suffix = "active_heatwave_lwa_t2m" if args.active_heatwave_sampling else "active_heatwave_t2m"
            sample_name = "grid_cell_weighted" if args.grid_cell_weighted else "event_pair_weighted"
            weighting_label = ("One sample per shared grid cell in each matched pair"
                               if args.grid_cell_weighted else "Equal base weight per ridge–heatwave pair")
            path = dest/f"{Path(TARGET).stem}_local_cumulative_{sample_name}_{suffix}.png"
            render(None, maps, None, path, bars=bar_sets[weighting_index], states=states[weighting_index],
                   limits=limits, weighting=weighting_label,
                   lwa_label=ACTIVE_LWA_LABEL if args.active_heatwave_sampling else LWA_LABEL,
                   temperature_label=ACTIVE_T2M_LABEL, paper_layout=args.active_heatwave_temperature,
                   bounds=bounds)
        else:
            for bars, state, label, suffix in zip(
                    bar_sets, states, ("Equal weight per grid-cell sample", pair_label),
                    ("grid_cell_weighted", "event_pair_weighted"), strict=True):
                path = dest/f"{Path(TARGET).stem}_local_cumulative_{suffix}.png"
                render(None, maps, None, path, bars=bars, states=state, limits=limits, weighting=label)
    else:
        case = load_case(CASE_POINT, ref, timing)
        render(case, maps, timing, dest/TARGET)


if __name__ == "__main__":
    main()
