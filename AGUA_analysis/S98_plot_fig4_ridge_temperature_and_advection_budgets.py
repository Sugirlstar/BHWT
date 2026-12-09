"""Combine onset/end temperature budgets and end advection decomposition for summer ridges."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from netCDF4 import Dataset
import numpy as np
import pandas as pd
import xarray as xr

from S5_peak_ridge_evolution import grid_cell_areas
from S57_eulerian_temperature import HALF, SCRATCH, budget_error, field_attrs, path_for
from S58_eulerian_temperature_products import DPI, INTERVAL_LABEL, STYLE
from S59_eulerian_temperature_heatwave_fraction import FRACTION, box_indices, heatwave_masks
from S60_cooccurred_heatwave_temperature import read_year
from S75_temperature_budget_uncertainty import TERMS, intervals
from S78_plot_hadv_decomposition import ALL_PRODUCT, CURVES
from S88_plot_ridge_onset_end_composites import DEST, T2M, box_temperature, load, temperature_limits
from S93_plot_ridge_heatwave_frequency import PAIR_STEM

FILENAME = "NH_MJJAS_ridge_temperature_budget_and_HADV_decomposition.png"
COOCCURRING_FILENAME = "NH_MJJAS_ridge_temperature_budget_and_HADV_decomposition_cooccurred_heatwaves.png"
RAW_COOCCURRING_FILENAME = f"Fig4_{COOCCURRING_FILENAME.removesuffix('.png')}_raw_temperature_tendency.png"
CLIMATOLOGICAL_HADV = "HADV_climatology"
RAW_DECOMPOSITION_STYLES = {
    "HADV": ("Total horizontal advection", "#bf2937", "-"),
    CLIMATOLOGICAL_HADV: ("Climatological HADV", "#454b51", "--"),
    **{term: style for term, style in CURVES.items() if term != "HADV"},
}
FIGSIZE = (15.5, 9.4)
VERTICAL_FIGSIZE = (7.25, 14.0)
ADVECTION_RED = "#bf2937"
BAR_GRAY = "#a2a6ab"
AREA_FRACTION = "heatwave_area_fraction"
MASK_BATCH_DAYS = 64
BUDGET_T2M = "#93452e"
BUDGET_COLORS = {"HADV": ADVECTION_RED, "RAD": "#d4a20b"}
DECOMPOSITION_STYLES = {**CURVES, "HADV": (CURVES["HADV"][0], ADVECTION_RED, "-")}
DECOMPOSITION_COLORS = {
    "HADV": ADVECTION_RED,
    "ubar_dTx": "#2472ab",
    "vbar_dTy": "#138b8b",
    "up_dTbarx": "#d47422",
    "vp_dTbary": "#cb6393",
    "nonlinear": "#8a5a3f",
}


def heatwave_area_fraction(events, mask_path=None, heatwave_ids=None, hemisphere="NH"):
    if mask_path is None:
        mask_path, heatwave_ids = heatwave_masks()
    with xr.open_dataset(mask_path) as source:
        lat, lon = source.lat.values, source.lon.values
        calendar = pd.DatetimeIndex(source.time.values)
        assert calendar.is_unique and source.event_id.dims == ("time", "lat", "lon")
    np.testing.assert_allclose(np.abs(np.diff(lat)), 1.25)
    np.testing.assert_allclose(np.abs(np.diff(lon)), 1.25)
    areas = grid_cell_areas(lat, lon, radius=1).reshape(len(lat), len(lon))
    boxes = [box_indices(lat, lon, y, x, hemisphere=hemisphere) for y, x in
             zip(events.peak_core_centroid_lat.values, events.peak_core_centroid_lon.values, strict=True)]
    box_areas = [areas[box] for box in boxes]
    totals = np.array([weights.sum() for weights in box_areas])
    assert (totals > 0).all()

    dates = events.date.transpose("alignment", "event", "lag")
    shape = dates.shape
    index = calendar.get_indexer(dates.values.ravel())
    assert (index >= 0).all()
    event_indices = np.broadcast_to(np.arange(shape[1])[None, :, None], shape).ravel()
    by_day = pd.Series(index).groupby(index).indices
    days = np.array(sorted(by_day))
    fractions = np.empty(len(index))
    with Dataset(mask_path) as source:
        labels = source["event_id"]
        for first in range(0, len(days), MASK_BATCH_DAYS):
            batch = days[first:first+MASK_BATCH_DAYS]
            for day, grid in zip(batch, labels[batch], strict=True):
                missing = np.ma.count_masked(grid)
                if missing:
                    raise ValueError(f"Heatwave mask has {missing:,} missing cells on {calendar[day].date()}")
                covered = np.isin(np.asarray(grid), heatwave_ids)
                for slot in by_day[day]:
                    event = event_indices[slot]
                    fractions[slot] = box_areas[event][covered[boxes[event]]].sum()/totals[event]
    assert ((fractions >= 0) & (fractions <= 1+1e-12)).all()
    season = "SH NDJFM" if hemisphere == "SH" else "NH MJJAS"
    return xr.DataArray(fractions.reshape(shape), dims=dates.dims, coords=dates.coords,
                        attrs={"units": "1", "long_name": f"Fraction of the fixed ridge box area covered by {season} heatwaves"})


def raw_temperature_budget(events, workers=6, *, width=15,
                           centers=("peak_core_centroid_lat", "peak_core_centroid_lon")):
    dates = events.date.transpose("alignment", "event", "lag")
    event = np.broadcast_to(np.arange(events.sizes["event"])[None, :, None], dates.shape)
    frame = pd.DataFrame({"date": dates.values.ravel(), "event": event.ravel()})
    requests = frame.drop_duplicates().reset_index(drop=True)
    inverse = pd.MultiIndex.from_frame(requests).get_indexer(pd.MultiIndex.from_frame(frame))
    assert (inverse >= 0).all()
    with xr.open_dataset(path_for("temperature_budget", int(requests.date.dt.year.iloc[0]))) as source:
        lat, lon = source.lat.values, source.lon.values
    boxes = [box_indices(lat, lon, y, x, width) for y, x in
             zip(events[centers[0]].values, events[centers[1]].values, strict=True)]
    if "within_anomaly_calendar" in events:
        accepted = events.within_anomaly_calendar.transpose(*dates.dims).values.ravel().astype(bool)
        rows_to_read = requests.loc[np.unique(inverse[accepted])]
    else:
        rows_to_read = requests
    values = np.full((len(requests), len(TERMS)+2), np.nan)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [(rows.index, pool.submit(read_year, int(year), rows.date.to_numpy(), rows.event.to_numpy(),
                                          boxes, lat, lon, "temperature_budget", tuple(TERMS), padding=HALF))
                 for year, rows in rows_to_read.groupby(rows_to_read.date.dt.year)]
        for rows, task in tasks:
            values[rows] = task.result()
    raw = xr.Dataset(
        {term: (dates.dims, values[inverse, j].reshape(dates.shape), field_attrs(term))
         for j, term in enumerate(TERMS)}, coords=dates.coords)
    for term in TERMS:
        np.testing.assert_array_equal(raw[term].notnull(), events[term].transpose(*dates.dims).notnull())
    max_error = float(abs(budget_error(raw)).max())
    assert max_error < 5e-5
    print(f"Raw Eulerian closure max error {max_error:.3g} K/day across {len(requests):,} unique ridge-days",
          flush=True)
    return raw


def raw_advection_decomposition(events, raw_hadv):
    anomaly = events.HADV
    xr.testing.assert_equal(anomaly.notnull(), raw_hadv.notnull())
    result = events.assign({CLIMATOLOGICAL_HADV: raw_hadv-anomaly, "HADV": raw_hadv})
    terms = [key for key in RAW_DECOMPOSITION_STYLES if key != "HADV"]
    total = result[terms].to_array().sum("variable", skipna=False)
    np.testing.assert_array_equal(total.notnull(), raw_hadv.notnull())
    error = float(abs(total-raw_hadv).max())
    assert error < 2e-5
    print(f"Raw HADV closure max error {error:.3g} K/day", flush=True)
    return result


def load_composites(cooccurring_only=False, raw_tendency=False):
    assert not raw_tendency or cooccurring_only
    events = load().drop_vars("group")
    assert events.sizes["event"] == 2023
    if cooccurring_only:
        pairs = pd.read_csv(SCRATCH/PAIR_STEM)
        assert len(pairs) and not pairs.duplicated(["ridge_id", "heatwave_id"]).any()
        ridge_ids = pairs.ridge_id.unique()
        assert pd.Index(ridge_ids).isin(events.event.values).all()
        events = events.isel(event=events.event.isin(ridge_ids))
        assert events.sizes["event"] == len(ridge_ids)
        print(f"Selected {len(ridge_ids):,} ridges from {len(pairs):,} summer event pairs.", flush=True)
    with xr.open_dataset(path_for(f"{ALL_PRODUCT}_event_series")) as source:
        assert source.complete == 1
        aligned = source.sel(event=events.event)
        end = events.sel(alignment="end", drop=True)
        for key in ("event", "lag", "date", "HADV", FRACTION):
            xr.testing.assert_equal(aligned[key].reset_coords(drop=True), end[key].reset_coords(drop=True))
        end_t2m = aligned[T2M].reset_coords(drop=True).load()
        if cooccurring_only:
            decomp_events = aligned[[*CURVES, FRACTION, T2M]].reset_coords(drop=True).load()

    dims, values, attrs = box_temperature(events.sel(alignment=["onset"]))
    onset_t2m = xr.DataArray(values, dims=dims, attrs=attrs,
                             coords={"alignment": ["onset"], "event": events.event, "lag": events.lag})
    events[T2M] = xr.concat([onset_t2m, end_t2m.expand_dims(alignment=["end"])], dim="alignment")
    events[AREA_FRACTION] = heatwave_area_fraction(events)
    if raw_tendency:
        raw = raw_temperature_budget(events)
        raw_hadv = raw.HADV.sel(alignment="end", drop=True)
        decomp_events = raw_advection_decomposition(decomp_events, raw_hadv)
        events = events.assign({term: raw[term] for term in TERMS})
    budget_mean = events[[*TERMS, FRACTION, AREA_FRACTION, T2M]].mean("event")
    budget_ci = intervals(events)
    for alignment in ("onset", "end"):
        row = budget_mean.sel(alignment=alignment, lag=0)
        print(f"{alignment} day 0 heatwave area fraction: {100*row[AREA_FRACTION].item():.3f}% "
              f"(old grid-cell fraction: {100*row[FRACTION].item():.3f}%)", flush=True)

    if cooccurring_only:
        styles = RAW_DECOMPOSITION_STYLES if raw_tendency else CURVES
        assert all(np.isfinite(decomp_events[key]).all() for key in styles)
        decomposition = decomp_events.mean("event")
        decomp_ci = intervals(decomp_events, list(styles))
    else:
        with xr.open_dataset(path_for(f"{ALL_PRODUCT}_composite")) as source:
            assert source.complete == 1 and (source.event_count == events.sizes["event"]).all()
            decomposition = source.sel(group="all", drop=True).load()
        decomp_ci = xr.concat(
            [decomposition[[f"{term}_ci_{bound}" for term in CURVES]].rename(
                {f"{term}_ci_{bound}": term for term in CURVES}) for bound in ("lower", "upper")],
            dim=xr.IndexVariable("bound", ["lower", "upper"]),
        )
    xr.testing.assert_allclose(decomposition[["HADV", FRACTION, T2M]],
                               budget_mean.sel(alignment="end", drop=True)[["HADV", FRACTION, T2M]],
                               rtol=0, atol=1e-10)
    xr.testing.assert_allclose(decomp_ci.HADV, budget_ci.HADV.sel(alignment="end", drop=True),
                               rtol=0, atol=1e-10)
    return budget_mean, budget_ci, decomposition, decomp_ci, events.sizes["event"]


def padded_limits(bands):
    values = bands.to_array().values
    low, high = values.min(), values.max()
    pad = .08*(high-low)
    return low-pad, high+pad


def draw_panel(fig, slot, mean, bands, styles, colors, title, phase, ylabel, tendency_limits,
               fraction_limit=None, t2m_limits=None, hadv_width=2, event_label="ridge", bars_slot=None,
               vertical=False):
    if fraction_limit is not None and bars_slot is None:
        grid = slot.subgridspec(2, 1, height_ratios=(3.15, 1), hspace=.045)
        slot, bars_slot = grid[0], grid[1]
    ax = fig.add_subplot(slot)
    lags = mean.lag.values
    xlabel = f"Days from {event_label} {phase}"

    for key, (label, original_color, linestyle) in styles.items():
        color = colors.get(key, original_color)
        ax.fill_between(lags, bands[key].sel(bound="lower"), bands[key].sel(bound="upper"),
                        color=color, alpha=.15, linewidth=0)
        ax.plot(lags, mean[key], color=color, ls=linestyle, lw=hadv_width if key == "HADV" else 1.65,
                label=label, zorder=4 if key == "HADV" else 3)
    ax.axhline(0, color=".67", lw=.75)
    if vertical:
        ax.set_title(title, loc="left", x=-.09, fontsize=14, fontweight="normal")
    else:
        ax.set_title(title, loc="left", fontsize=13)
    ax.set(ylabel=ylabel, ylim=tendency_limits, xlim=(lags[0]-.7, lags[-1]+.7))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.axvline(0, color=".48", lw=.85, ls=":", zorder=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=".88", lw=.65)
    ax.tick_params(labelsize=9)
    if bars_slot is None:
        ax.set(xlabel=xlabel, xticks=lags)
        return ax.get_legend_handles_labels()

    ax.tick_params(axis="x", labelbottom=False)
    bars = fig.add_subplot(bars_slot, sharex=ax)
    temperature = bars.twinx()
    bars.bar(lags, 100*mean[AREA_FRACTION], color=BAR_GRAY, width=.76, zorder=2)
    bars.set(xlabel=xlabel, ylabel="Heatwave\narea fraction (%)",
             xticks=lags, ylim=(0, fraction_limit))
    bars.yaxis.set_major_locator(MaxNLocator(3))
    temperature.plot(lags, mean[T2M], color=BUDGET_T2M, lw=1.7, marker="o", ms=3)
    temperature.set(ylabel="T2m anomaly (K)", ylim=t2m_limits)
    temperature.yaxis.label.set_color(BUDGET_T2M)
    temperature.tick_params(axis="y", colors=BUDGET_T2M, labelsize=9)
    temperature.spines["right"].set_color(BUDGET_T2M)
    temperature.yaxis.set_major_locator(MaxNLocator(3))
    bars.axvline(0, color=".48", lw=.85, ls=":", zorder=3)
    bars.set_axisbelow(True)
    bars.grid(axis="y", color=".88", lw=.65)
    bars.tick_params(labelsize=9)
    return ax.get_legend_handles_labels()


def draw(budget, budget_ci, decomposition, decomp_ci, n, cooccurring_only=False, *,
         event_label="ridge", output=None, raw_tendency=False, hemisphere="NH", vertical=False):
    fig = plt.figure(figsize=VERTICAL_FIGSIZE if vertical else FIGSIZE, layout="constrained")
    fig.get_layout_engine().set(w_pad=.1, h_pad=.08)
    if vertical:
        rows = fig.add_gridspec(7, 1, height_ratios=(3.15, 1, 3.15, 1, .55, 3.15, .65))
        budget_slots = [(rows[0], rows[1]), (rows[2], rows[3])]
        budget_legend_slot, decomp_slot, decomp_legend_slot = rows[4], rows[5], rows[6]
    else:
        columns = fig.add_gridspec(1, 2, width_ratios=(1, 1.23), wspace=.07)
        left = columns[0].subgridspec(3, 1, height_ratios=(1, 1, .19), hspace=.07)
        right = columns[1].subgridspec(4, 1, height_ratios=(.38, 1.25, .22, .38), hspace=.04)
        budget_slots = [(left[0], None), (left[1], None)]
        budget_legend_slot, decomp_slot, decomp_legend_slot = left[2], right[1], right[2]
    fraction_limit = 132*float(budget[AREA_FRACTION].max())
    t2m_limits = temperature_limits(budget)
    budget_limits = padded_limits(budget_ci)
    raw_ylabel = "Temperature tendency\n(K day⁻¹)" if vertical else "Temperature tendency (K day⁻¹)"
    for i, (alignment, phase) in enumerate((("onset", "onset"), ("end", "termination"))):
        legend = draw_panel(
            fig, budget_slots[i][0], budget.sel(alignment=alignment), budget_ci.sel(alignment=alignment),
            STYLE, BUDGET_COLORS, f"({chr(97+i)}) Temperature budget at {event_label} {phase}", phase,
            (raw_ylabel if raw_tendency else "Temperature tendency\nanomaly (K day⁻¹)"),
            budget_limits, fraction_limit, t2m_limits,
            event_label=event_label, bars_slot=budget_slots[i][1], vertical=vertical,
        )
    budget_legend = fig.add_subplot(budget_legend_slot)
    budget_legend.axis("off")
    budget_legend.legend(*legend, ncols=3, loc="center", frameon=False, fontsize=11, columnspacing=1.0)

    styles = RAW_DECOMPOSITION_STYLES if raw_tendency else DECOMPOSITION_STYLES
    legend = draw_panel(fig, decomp_slot, decomposition, decomp_ci, styles, DECOMPOSITION_COLORS,
                        f"(c) Horizontal advection decomposition at {event_label} termination", "termination",
                        "Horizontal advection (K day⁻¹)" if raw_tendency else "Horizontal advection anomaly (K day⁻¹)",
                        padded_limits(decomp_ci), hadv_width=3.0, event_label=event_label, vertical=vertical)
    decomp_legend = fig.add_subplot(decomp_legend_slot)
    decomp_legend.axis("off")
    decomp_legend.legend(*legend, ncols=4 if vertical else 3, loc="center", frameon=False,
                         fontsize=11 if vertical or raw_tendency else 12,
                         columnspacing=1.25 if vertical else 2.0)

    if event_label == "heatwave":
        title = (f"Northern Hemisphere summer heatwaves co-occurring with ridges (N = {n:,})"
                 "\nFixed ±15° box centered on the heatwave peak-day centroid")
    elif event_label == "Type I blocking":
        cohort = " co-occurring with heatwaves" if cooccurring_only else ""
        title = (f"Northern Hemisphere summer Type I blocking{cohort} (May–September, N = {n:,})"
                 "\nFixed ±15° box centered on the blocking peak-day center")
    else:
        cohort = " co-occurring with heatwaves" if cooccurring_only else ""
        if vertical and cohort:
            cohort = "\n" + cohort.strip()
        region, season = ("Southern", "November–March") if hemisphere == "SH" else ("Northern", "May–September")
        title = f"Temperature budget of {region} Hemisphere summer ridges{cohort} ({season}, N = {n:,})"
    fig.suptitle(title, fontsize=14 if vertical else 16, fontweight="semibold")
    fig.supxlabel(INTERVAL_LABEL, fontsize=11)
    if output is None:
        output = DEST/(COOCCURRING_FILENAME if cooccurring_only else FILENAME)
        if raw_tendency:
            output = DEST/RAW_COOCCURRING_FILENAME
        if vertical:
            output = output.with_stem(f"{output.stem}_vertical")
    temporary = output.with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=DPI, facecolor="white")
    temporary.replace(output)
    plt.close(fig)
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cooccurring-only", action="store_true",
                        help="Use only ridges co-occurring with at least one summer heatwave")
    parser.add_argument("--raw-temperature-tendency", action="store_true",
                        help="Plot the raw temperature budget of the co-occurring ridge cohort")
    parser.add_argument("--vertical", action="store_true", help="Stack panels (a), (b), and (c) in one column")
    args = parser.parse_args()
    if args.raw_temperature_tendency and not args.cooccurring_only:
        parser.error("--raw-temperature-tendency requires --cooccurring-only")
    draw(*load_composites(args.cooccurring_only, args.raw_temperature_tendency),
         cooccurring_only=args.cooccurring_only, raw_tendency=args.raw_temperature_tendency,
         vertical=args.vertical)
