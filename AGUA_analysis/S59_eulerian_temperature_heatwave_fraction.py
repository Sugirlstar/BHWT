"""Add tracked heatwave grid-cell fractions to onset and end budget composites."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import h5py
from netCDF4 import Dataset
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S57_eulerian_temperature import CFG, CLOSURE, CONFIG, FIGURES, TERMS, budget_error, dates_for_year, field_attrs, path_for
from S58_eulerian_temperature_products import DPI, FIGURE_STEM, INTERVAL_LABEL, YEARS, plot_budget_lines, save

FIGSIZE = (11.8, 5.45)
HEATWAVE_COLOR = "#b98337"
BASE = "ridge_temperature_budget"
FRACTION = "heatwave_grid_fraction"


def box_indices(lat, lon, lat0, lon0, width=CFG["events"]["half_width_degrees"], *, hemisphere="NH"):
    dy = lat - lat0
    dx = (lon - lon0 + 180) % 360 - 180
    region = lat <= 0 if hemisphere == "SH" else lat >= 0
    return np.ix_(np.flatnonzero((dy >= -width) & (dy < width) & region),
                  np.flatnonzero((dx >= -width) & (dx < width)))


def heatwave_masks():
    box = yaml.safe_load((CONFIG/"AGUA_analysis_summer_ridge_peak_box_timeseries.yaml").read_text())
    match = yaml.safe_load((CONFIG/box["ridge_heatwave_config"]).read_text())
    cfg = yaml.safe_load((CONFIG/match["heatwave_config"]).read_text())["output"]
    scope = cfg["directory"]
    root = Path(cfg["data_root"])/scope
    stem = f"heatwave_{scope}_{cfg['suffix']}"
    hw = pd.read_csv(root/f"{stem}.csv", usecols=["event_id", "hemisphere", "peak_date"],
                     parse_dates=["peak_date"])
    assert hw.event_id.is_unique and hw.event_id.gt(0).all()
    ids = hw.loc[hw.hemisphere.eq(box["region"]) & hw.peak_date.dt.month.isin(box["peak_months"]), "event_id"]
    assert len(ids)
    return root/f"{stem}.nc", ids.to_numpy()


def add_heatwave_fraction(events, mask_path, ids):
    with xr.open_dataset(mask_path) as ds:
        lat, lon = ds.lat.values, ds.lon.values
        dates = pd.DatetimeIndex(ds.time.values)
        assert ds.event_id.dims == ("time", "lat", "lon") and dates.is_unique
    boxes = [box_indices(lat, lon, a, b)
             for a, b in zip(events.peak_core_centroid_lat.values, events.peak_core_centroid_lon.values)]
    shape = events.date.shape
    index = dates.get_indexer(events.date.values.ravel())
    assert (index >= 0).all()
    counts = np.zeros(shape, dtype="int32")
    denominators = counts.copy()
    missing = counts.copy()
    with Dataset(mask_path) as ds:
        groups = pd.Series(np.arange(index.size)).groupby(index)
        requested = np.array(sorted(groups.indices))
        grids = ds["event_id"][requested]
        for labels, k in zip(grids, requested):
            slots = groups.get_group(k)
            present = ~np.ma.getmaskarray(labels)
            covered = np.isin(np.asarray(labels), ids) & present
            for slot in slots:
                ev, lag = divmod(slot, shape[1])
                ij = boxes[ev]
                counts[ev, lag] = covered[ij].sum()
                denominators[ev, lag] = present[ij].sum()
                missing[ev, lag] = present[ij].size - denominators[ev, lag]
    dims = ("event", "lag")
    frac = np.divide(counts, denominators, out=np.full(shape, np.nan), where=denominators>0)
    events[FRACTION] = (dims, frac, {"units": "1",
        "long_name": "Fraction of grid cells covered by a tracked NH MJJAS heatwave",
        "method": "Cell counts on the original 1.25-degree heatwave mask in the full peak-centered box",
        "source": str(mask_path)})
    events["heatwave_grid_cells"] = (dims, counts)
    events["valid_heatwave_mask_cells"] = (dims, denominators)
    events["missing_heatwave_mask_cells"] = (dims, missing)
    print("Heatwave mask missing event-box cell samples", int(missing.sum()), flush=True)
    assert np.all((counts >= 0) & (counts <= denominators)) and (denominators > 0).all()


def onset_budget(end, starts):
    dates = starts.to_numpy()[:, None] + pd.to_timedelta(end.lag.values, unit="D").values[None, :]
    # Reuse identical event/date samples already computed for the end alignment.
    offsets = (dates-end.end.values[:, None]).astype("timedelta64[D]").astype(int)
    cached = np.isin(offsets, end.lag.values)
    rows, columns = np.nonzero(cached)
    source_lag = pd.Index(end.lag.values).get_indexer(offsets[rows, columns])
    unseen = np.flatnonzero(~cached.ravel())
    sample = pd.DataFrame({"date": dates.ravel()[unseen], "slot": unseen})
    with xr.open_dataset(path_for("temperature_budget_anomaly", YEARS[0])) as ds:
        lat, lon = ds.lat.values, ds.lon.values
    boxes, weights = [], []
    for a, b in zip(end.peak_core_centroid_lat.values, end.peak_core_centroid_lon.values):
        ij = box_indices(lat, lon, a, b)
        boxes.append(ij)
        weights.append(np.broadcast_to(np.cos(np.deg2rad(lat[ij[0]])),
                                       (ij[0].size, ij[1].size)))
    out = end[["peak_date", "end", "peak_core_centroid_lat", "peak_core_centroid_lon", "score"]].copy(deep=True)
    out = out.assign_coords(lag=end.lag)
    out["start"] = ("event", starts.to_numpy())
    out["date"] = (("event", "lag"), dates)
    out.lag.attrs["long_name"] = "Days from the first tracked ridge day"
    np.testing.assert_array_equal(out.date.sel(lag=0), starts.to_numpy())
    assert out.group.dims == ("event",)
    data = {key: np.full(dates.shape, np.nan) for key in (*TERMS, "valid_area_fraction", "valid_grid_cells")}
    for key, values in data.items():
        values[rows, columns] = end[key].values[rows, source_lag]
    print("Reused end-aligned event-days", int(cached.sum()), flush=True)
    for year, rows in sample.groupby(sample.date.dt.year):
        days = pd.DatetimeIndex(rows.date.unique()).sort_values()
        indices = dates_for_year(year).get_indexer(days)
        if (indices < 0).any():
            raise ValueError(f"Onset lags outside anomaly archive: {days[indices < 0]}")
        selections = [(days.get_loc(row.date), *divmod(row.slot, dates.shape[1]))
                      for row in rows.itertuples(index=False)]
        # Each file is opened once. Read the sorted unique dates in one HDF5
        # selection per field, then reduce all of that year's boxes in memory.
        y0 = min(int(boxes[ev][0][0, 0]) for _, ev, _ in selections)
        y1 = max(int(boxes[ev][0][-1, 0]) for _, ev, _ in selections)+1
        cuts = [(boxes[ev][0]-y0, boxes[ev][1]) for _, ev, _ in selections]
        with h5py.File(path_for("temperature_budget_anomaly", year), "r") as ds:
            assert np.asarray(ds.attrs["complete"]).item() == 1
            np.testing.assert_array_equal(ds["lat"][:], lat)
            np.testing.assert_array_equal(ds["lon"][:], lon)
            valid_grid = ds["valid_intervals"][indices, y0:y1, :] == 4
            masks = []
            for (day, ev, lag), ij in zip(selections, cuts):
                valid = valid_grid[day][ij]
                masks.append(valid)
                data["valid_grid_cells"][ev, lag] = valid.sum()
                data["valid_area_fraction"][ev, lag] = weights[ev][valid].sum()/weights[ev].sum()
            for key in TERMS:
                var = ds[key]
                assert "scale_factor" not in var.attrs and "add_offset" not in var.attrs
                grids = var[indices, y0:y1, :]
                for (day, ev, lag), ij, valid in zip(selections, cuts, masks):
                    field = grids[day][ij]
                    np.testing.assert_array_equal(np.isfinite(field), valid)
                    if valid.any():
                        data[key][ev, lag] = np.average(field[valid], weights=weights[ev][valid])
        print("Onset budget", year, flush=True)
    for key, values in data.items():
        out[key] = (("event", "lag"), values,
                    field_attrs(key, anomaly=True) if key in TERMS else end[key].attrs)
    return out


def combine(events, anchor):
    comp = events[[*TERMS, FRACTION, "valid_area_fraction"]].groupby("group").mean("event", skipna=True, keep_attrs=True)
    for key in ("T", FRACTION):
        comp[f"{key}_event_count"] = events[key].notnull().groupby("group").sum("event")
    np.testing.assert_array_equal(comp[f"{FRACTION}_event_count"], np.full((2, events.sizes["lag"]), 100))
    assert float(abs(budget_error(comp)).max()) < 5e-5
    events.attrs["alignment"] = comp.attrs["alignment"] = f"Day 0 is the tracked ridge {anchor}"
    comp[FRACTION].attrs["composite_weighting"] = "Equal weight per event for each lag"
    print(anchor, "budget counts", comp.T_event_count.values.tolist(),
          "Day 0 fraction (%)", (100*comp[FRACTION].sel(lag=0)).values.tolist(), flush=True)
    tag = f"{anchor}_heatwave_fraction"
    save(events, path_for(f"{BASE}_event_series_{tag}"))
    save(comp, path_for(f"{BASE}_composite_{tag}"))
    return comp


def draw(composite, anchor, tendency_limits, percent_limit, dest=FIGURES, *,
         groups=(("coldest", 100), ("hottest", 100)), figure_stem=FIGURE_STEM,
         formats=("png", "pdf"), intervals=None, event_label="ridge"):
    event_plural = "ridges" if event_label == "ridge" else f"{event_label} events"
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE, sharex="col", sharey="row",
                             gridspec_kw={"height_ratios": [3.2, 1]}, layout="constrained")
    for i, (group, count) in enumerate(groups):
        sample = composite.sel(group=group)
        ax, hw = axes[:, i]
        plot_budget_lines(ax, sample, None if intervals is None else intervals.sel(group=group))
        ax.axhline(0, color=".62", lw=.7)
        ax.set_title(f"({chr(97+i)}) {group.capitalize()} {event_plural} (N = {count:,})")
        ax.set_ylim(*tendency_limits)
        percent = 100*sample[FRACTION]
        hw.bar(sample.lag, percent, color=HEATWAVE_COLOR, width=.76, zorder=2)
        day_zero = float(percent.sel(lag=0))
        hw.annotate(f"{day_zero:.1f}%", (0, day_zero), xytext=(5, 3), textcoords="offset points",
                    ha="left", va="bottom", fontsize=8, color="#65451c", zorder=4)
        hw.set(xticks=sample.lag.values, xlabel=f"Days from {event_label} {anchor}", ylim=(0, percent_limit))
        hw.yaxis.set_major_locator(MaxNLocator(3))
        for panel in (ax, hw):
            panel.axvline(0, color=".45", lw=.8, ls=":", zorder=3)
            panel.grid(axis="y", alpha=.2)
    axes[0, 0].set_ylabel("Temperature tendency anomaly (K day⁻¹)")
    axes[1, 0].set_ylabel("Heatwave\nfraction (%)", fontsize=9)
    fig.align_ylabels(axes[:, 0])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False,
               title=INTERVAL_LABEL if intervals is not None else None)
    stem = figure_stem.replace("endm5p7", f"{anchor}m5p7") + "_heatwave_fraction"
    for suffix in formats:
        temporary = dest/f".{stem}.tmp.{suffix}"
        fig.savefig(temporary, dpi=DPI)
        temporary.replace(dest/f"{stem}.{suffix}")
    plt.close(fig)


def draw_pair(panels, dest=FIGURES):
    vals = np.concatenate([ds[list(CLOSURE)].to_array().values.ravel() for ds in panels.values()])
    pad = .05*(np.nanmax(vals) - np.nanmin(vals))
    tendency_limits = np.nanmin(vals) - pad, np.nanmax(vals) + pad
    upper = max(float(ds[FRACTION].max())*100 for ds in panels.values())
    for anchor, comp in panels.items():
        draw(comp, anchor, tendency_limits, max(1., upper*1.32),dest)


def main():
    with xr.open_dataset(path_for(f"{BASE}_event_series")) as ds:
        end = ds.load()
    ridge = yaml.safe_load((CONFIG/CFG["events"]["ridge_config"]).read_text())["output"]
    scope = ridge["directory"]
    catalog = pd.read_csv(Path(ridge["root"])/scope/f"events_{scope}.csv",
                          usecols=["event_id", "start", "end"], parse_dates=["start", "end"]).set_index("event_id")
    cohort = catalog.loc[end.event.values]
    np.testing.assert_array_equal(cohort.end.values, end.date.sel(lag=0).values)
    assert len(cohort) == 200 and cohort.index.is_unique
    with xr.open_dataset(path_for(f"{BASE}_composite")) as ds:
        old_end = ds.load()
    onset = onset_budget(end, cohort.start)
    np.testing.assert_array_equal(onset.date.sel(lag=0), cohort.start.values)
    end["start"] = ("event", cohort.start.values)
    mask, ids = heatwave_masks()
    panels = {}
    for anchor, events in (("end", end), ("onset", onset)):
        add_heatwave_fraction(events, mask, ids)
        panels[anchor] = combine(events, anchor)
    for key in TERMS:
        np.testing.assert_allclose(old_end[key], panels["end"][key], rtol=0, atol=0)
    draw_pair(panels)


if __name__ == "__main__":
    main()
