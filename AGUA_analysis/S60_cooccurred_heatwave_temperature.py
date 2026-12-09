"""Eulerian temperature budget around the lifecycle of co-occurring NH heatwaves."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S57_eulerian_temperature import (CFG, CLOSURE, CONFIG, FIGURES, TERMS, budget_error,
                                      dates_for_year, field_attrs, path_for)
from S58_eulerian_temperature_products import DPI, INTERVAL_LABEL, YEARS, plot_budget_lines, save
from S59_eulerian_temperature_heatwave_fraction import box_indices

FIGSIZE = (7.3, 4.6)
PREFIX = "cooccurred_heatwave_temperature_budget_NH_MJJAS"
MONTHS = [5, 6, 7, 8, 9]
ANCHORS = ("onset", "end")


def read_cohort(pairs_path, partner="ridge"):
    pairs = pd.read_csv(pairs_path)
    assert len(pairs) and not pairs.duplicated().any()
    cfg = yaml.safe_load((CONFIG/"AGUA_analysis_ridge_heatwave_frequency.yaml").read_text())
    hw = yaml.safe_load((CONFIG/cfg["heatwave_config"]).read_text())["output"]
    scope = hw["directory"]
    catalog = Path(hw["data_root"])/scope/f"heatwave_{scope}_{hw['suffix']}.csv"
    events = pd.read_csv(catalog, parse_dates=["start", "end", "peak_date"]).set_index("event_id", verify_integrity=True)
    partner_counts = pairs.groupby("heatwave_id")[f"{partner}_id"].nunique()
    events = events.loc[partner_counts.index, ["start", "end", "peak_date", "peak_centroid_lat", "peak_centroid_lon",
                                               "hemisphere"]].assign(**{f"matched_{partner}_count": partner_counts})
    assert events.hemisphere.eq("NH").all() and events.peak_date.dt.month.isin(MONTHS).all()
    assert ((events.start <= events.peak_date) & (events.peak_date <= events.end)).all()
    assert np.isfinite(events[["peak_centroid_lat", "peak_centroid_lon"]]).all().all()
    print(f"Matched {partner}–heatwave pairs:", len(pairs), "unique heatwaves:", len(events), flush=True)
    return events


def read_year(year, dates, event_indices, cells, lat, lon, product="temperature_budget_anomaly",
              names=tuple(TERMS), *, padding=0):
    wanted = pd.DatetimeIndex(dates).unique().sort_values()
    calendar = dates_for_year(year, padding)
    indices = calendar.get_indexer(wanted)
    date_indices = wanted.get_indexer(dates)
    assert (indices >= 0).all() and (date_indices >= 0).all()
    y0 = min(cells[i][0][0, 0] for i in np.unique(event_indices))
    y1 = max(cells[i][0][-1, 0] for i in np.unique(event_indices))+1
    offsets = np.zeros(len(event_indices)+1, dtype="int64")
    boxes, weights = [], []
    for j, (i, t) in enumerate(zip(event_indices, date_indices)):
        iy, ix = cells[i]
        boxes.append((((t*(y1-y0)+iy-y0)*len(lon))+ix).ravel())
        w = np.broadcast_to(np.cos(np.deg2rad(lat[iy])), (iy.size, ix.size)).ravel()
        weights.append(w)
        offsets[j+1] = offsets[j]+len(w)
    select = np.concatenate(boxes)
    weight = np.concatenate(weights)
    offsets = offsets[:-1]
    out = np.full((len(event_indices), len(names)+2), np.nan)
    with h5py.File(path_for(product, year), "r") as source:
        assert np.asarray(source.attrs["complete"]).item() == 1
        assert len(source["time"]) == len(calendar)
        np.testing.assert_array_equal(source["lat"][:], lat)
        np.testing.assert_array_equal(source["lon"][:], lon)
        # Dates are deduplicated for both alignments. Use one selection per
        # variable and a latitude slab that contains this year's sampled boxes.
        read = slice(indices[0], indices[-1]+1) if len(indices) >= .55*(indices[-1]-indices[0]+1) else indices
        take = indices-indices[0] if isinstance(read, slice) else slice(None)
        valid = (source["valid_intervals"][read, y0:y1, :][take].ravel()[select] == 4)
        denominator = np.add.reduceat(weight*valid, offsets)
        out[:, -2] = denominator/np.add.reduceat(weight, offsets)
        out[:, -1] = np.add.reduceat(valid.astype("int32"), offsets)
        for k, field in enumerate(names):
            var = source[field]
            assert "scale_factor" not in var.attrs and "add_offset" not in var.attrs
            values = var[read, y0:y1, :][take].ravel()[select]
            np.testing.assert_array_equal(np.isfinite(values), valid)
            num = np.add.reduceat(np.where(valid, values, 0)*weight, offsets)
            np.divide(num, denominator, out=out[:, k], where=denominator>0)
    print(year, f"{len(indices)} days, {len(event_indices)} unique heatwave-days", flush=True)
    return out


def compute(events, workers, partner="ridge"):
    lags = np.arange(CFG["events"]["lags"][0], CFG["events"]["lags"][1]+1)
    anchors = events[["start", "end"]].to_numpy().T
    dates = anchors[:, :, None]+pd.to_timedelta(lags, unit="D").to_numpy()[None, None, :]
    frame = pd.DataFrame({"date": dates.ravel(),
                          "sample_event": np.broadcast_to(np.arange(len(events))[None, :, None], dates.shape).ravel()})
    unique = frame.drop_duplicates().reset_index(drop=True)
    indices = pd.MultiIndex.from_frame(unique).get_indexer(pd.MultiIndex.from_frame(frame))
    assert (indices >= 0).all()
    calendar = pd.DatetimeIndex(np.concatenate([dates_for_year(year).values for year in YEARS]))
    available = unique.date.isin(calendar)
    for j, name in enumerate(ANCHORS):
        absent = ~available.to_numpy()[indices].reshape(dates.shape)[j]
        print(name, "event-days outside the anomaly period:", int(absent.sum()),
              sorted(set(pd.DatetimeIndex(dates[j][absent]).strftime("%m-%d"))), flush=True)
    with xr.open_dataset(path_for("temperature_budget_anomaly", YEARS[0])) as source:
        lat, lon = source.lat.values, source.lon.values
    boxes = [box_indices(lat, lon, row.peak_centroid_lat, row.peak_centroid_lon)
             for row in events.itertuples()]
    assert all(iy.size and ix.size for iy, ix in boxes)
    values = np.full((len(unique), len(TERMS)+2), np.nan)
    work = unique.loc[available].groupby(unique.date.dt.year)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [(part.index, pool.submit(read_year, int(year), part.date.to_numpy(),
                                         part.sample_event.to_numpy(), boxes, lat, lon))
                 for year, part in work]
        for slots, job in tasks:
            values[slots] = job.result()
    dims = ("alignment", "event", "lag")
    out = xr.Dataset(coords={"alignment": list(ANCHORS), "event": events.index.values, "lag": lags})
    out["date"] = (dims, dates)
    out["within_anomaly_calendar"] = (dims, available.to_numpy()[indices].reshape(dates.shape).astype("uint8"))
    for k, name in enumerate((*TERMS, "valid_area_fraction", "valid_grid_cells")):
        out[name] = (dims, values[indices, k].reshape(dates.shape))
        if name in TERMS:
            out[name].attrs.update(field_attrs(name, anomaly=True))
    for name in ("start", "end", "peak_date", "peak_centroid_lat", "peak_centroid_lon", f"matched_{partner}_count"):
        out[name] = ("event", events[name].values)
    partner_label = "Type 1 blocking" if partner == "blocking" else "ridge"
    out.attrs.update(spatial_weighting="Cosine latitude in a fixed ±15° box centered on the heatwave peak-day centroid",
                     event_selection=f"Unique heatwaves from NH MJJAS {partner_label}–heatwave pairs with daily overlap >10%")
    comp = out[[*TERMS, "valid_area_fraction"]].mean("event", skipna=True, keep_attrs=True)
    comp["event_count"] = out.T.notnull().sum("event")
    assert (comp.event_count > 0).all() and float(abs(budget_error(comp)).max()) < 5e-5
    for j, name in enumerate(ANCHORS):
        np.testing.assert_array_equal(out.date.sel(alignment=name, lag=0), anchors[j])
        sub = out.sel(alignment=name)
        accepted = sub.within_anomaly_calendar.values == 1
        print(name, "available events by lag", comp.event_count.sel(alignment=name).values.tolist(),
              "in-season event-days without valid box", int((accepted & sub.T.isnull().values).sum()), flush=True)
    return out, comp


def draw(comp, count, partner="ridge", dest=FIGURES, *, intervals=None):
    values = comp[list(CLOSURE)].to_array().values
    lo, hi = min(0., float(values.min())), max(0., float(values.max()))
    if intervals is not None:
        lo = min(lo, float(intervals.to_array().min()))
        hi = max(hi, float(intervals.to_array().max()))
    padding = .06*(hi-lo)
    qualifier = " with Type 1 blocking" if partner == "blocking" else ""
    suffix = "_blocking_type1" if partner == "blocking" else ""
    for anchor in ANCHORS:
        series = comp.sel(alignment=anchor)
        fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
        plot_budget_lines(ax, series, None if intervals is None else intervals.sel(alignment=anchor))
        ax.axhline(0, color=".62", lw=.7)
        ax.axvline(0, color=".45", ls=":", lw=.8)
        ax.grid(axis="y", alpha=.2)
        ax.set(xticks=series.lag.values, ylim=(lo-padding, hi+padding),
               xlabel=f"Days from heatwave {anchor}", ylabel="Temperature tendency anomaly (K day⁻¹)",
               title=f"NH MJJAS heatwaves{qualifier}\nN = {count:,}" if qualifier
               else f"NH MJJAS co-occurring heatwaves (N = {count:,})")
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False,
                   fontsize=9, title=INTERVAL_LABEL if intervals is not None else None)
        target = dest/f"NH_MJJAS_cooccurred_heatwave_{anchor}m5p7_temperature_budget_lonpm15_latpm15{suffix}.png"
        tmp = target.with_suffix(".tmp.png")
        fig.savefig(tmp, dpi=DPI)
        plt.close(fig)
        tmp.replace(target)
        print(target, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--blocking-type1", action="store_true")
    args = parser.parse_args()
    partner = "blocking" if args.blocking_type1 else "ridge"
    suffix = "_blocking_type1" if args.blocking_type1 else ""
    events = read_cohort(args.pairs, partner)
    out, comp = compute(events, args.workers, partner)
    save(out, path_for(f"{PREFIX}_event_series{suffix}"))
    save(comp, path_for(f"{PREFIX}_composite{suffix}"))
    draw(comp, len(events), partner)


if __name__ == "__main__":
    main()
