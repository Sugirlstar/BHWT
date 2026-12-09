"""Bidirectional Granger tests around onset or end for NH ridges with matched heatwaves."""
import argparse
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import matplotlib.pyplot as plt
from netCDF4 import Dataset
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import xarray as xr
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/variations"
TEST_CONFIG = ROOT / "test/config/variations"
FIGURES_ROOT = ROOT / "test/figs/AGUA_analysis"
SCRATCH_SUBDIRECTORY = "test/AGUA_analysis"
sys.path.insert(0, str(ROOT))
from Heatwave.common import calendar_days, cell_areas

FIGSIZE = (9, 4)
DPI = 200
DOMAINS = {"footprint": "Ridge and heatwave footprints", "fixed_box": "Fixed peak-center box (±10°)"}
DIRECTIONS = {"lwa_to_t2m": "LWA$_A$ → T2m exceedance", "t2m_to_lwa": "T2m exceedance → LWA$_A$"}


def config(name):
    directory = TEST_CONFIG if "granger" in name.lower() else CONFIG
    return yaml.safe_load((directory / name).read_text())


def read_ridges(directory, scope, region):
    events = pd.read_csv(directory / f"events_{scope}.csv", parse_dates=["start", "end", "peak_date"])
    events = events.loc[events.hemisphere.eq(region)].set_index("event_id", verify_integrity=True)
    daily = pd.read_csv(directory / f"event_days_{scope}.csv", parse_dates=["date"],
                        usecols=["event_id", "date", "mask_observation"])
    daily = daily.loc[daily.event_id.isin(events.index)]
    with xr.open_dataset(directory / f"event_masks_{scope}.nc") as masks:
        lat, lon = masks.lat.values, masks.lon.values
        obs = daily.mask_observation.to_numpy()
        np.testing.assert_array_equal(masks.event_id.values[obs], daily.event_id)
        np.testing.assert_array_equal(masks.time.values[obs], daily.date)
        starts = masks.area_start.values[obs]
        counts = masks.area_count.values[obs]
        pixels = masks.area_grid_index.values
    assert pixels.min() >= 0 and pixels.max() < len(lat) * len(lon)
    assert (counts > 0).all()
    footprints = {(rid, date): np.unique(pixels[start:start + count])
                  for (rid, date), start, count in zip(daily[["event_id", "date"]].itertuples(index=False, name=None),
                                                       starts, counts)}
    assert len(footprints) == len(daily)
    tracked = daily.groupby("event_id").date.agg(["min", "max", "count"]).reindex(events.index)
    np.testing.assert_array_equal(tracked["min"], events.start)
    np.testing.assert_array_equal(tracked["max"], events.end)
    np.testing.assert_array_equal(tracked["count"], (events.end - events.start).dt.days + 1)
    return events, footprints, lat, lon


def match_heatwaves(hw, catalogue, footprints, calendar, area, fraction):
    daily = defaultdict(list)
    for (rid, date), cells in footprints.items():
        daily[date].append((rid, cells))
    assert pd.DatetimeIndex(daily.keys()).isin(calendar).all()
    eligible = np.zeros(int(catalogue.track_id.max()) + 1, dtype=bool)
    eligible[catalogue.track_id] = catalogue.physical_retained
    matched = defaultdict(set)
    for i, date in enumerate(calendar):
        if date not in daily:
            continue
        labels = hw["track_id"][i].ravel()
        if np.ma.getmaskarray(labels).any():
            raise ValueError(f"Missing heatwave labels on {date.date()}: {np.ma.count_masked(labels)} cells")
        labels = np.asarray(labels)
        assert labels.min() >= 0 and labels.max() < len(eligible)
        full_area = np.bincount(labels, weights=area)
        for rid, cells in daily[date]:
            hits = labels[cells]
            positive = eligible[hits]
            if positive.any():
                ids, inverse = np.unique(hits[positive], return_inverse=True)
                overlap = np.bincount(inverse, weights=area[cells][positive])
                matched[rid].update(ids[overlap > fraction * full_area[ids]])
    return {rid: np.array(sorted(ids)) for rid, ids in matched.items() if ids}


def sample_windows(hw, events, matched, footprints, calendar, lat, lon, area, cfg, hc, lwa_cfg, anchor_column):
    box_width = cfg["fixed_box"]["half_width_degrees"]
    columns = ["lwa_footprint", "t2m_footprint", "lwa_fixed_box", "t2m_fixed_box"]
    lags = np.arange(cfg["window_days"][0], cfg["window_days"][1] + 1)
    panel = events.loc[sorted(matched), ["start", "end", "peak_date", "peak_core_centroid_lat",
                                         "peak_core_centroid_lon"]].loc[lambda rows: rows.index.repeat(len(lags))]
    panel = panel.reset_index()
    panel["relative_day"] = np.tile(lags, len(matched))
    panel["date"] = panel[anchor_column] + pd.to_timedelta(panel.relative_day, unit="D")
    indices = calendar.get_indexer(panel.date)
    panel["in_archive"] = indices >= 0
    panel["ridge_cells"] = 0
    panel["heatwave_overlap_cells"] = 0
    values = np.full((len(panel), len(columns)), np.nan)
    boxes = {}
    centers = panel.drop_duplicates("event_id").set_index("event_id")
    for rid, row in centers.iterrows():
        dy = lat - row.peak_core_centroid_lat
        dx = (lon - row.peak_core_centroid_lon + 180) % 360 - 180
        y, x = np.flatnonzero(abs(dy) <= box_width), np.flatnonzero(abs(dx) <= box_width)
        boxes[rid] = (y[:, None] * len(lon) + x).ravel()
        assert len(boxes[rid])
    threshold = np.ma.filled(hw["threshold"][:], np.nan)
    np.testing.assert_array_equal(hw["dayofyear"][:], np.arange(1, 366))
    doys = calendar_days(calendar) - 1
    ref = lwa_cfg["input"]["scope"]
    by_date = panel.loc[panel.in_archive].groupby("date", sort=True).indices
    # Groupby indices are offsets into the filtered frame.
    inside = np.flatnonzero(panel.in_archive)
    bad = defaultdict(lambda: [0, 0, None, None])
    counts = np.zeros((len(panel), 2), dtype=int)

    def average(field, cells, name, date):
        data = field[cells]
        invalid = int(np.count_nonzero(~np.isfinite(data)))
        if invalid:
            info = bad[name]
            info[0] += 1
            info[1] += invalid
            info[2] = date if info[2] is None else min(info[2], date)
            info[3] = date if info[3] is None else max(info[3], date)
            return np.nan
        return np.average(data, weights=area[cells])

    with ExitStack() as stack:
        tds = stack.enter_context(xr.open_dataset(hc["input"]["file"]))
        t2m = tds[hc["input"]["variable"]].transpose("time", "lat", "lon").sortby("lat")
        np.testing.assert_array_equal(t2m.time, calendar)
        np.testing.assert_array_equal(t2m.lat, lat)
        np.testing.assert_array_equal(t2m.lon, lon)
        assert t2m.units == hw["threshold"].units == "K"
        fields = []
        for hemisphere in ("SH", "NH"):
            scope = ref.replace("JRA3Q_", f"JRA3Q_{hemisphere}_", 1)
            source = Path(lwa_cfg["peak_evolution"]["z500_lwa_root"]) / scope / f"LWA_{scope}.nc"
            ds = stack.enter_context(xr.open_dataset(source))
            field = ds[cfg["variables"]["lwa"]].transpose("time", "lat", "lon").sortby("lat")
            np.testing.assert_array_equal(field.time, calendar)
            np.testing.assert_array_equal(field.lon, lon)
            assert field.units == "m2"
            fields.append(field)
        fields[0] = fields[0].isel(lat=slice(None, -1))
        np.testing.assert_array_equal(np.r_[fields[0].lat, fields[1].lat], lat)
        for month, dates in pd.Series(calendar, index=calendar).groupby(calendar.to_period("M")):
            wanted = [date for date in dates if date in by_date]
            if not wanted:
                continue
            first, last = calendar.get_loc(wanted[0]), calendar.get_loc(wanted[-1]) + 1
            time = slice(first, last)
            temperature = t2m.isel(time=time).values
            lwa = np.concatenate([field.isel(time=time).values for field in fields], axis=1)
            for date in wanted:
                i = calendar.get_loc(date)
                difference = temperature[i - first] - threshold[doys[i]]
                heat = np.where(np.isfinite(difference), np.maximum(difference, 0), np.nan).ravel()
                wave = lwa[i - first].ravel()
                labels = np.asarray(hw["track_id"][i]).ravel()
                for row in panel.iloc[inside[by_date[date]]].itertuples():
                    rid, j = row.event_id, row.Index
                    box = boxes[rid]
                    # Use the nearest tracked footprint outside the event lifetime.
                    cells = footprints[rid, min(max(date, row.start), row.end)]
                    overlap = cells[np.isin(labels[cells], matched[rid])]
                    assert not (heat[overlap] <= 0).any(), (rid, date, "nonpositive heatwave exceedance")
                    counts[j] = len(cells), len(overlap)
                    values[j, 0] = average(wave, cells, columns[0], date)
                    if len(overlap):
                        values[j, 1] = average(heat, overlap, columns[1], date)
                    values[j, 2] = average(wave, box, columns[2], date)
                    values[j, 3] = average(heat, box, columns[3], date)
            if month.month == 12:
                print(f"Sampled through {month.year}", flush=True)
    if bad:
        raise ValueError(f"Nonfinite source values (event-days, cells, first date, last date): {dict(bad)}")
    panel[["ridge_cells", "heatwave_overlap_cells"]] = counts
    panel[columns] = values
    return panel


def granger_design(panel, names, order, anchor_column):
    grouped = panel.groupby("event_id", sort=False)
    lagged = pd.concat([grouped[names].shift(k).add_suffix(f"_lag{k}")
                        for k in range(1, order + 1)], axis=1)
    sample = panel.join(lagged).dropna(subset=names + list(lagged))
    controls = pd.get_dummies(pd.DataFrame({"day": sample.relative_day, "month": sample[anchor_column].dt.month},
                                          index=sample.index).astype("category"),
                              drop_first=True, dtype=float)
    design = sm.add_constant(pd.concat([lagged.loc[sample.index], controls], axis=1), has_constant="add")
    return sample, design


def granger(panel, orders, alignment="onset", anchor_column="start"):
    results = []
    for domain in DOMAINS:
        names = [f"lwa_{domain}", f"t2m_{domain}"]
        for order in orders:
            sample, design = granger_design(panel, names, order, anchor_column)
            year = sample[anchor_column].dt.year
            assert year.nunique() >= 10 and np.linalg.matrix_rank(design) == design.shape[1]
            for target, source, direction in [(names[1], names[0], "lwa_to_t2m"),
                                               (names[0], names[1], "t2m_to_lwa")]:
                tested = [f"{source}_lag{k}" for k in range(1, order + 1)]
                model = sm.OLS(sample[target], design).fit(cov_type="cluster",
                                                          cov_kwds={"groups": year}, use_t=True)
                restricted = sm.OLS(sample[target], design.drop(columns=tested)).fit()
                joint = model.f_test(np.eye(design.shape[1])[[design.columns.get_loc(v) for v in tested]])
                ci = model.conf_int().loc[tested]
                results.append(dict(domain=domain, lag_order_days=order, direction=direction,
                                    ridge_events=sample.event_id.nunique(), regression_rows=len(sample),
                                    **{f"{alignment}_year_clusters": year.nunique()},
                                    target_day_min=sample.relative_day.min(),
                                    target_day_max=sample.relative_day.max(), f=float(joint.fvalue),
                                    df_num=joint.df_num, df_denom=joint.df_denom, p=float(joint.pvalue),
                                    partial_r2=1 - model.ssr / restricted.ssr,
                                    **{f"{key}_lag{k}": value for k, name in enumerate(tested, 1)
                                       for key, value in zip(("beta", "ci_low", "ci_high"),
                                                             (model.params[name], *ci.loc[name]))}))
    result = pd.DataFrame(results)
    result["p_holm"] = result.groupby("lag_order_days").p.transform(
        lambda p: multipletests(p, method="holm")[1])
    return result


def plot_tests(result, path, alignment="onset"):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=FIGSIZE, layout="constrained")
    offsets = [-0.09, 0.09]
    colors = ["#126782", "#ba4a36"]
    for ax, (domain, title) in zip(axes, DOMAINS.items()):
        subset = result.loc[result.domain.eq(domain)]
        for (direction, label), offset, color in zip(DIRECTIONS.items(), offsets, colors):
            points = subset.loc[subset.direction.eq(direction)]
            ax.scatter(points.lag_order_days + offset, -np.log10(points.p_holm),
                       color=color, s=55, label=label, zorder=3)
        ax.axhline(-np.log10(.05), color=".45", linestyle="--", linewidth=.9, label="Adjusted p = 0.05")
        ax.set(title=title, xlabel="Granger lag order (days)", xticks=sorted(subset.lag_order_days))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("−log₁₀(Holm-adjusted p)")
    day_label = {"onset": "onset", "end": "end day"}[alignment]
    fig.suptitle(f"NH ridges with matched heatwaves · days −3 to +3 from {day_label}")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main():
    cfg = config("AGUA_analysis_ridge_onset_granger.yaml")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", choices=cfg["alignments"], default="onset")
    args = parser.parse_args()
    alignment = args.alignment
    specification = cfg["alignments"][alignment]
    anchor_column = specification["anchor_column"]
    match = config(cfg["matching_config"])
    rc, hc = config(cfg["ridge_config"]), config(match["heatwave_config"])
    lwa_cfg = config(cfg["lwa_source_config"])
    scope = rc["output"]["directory"]
    nh = scope.replace("JRA3Q_", "JRA3Q_NH_", 1)
    dest = FIGURES_ROOT / nh / specification["output_directory"]
    scratch = Path(lwa_cfg["input"]["scratch_root"]) / SCRATCH_SUBDIRECTORY / nh / specification["output_directory"]
    calendar = pd.date_range(rc["time"]["start"], rc["time"]["end"])
    ridge = Path(rc["output"]["root"]) / scope
    events, footprints, lat, lon = read_ridges(ridge, scope, cfg["region"])
    area = cell_areas(lat, lon, hc["identification"]["earth_radius_km"]).ravel()
    hw_dir = Path(hc["output"]["data_root"]) / hc["output"]["directory"]
    stem = f"heatwave_{hc['output']['directory']}_{hc['output']['suffix']}"
    catalogue = pd.read_csv(hw_dir / f"tracks_{hc['output']['directory']}.csv",
                            usecols=["track_id", "physical_retained"])
    assert catalogue.track_id.is_unique and catalogue.track_id.gt(0).all()
    assert catalogue.physical_retained.dtype == bool
    with Dataset(hw_dir / f"{stem}.nc") as hw:
        with xr.open_dataset(hw_dir / f"{stem}.nc") as grid:
            np.testing.assert_array_equal(grid.time, calendar)
            np.testing.assert_array_equal(grid.lat, lat)
            np.testing.assert_array_equal(grid.lon, lon)
            assert grid.track_id.dims == ("time", "lat", "lon")
        matched = match_heatwaves(hw, catalogue, footprints, calendar, area, match["minimum_daily_overlap_fraction"])
        print(f"Matched {len(matched):,} of {len(events):,} NH ridge events", flush=True)
        boundary = events.loc[sorted(matched), ["start", "end"]]
        first_lag = pd.Timedelta(days=cfg["window_days"][0])
        last_lag = pd.Timedelta(days=cfg["window_days"][1])
        anchor_dates = boundary[anchor_column]
        affected = boundary[(anchor_dates + first_lag < calendar[0]) |
                            (anchor_dates + last_lag > calendar[-1])]
        if len(affected):
            print(f"{len(affected)} matched ridges with windows outside archive dates:\n{affected}", flush=True)
        panel = sample_windows(hw, events, matched, footprints, calendar, lat, lon, area, cfg, hc, lwa_cfg,
                               anchor_column)
    coverage = panel.groupby("relative_day").agg(
        matched_ridges=("event_id", "size"), within_archive=("in_archive", "sum"),
        footprint_lwa=("lwa_footprint", "count"), footprint_t2m=("t2m_footprint", "count"),
        fixed_box_lwa=("lwa_fixed_box", "count"), fixed_box_t2m=("t2m_fixed_box", "count"))
    coverage["no_archived_date"] = coverage.matched_ridges - coverage.within_archive
    coverage["empty_heatwave_intersection"] = coverage.within_archive - coverage.footprint_t2m
    print(coverage.to_string(), flush=True)
    if coverage.no_archived_date.any():
        print("Dates outside the archive:", panel.loc[~panel.in_archive, ["event_id", "date"]].to_string(index=False))
    scratch.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    panel.to_csv(scratch / "ridge_event_days.csv.gz", index=False, na_rep="NA")
    pd.DataFrame([(rid, hid) for rid, ids in sorted(matched.items()) for hid in ids],
                 columns=["ridge_id", "heatwave_track_id"]).to_csv(scratch / "ridge_heatwave_pairs.csv", index=False)
    coverage.to_csv(dest / "event_day_coverage.csv")
    result = granger(panel, cfg["statistics"]["lag_orders_days"], alignment, anchor_column)
    result.to_csv(dest / "granger_results.csv", index=False, na_rep="NA")
    plot_tests(result, dest / "granger_tests.png", alignment)
    print(result.to_string(index=False), flush=True)
    print(dest, flush=True)


if __name__ == "__main__":
    main()
