"""Warm-season ridge budgets on common onset/end axes."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S5_peak_ridge_evolution import grid_cell_areas
from S57_eulerian_temperature import CFG, CONFIG, FIGURES, budget_error, path_for
from S58_eulerian_temperature_products import DPI, INTERVAL_LABEL, plot_budget_lines
from S59_eulerian_temperature_heatwave_fraction import FRACTION, HEATWAVE_COLOR, box_indices
from S71_surface_end_temperature_budget import BASE, GROUPS
from S75_temperature_budget_uncertainty import TERMS, intervals

DEST = FIGURES.parent/"displacement"
STEM = "NH_ridge_onset_end_m5p7_temperature_budget_{groups}_summer_lonpm15_latpm15_heatwave_fraction"
ANCHORS = ("onset", "end")
T2M = "box_t2m_anomaly"
T2M_COLOR = "#983126"
CENTERS = ("peak_core_centroid_lat", "peak_core_centroid_lon")


def load():
    parts = []
    alignment_meta = []
    for name, field in zip(ANCHORS, ("start", "end")):
        tag = f"{name}_heatwave_fraction_ocean_land"
        with xr.open_dataset(path_for(f"{BASE}_event_series_{tag}")) as ref:
            assert ref.complete == 1
            assert ref.peak_date.dt.month.isin(CFG["target_season"]).all()
            np.testing.assert_array_equal(ref.date.sel(lag=0), ref[field])
            alignment_meta.append(ref[["event", "lag", "group", "peak_date", *CENTERS]].load())
            data = ref[[*TERMS, FRACTION, "date"]].load()
            assert all(np.isfinite(data[key]).all() for key in (*TERMS, FRACTION))
        with xr.open_dataset(path_for(f"{BASE}_composite_{tag}")) as prior:
            means = data[[*TERMS, FRACTION]].groupby("group").mean("event")
            for key in (*TERMS, FRACTION):
                xr.testing.assert_allclose(means[key], prior[key], rtol=0, atol=1e-10)
        parts.append(data)
    xr.testing.assert_equal(*alignment_meta)
    events = xr.concat(parts, dim=xr.IndexVariable("alignment", list(ANCHORS)),
                       coords="minimal", compat="equals", join="exact")
    return events.assign({name: alignment_meta[0][name] for name in CENTERS})


def box_temperature(events, width=CFG["events"]["half_width_degrees"], *, hemisphere="NH"):
    source = yaml.safe_load((CONFIG/"hotcoldRidge.yaml").read_text())["input"]["t2m_anomaly"]
    dates = events.date.transpose("alignment", "event", "lag")
    events_i = np.broadcast_to(np.arange(events.sizes["event"])[None, :, None], dates.shape)
    with xr.open_dataset(source) as ds:
        region = slice(None, 0) if hemisphere == "SH" else slice(0, None)
        field = ds.t2m_anomaly.sortby("lat").sel(lat=region)
        assert field.dims == ("time", "lat", "lon") and field.units == "K"
        lat, lon = field.lat.values, field.lon.values
        area = grid_cell_areas(lat, lon, 6371).reshape(len(lat), len(lon))
        geometry = [box_indices(lat, lon, y, x, width, hemisphere=hemisphere)
                    for y, x in zip(*(events[k].values for k in CENTERS))]
        weights = [area[ij]/area[ij].sum() for ij in geometry]
        calendar = pd.DatetimeIndex(field.time.values)
        indices = calendar.get_indexer(dates.values.ravel())
        assert (indices >= 0).all()
        requests, inverse = np.unique(np.column_stack((indices, events_i.ravel())), axis=0, return_inverse=True)
        by_day = pd.Series(requests[:, 1]).groupby(requests[:, 0]).indices
        days = np.array(sorted(by_day))
        chunk = field.encoding["chunksizes"][0]
        values = np.full(len(requests), np.nan)
        for block in np.unique(days//chunk):
            start = block*chunk
            grids = field.isel(time=slice(start, start+chunk)).values
            for day in days[days//chunk == block]:
                grid = grids[day-start]
                for row in by_day[day]:
                    event = requests[row, 1]
                    patch = grid[geometry[event]]
                    assert np.isfinite(patch).all(), (str(calendar[day]), events.event.values[event])
                    values[row] = np.sum(patch*weights[event])
    assert np.isfinite(values).all()
    print(f"T2m frame means for {len(requests):,} unique event-days across {len(days):,} dates", flush=True)
    return (dates.dims, values[inverse].reshape(dates.shape),
            {"units": "K", "source": str(source), "long_name": "Area-mean T2m anomaly in fixed peak-centred box"})


def temperature_limits(*datasets):
    low = min(0., *(float(ds[T2M].min()) for ds in datasets))
    high = max(0., *(float(ds[T2M].max()) for ds in datasets))
    pad = .08*(high-low)
    return low-pad, high+pad


def draw_temperature(fraction_axis, sample, limits, show_label):
    ax = fraction_axis.twinx()
    ax.plot(sample.lag, sample[T2M], color=T2M_COLOR, lw=1.8, marker="o", ms=2.5)
    ax.set_ylim(limits)
    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.tick_params(axis="y", colors=T2M_COLOR, labelsize=8)
    ax.spines["right"].set_color(T2M_COLOR)
    if show_label:
        ax.set_ylabel("Box T2m\nanomaly (K)", color=T2M_COLOR, fontsize=9)


def draw(mean, bands, counts, scale, target, *, raw_tendency=False):
    labels = list(counts)
    ncols = len(labels)
    fig = plt.figure(figsize=(11.8 if ncols==2 else 8.0, 9.3), layout="constrained")
    grid = fig.add_gridspec(2, ncols)
    tendency_limits, fraction_limit, t2m_limits = scale
    for i, name in enumerate(ANCHORS):
        for j, group in enumerate(labels):
            section = grid[i, j].subgridspec(2, 1, height_ratios=(3.2, 1), hspace=.025)
            budget = fig.add_subplot(section[0])
            fraction = fig.add_subplot(section[1], sharex=budget)
            selector = {"alignment": name, "group": group}
            sample = mean.sel(selector)
            plot_budget_lines(budget, sample, bands.sel(selector))
            prefix = f"({chr(97+i*ncols+j)})"
            budget.set_title(f"{prefix} {name.capitalize()} · {group.capitalize()} ridges (N = {counts[group]:,})")
            budget.set_ylim(tendency_limits)
            budget.axhline(0, color=".62", lw=.7)
            budget.tick_params(axis="x", labelbottom=False)
            heatwave = sample[FRACTION]*100
            fraction.bar(sample.lag, heatwave, color=HEATWAVE_COLOR, width=.76)
            fraction.set(xlabel=f"Days from ridge {name}", xticks=sample.lag.values, ylim=(0, fraction_limit))
            fraction.yaxis.set_major_locator(MaxNLocator(3))
            draw_temperature(fraction, sample, t2m_limits, j == ncols-1)
            for ax in (budget, fraction):
                ax.axvline(0, color=".45", lw=.8, ls=":", zorder=3)
                ax.grid(axis="y", alpha=.2)
            if j == 0:
                budget.set_ylabel("Temperature tendency (K day⁻¹)" if raw_tendency
                                  else "Temperature tendency anomaly (K day⁻¹)")
                fraction.set_ylabel("Heatwave\nfraction (%)", fontsize=9)
            if i == j == 0:
                handles, legend = budget.get_legend_handles_labels()
    fig.suptitle("Northern Hemisphere ridges · Summer (MJJAS)", fontsize=14)
    fig.legend(handles, legend, loc="outside lower center", ncols=3, frameon=False, title=INTERVAL_LABEL)
    tmp = target.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=DPI)
    tmp.replace(target)
    plt.close(fig)
    print(target, flush=True)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-hadv", action="store_true", help="Also update the two displacement HADV figures")
    args = parser.parse_args()
    events = load()
    events[T2M] = box_temperature(events)
    counts = {name: int((events.group == name).sum()) for name in GROUPS}
    assert sum(counts.values()) == events.sizes["event"] and all(n > 0 for n in counts.values())
    surface = events.groupby("group").mean("event")
    surface_bands = intervals(events)
    pooled_events = events.drop_vars("group")
    pooled = pooled_events.mean("event").expand_dims(group=["all"])
    pooled_bands = intervals(pooled_events).expand_dims(group=["all"])
    n = xr.DataArray(list(counts.values()), dims="group", coords={"group": list(counts)})
    xr.testing.assert_allclose(surface.weighted(n).mean("group"), pooled.sel(group="all", drop=True))
    for ds in (surface, pooled):
        assert float(abs(budget_error(ds)).max()) < 5e-5
        print("Day 0 heatwave fraction (%)", (100*ds[FRACTION].sel(lag=0)).values.tolist(), flush=True)
        print("Day 0 box T2m anomaly (K)", ds[T2M].sel(lag=0).values.tolist(), flush=True)
    all_values = np.concatenate([ds.to_array().values.ravel()
                                 for ds in (surface[TERMS], pooled[TERMS], surface_bands, pooled_bands)])
    low, high = all_values.min(), all_values.max()
    pad = .05*(high-low)
    maximum_fraction = max(float(surface[FRACTION].max()), float(pooled[FRACTION].max()))
    t2m_limits = temperature_limits(surface, pooled)
    scale = ((low-pad, high+pad), 132*maximum_fraction, t2m_limits)
    DEST.mkdir(parents=True, exist_ok=True)
    draw(surface, surface_bands, counts, scale, DEST/f"{STEM.format(groups='ocean_land')}.png")
    draw(pooled, pooled_bands, {"all": events.sizes["event"]}, scale, DEST/f"{STEM.format(groups='all_ridges')}.png")
    if args.include_hadv:
        from S78_plot_hadv_decomposition import displacement

        displacement(events, t2m_limits)


if __name__ == "__main__":
    main()
