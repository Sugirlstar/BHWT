"""Plot and validate the five-term HADV decomposition from yearly event products."""

import argparse

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import xarray as xr

from S57_eulerian_temperature import CFG, FIGURES, path_for
from S58_eulerian_temperature_products import DPI, INTERVAL_LABEL, save
from S59_eulerian_temperature_heatwave_fraction import BASE, FIGSIZE, FRACTION, HEATWAVE_COLOR
from S71_surface_end_temperature_budget import GROUPS, STEM
from S75_temperature_budget_uncertainty import intervals
from S77_hadv_decomposition import COMPONENTS, METHOD, REF, ROOT, TOLERANCE, samples
from S88_plot_ridge_onset_end_composites import T2M, box_temperature, draw_temperature, load, temperature_limits

PRODUCT = "ridge_end_ocean_land_HADV_decomposition"
FIGURE = FIGURES/"HADV_decomposition"/(STEM.replace("temperature_budget", "HADV_decomposition")+"_heatwave_fraction.png")
EXTREME_PRODUCT = "ridge_end_coldest100_hottest100_HADV_decomposition"
EXTREME_FIGURE = FIGURE.with_name(FIGURE.name.replace("ocean_land", "coldest100_hottest100"))
ALL_PRODUCT = "ridge_end_all_MJJAS_HADV_decomposition"
DISPLACEMENT = FIGURES.parent/"displacement"
DISPLACEMENT_FIGURE = DISPLACEMENT/FIGURE.name.removeprefix("Fig4_")
ALL_FIGURE = DISPLACEMENT_FIGURE.with_name(DISPLACEMENT_FIGURE.name.replace("ocean_land", "all_ridges"))
CURVES = {
    "HADV": ("Total HADV anomaly", "#242424", "--"),
    "ubar_dTx": (r"$-\bar u\,\partial_x T'$", "#2377a8", "-"),
    "vbar_dTy": (r"$-\bar v\,\partial_y T'$", "#16917a", "-"),
    "up_dTbarx": (r"$-u'\,\partial_x\bar T$", "#7946a0", "-"),
    "vp_dTbary": (r"$-v'\,\partial_y\bar T$", "#bc462f", "-"),
    "nonlinear": (r"$-(\mathbf{v}'\!\cdot\!\nabla T')'$", "#956215", "-"),
}
LABELS = (
    "Background zonal wind advecting the anomalous temperature gradient",
    "Background meridional wind advecting the anomalous temperature gradient",
    "Anomalous zonal wind advecting the background temperature gradient",
    "Anomalous meridional wind advecting the background temperature gradient",
    "Nonlinear eddy advection with its calendar-day climatology removed",
)


def draw(mean, ci, events, groups=GROUPS, figure=FIGURE, t2m_limits=None, *,
         styles=CURVES, raw_tendency=False):
    ncols = len(groups)
    figsize = FIGSIZE if ncols == 2 else (8, FIGSIZE[1])
    fig, axes = plt.subplots(2, ncols, figsize=figsize, sharex="col", sharey="row", squeeze=False,
                             gridspec_kw={"height_ratios": [3.2, 1]}, layout="constrained")
    for i, group in enumerate(groups):
        ds = mean.sel(group=group)
        bounds = ci.sel(group=group)
        ax, hw = axes[:, i]
        n = int((events.group == group).sum())
        for key, (label, color, style) in styles.items():
            ax.fill_between(ds.lag, bounds[key].sel(bound="lower"), bounds[key].sel(bound="upper"),
                            color=color, alpha=.15, linewidth=0)
            ax.plot(ds.lag, ds[key], label=label, color=color, ls=style, lw=1.8 if key=="HADV" else 1.6)
        ax.axhline(0, color=".6", lw=.7)
        ax.set_title(f"({chr(97+i)}) {group.capitalize()} ridges (N = {n:,})")
        fraction = 100*ds[FRACTION]
        hw.bar(ds.lag, fraction, color=HEATWAVE_COLOR, width=.76)
        if t2m_limits is None:
            day_zero = fraction.sel(lag=0).item()
            hw.annotate(f"{day_zero:.1f}%", (0, day_zero), xytext=(5, 3), textcoords="offset points",
                        ha="left", va="bottom", fontsize=8, color="#65451c")
        else:
            draw_temperature(hw, ds, t2m_limits, i == ncols-1)
        hw.set(xticks=ds.lag, xlabel="Days from ridge end",
               ylim=(0, 1.32*float(mean[FRACTION].max())*100))
        hw.yaxis.set_major_locator(MaxNLocator(3))
        for panel in (ax, hw):
            panel.axvline(0, color=".45", lw=.8, ls=":")
            panel.grid(axis="y", alpha=.2)
    axes[0, 0].set_ylabel("Horizontal advection (K day⁻¹)" if raw_tendency
                          else "Horizontal advection anomaly (K day⁻¹)")
    axes[1, 0].set_ylabel("Heatwave fraction (%)")
    fig.align_ylabels(axes[:, 0])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False,
               title=INTERVAL_LABEL)
    figure.parent.mkdir(parents=True, exist_ok=True)
    tmp = figure.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=DPI)
    tmp.replace(figure)
    plt.close(fig)
    print(figure, flush=True)


def composite(events, groups, product, figure, t2m_limits=None):
    total = sum(events[key] for key in COMPONENTS)
    np.testing.assert_array_equal(np.isfinite(total), np.isfinite(events.HADV))
    err = float(abs(total-events.HADV).max())
    assert err < TOLERANCE
    labels = list(CURVES)
    events.attrs.update(method=METHOD, closure_max_abs_K_day=err)
    fields = [*labels, FRACTION, "valid_area_fraction"]
    if T2M in events:
        fields.append(T2M)
    comp = events[fields].groupby("group").mean("event", skipna=True, keep_attrs=True)
    comp["event_count"] = events.HADV.notnull().groupby("group").sum("event")
    ci = intervals(events, labels)
    for bound in ("lower", "upper"):
        for key in labels:
            comp[f"{key}_ci_{bound}"] = ci[key].sel(bound=bound, drop=True)
    comp.attrs.update(events.attrs, bootstrap="Pointwise 95% interval from 2,000 complete event trajectory draws")
    save(events, path_for(f"{product}_event_series"), method=METHOD)
    save(comp, path_for(f"{product}_composite"), method=METHOD)
    draw(comp, ci, events, groups, figure, t2m_limits)
    print("Max event-day closure error", err, flush=True)
    for group in groups:
        d = comp.sel(group=group)
        for period, row in (("Day 0", d.sel(lag=0)), ("Day -5 to -1", d.sel(lag=slice(-5,-1)).mean("lag"))):
            print(group, period, {k: round(float(row[k]), 4) for k in labels}, flush=True)


def extremes():
    with xr.open_dataset(path_for(f"{BASE}_event_series_end_heatwave_fraction")) as ref, \
         xr.open_dataset(path_for(f"{PRODUCT}_event_series")) as source:
        events = source.sel(event=ref.event.values).load()
        for key in ("event", "lag", "date"):
            np.testing.assert_array_equal(events[key], ref[key])
        for key in ("HADV", FRACTION):
            np.testing.assert_allclose(events[key], ref[key], rtol=0, atol=1e-8)
        events = events.assign_coords(surface=("event", events.group.values), group=("event", ref.group.values))
        events["score"] = ref.score.load()
    groups = ("coldest", "hottest")
    for group in groups:
        assert int((events.group == group).sum()) == 100
    events.attrs["event_selection"] = "Original fixed-layer Figure 4 coldest and hottest cohorts"
    composite(events, groups, EXTREME_PRODUCT, EXTREME_FIGURE)


def displacement(temperature_events=None, t2m_limits=None):
    with xr.open_dataset(path_for(f"{PRODUCT}_event_series")) as src, xr.open_dataset(REF) as original:
        assert src.complete == original.complete == 1
        assert original.peak_date.dt.month.isin(CFG["target_season"]).all()
        for key in ("event", "lag", "date", FRACTION, "HADV"):
            xr.testing.assert_equal(src[key], original[key])
        events = src.load()
    if temperature_events is None:
        temperature_events = load()
        temperature_events[T2M] = box_temperature(temperature_events)
        t2m_limits = temperature_limits(temperature_events[[T2M]].groupby("group").mean("event"))
    end = temperature_events.sel(alignment="end", drop=True)
    xr.testing.assert_equal(events.date, end.date)
    events[T2M] = end[T2M]
    mean = events[[*CURVES, FRACTION, T2M]].groupby("group").mean("event")
    ci = intervals(events, list(CURVES))
    draw(mean, ci, events, GROUPS, DISPLACEMENT_FIGURE, t2m_limits)
    pooled = events.assign_coords(surface=("event", events.group.values),
                                  group=("event", np.full(events.sizes["event"], "all")))
    pooled.attrs["event_selection"] = "All NH ridges peaking in MJJAS"
    composite(pooled, ("all",), ALL_PRODUCT, ALL_FIGURE, t2m_limits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--coldest-hottest", action="store_true")
    mode.add_argument("--displacement", action="store_true")
    args = parser.parse_args()
    if args.displacement:
        displacement()
        return
    if args.coldest_hottest:
        extremes()
        return
    events, frame = samples()
    values = np.full((len(frame), len(COMPONENTS)), np.nan)
    seen = np.zeros(len(frame), dtype=bool)
    for year, rows in frame.groupby(frame.date.dt.year):
        with np.load(ROOT/f"events_{year}.npz") as annual:
            index = annual["position"]
            np.testing.assert_array_equal(index, rows.position)
            assert not seen[index].any()
            seen[index] = True
            values[index] = annual["values"]
    assert seen.all()
    for j, (key, label) in enumerate(zip(COMPONENTS, LABELS)):
        events[key] = (("event", "lag"), values[:, j].reshape(events.date.shape),
                       {"units": "K day-1", "long_name": label})
    composite(events, GROUPS, PRODUCT, FIGURE)


if __name__ == "__main__":
    main()
