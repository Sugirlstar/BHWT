"""Plot extreme summer ridge or Type 1 blocking evolution and column LWA budgets."""

import argparse
from pathlib import Path
import pickle

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from scipy.stats import linregress, pearsonr, spearmanr

from S17_peak_lwa_budget import (
    HEATING_TERMS, RIDGE_EXTREME_BOX_HALF_WIDTH, TERMS, extract_fixed_peak_box_budget, rank_peak_temperature,
)
from S54_summer_ridge_peak_box_timeseries import (
    CONFIG, ROOT, FREQUENCY_STEM, T2M_COLOR, LWA_COLOR, COVERAGE_COLOR, BOOTSTRAP_SEED, extract,
)
from S75_temperature_budget_uncertainty import intervals
from S86_end_Fh_decomposition import F0, F1, F2, sample_flux

RIDGE_CONFIG = CONFIG/"Ridgecentered_global_1980_2025_z100_area500000_watershed.yaml"
STEM = "a_NH_MJJAS_ridge_end_LWA_T2m_heatwave_coverage_QGPV_LWA_budget_combined"
BUDGET_LAGS = np.arange(-5, 8)
BUDGET_WIDTH = 15
MOMENTUM = "Fm_div_column"
COVERAGE = "heatwave_coverage"
CLIM = "lwa_climatology"
STATE = ("t2m", "lwa", COVERAGE, CLIM)
BUDGET_STYLES = {
    "F_div_column": ("Zonal flux convergence", *TERMS["F_div_column"][1:]),
    "Fm_div_column": ("Meridional momentum flux convergence", "#4c4c4c", "--"),
    **{key: (label, *TERMS[key][1:]) for key, label in HEATING_TERMS.items()},
}


def blocking_events(spec, months):
    directory = Path(spec["directory"])

    def load(name):
        with (directory/f"Blocking_{name}.pkl").open("rb") as data:
            return pickle.load(data)

    dates, types = load("Total_date"), np.asarray(load("TypeI"))
    peaks = pd.DatetimeIndex(load("peaking_date"))
    lat, lon = np.asarray(load("peaking_lat")), np.asarray(load("peaking_lon"))
    assert len(dates) == len(types) == len(peaks) == len(lat) == len(lon)
    summer = np.flatnonzero((types == spec["type"]) & peaks.month.isin(months))
    lifespan = [pd.DatetimeIndex(dates[i]) for i in summer]
    assert all(days.is_unique and peaks[i] in days for i, days in zip(summer, lifespan, strict=True))
    assert np.isfinite(lat[summer]).all() and np.isfinite(lon[summer]).all()
    return pd.DataFrame({"event_id": summer, "peak_date": peaks[summer],
                         "peak_core_centroid_lat": lat[summer], "peak_core_centroid_lon": lon[summer],
                         "end": [days.max() for days in lifespan]})


def decay_summary(rank, state):
    np.testing.assert_array_equal(rank.event_id, state.event)
    endpoint = state.lwa.sel(lag=[-2, 2]).values
    rate = (endpoint[:, 1]-endpoint[:, 0])/4
    score = rank.score.to_numpy()
    assert np.isfinite(rate).all() and np.isfinite(score).all()
    years = rank.peak_date.dt.year.to_numpy()
    years_index = pd.Index(np.unique(years))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = rng.multinomial(len(years_index), np.full(len(years_index), 1/len(years_index)), size=10000)
    annual = pd.DataFrame({"year": years, "n": 1, "x": score, "y": rate,
                           "xx": score**2, "yy": rate**2, "xy": score*rate}).groupby("year").sum()
    n, x, y, xx, yy, xy = (weights @ annual.to_numpy()).T
    r_draws = (xy-x*y/n)/np.sqrt((xx-x*x/n)*(yy-y*y/n))
    pearson, spearman, line = pearsonr(score, rate), spearmanr(score, rate), linregress(score, rate)
    print("Decay summary:", len(rate), "events;", len(years_index), "summer years;",
          int((rate<0).sum()), "declining; mean", rate.mean(), flush=True)
    print("Pearson r", pearson.statistic, "p", pearson.pvalue, "year-bootstrap CI",
          np.percentile(r_draws, [2.5, 97.5]), flush=True)
    print("Spearman rho", spearman.statistic, "p", spearman.pvalue, "slope", line.slope,
          "R²", line.rvalue**2, flush=True)
    positions = np.arange(len(rate))
    a, b = np.split(positions, [len(rate)//2])
    for groups in ((("Coldest 100", positions[:100]), ("Hottest 100", positions[-100:])),
                   (("Colder half", a), ("Hotter half", b))):
        draws = []
        for name, i in groups:
            pre, post = endpoint[i].mean(axis=0)
            totals = pd.DataFrame({"year": years[i], "n": 1, "rate": rate[i]}).groupby("year").sum()
            nn, sums = (weights @ totals.reindex(years_index, fill_value=0).to_numpy()).T
            draws.append(sums/nn)
            print(name, len(i), "pre/post", pre, post, "rate", rate[i].mean(),
                  "year-bootstrap CI", np.percentile(draws[-1], [2.5, 97.5]), flush=True)
        print("Warmer minus colder decay", rate[groups[1][1]].mean()-rate[groups[0][1]].mean(),
              "year-bootstrap CI", np.percentile(draws[1]-draws[0], [2.5, 97.5]), flush=True)


def read_inputs(blocking=False):
    cfg = yaml.safe_load((CONFIG/"AGUA_analysis_summer_ridge_peak_box_timeseries.yaml").read_text())
    match = yaml.safe_load((CONFIG/cfg["ridge_heatwave_config"]).read_text())
    ref = yaml.safe_load((CONFIG/cfg["reference_config"]).read_text())
    ridge = yaml.safe_load(RIDGE_CONFIG.read_text())["output"]
    hw = yaml.safe_load((CONFIG/match["heatwave_config"]).read_text())["output"]
    scope = ridge["directory"]
    nh_scope = scope.replace("JRA3Q_", "JRA3Q_NH_", 1)
    out = Path(ref["input"]["scratch_root"])/"AGUA_analysis"/nh_scope
    months = cfg["peak_months"]
    if blocking:
        events = blocking_events(match["blocking"], months)
    else:
        events = pd.read_csv(out/f"{FREQUENCY_STEM}_events.csv", parse_dates=["peak_date"])
        events = events.loc[events.hemisphere.eq(cfg["region"]) & events.peak_date.dt.month.isin(months)]
        ends = Path(ridge["root"])/scope/f"events_{scope}.csv"
        events = events.merge(pd.read_csv(ends, usecols=["event_id", "end"], parse_dates=["end"]),
                              on="event_id", validate="one_to_one", how="left")
    assert events.end.ge(events.peak_date).all() and events.event_id.is_unique
    lags = np.arange(cfg["lag_days"][0], cfg["lag_days"][1]+1)
    hw_path = Path(hw["data_root"])/hw["directory"]/f"heatwave_{hw['directory']}_{hw['suffix']}.nc"
    heatwaves = pd.read_csv(hw_path.with_suffix(".csv"), usecols=["event_id", "hemisphere", "peak_date"],
                            parse_dates=["peak_date"])
    ids = heatwaves.loc[heatwaves.hemisphere.eq(cfg["region"]) & heatwaves.peak_date.dt.month.isin(months), "event_id"]
    source = yaml.safe_load((CONFIG/ref["input"]["t2m_source_config"]).read_text())["input"]
    state_width = (cfg["box_half_width_degrees"] if blocking else
                   {"lon": RIDGE_EXTREME_BOX_HALF_WIDTH, "lat": RIDGE_EXTREME_BOX_HALF_WIDTH})
    print("Peak-day T2m ranking and evolution half-widths (degrees):", state_width, flush=True)
    rank = rank_peak_temperature(events, source["t2m_anomaly"], state_width)
    assert len(rank) >= 200
    chosen = pd.concat([rank.head(100), rank.tail(100)], ignore_index=True)
    groups = {"Coldest 100": chosen.event_id.iloc[:100].to_numpy(),
              "Hottest 100": chosen.event_id.iloc[100:].to_numpy()}
    evolution_events = rank if blocking else chosen
    dates = evolution_events.end.to_numpy()[:, None]+lags*np.timedelta64(1, "D")
    lwa_paths = []
    for hemisphere in ("NH", "SH"):
        name = ref["input"]["scope"].replace("JRA3Q_", f"JRA3Q_{hemisphere}_", 1)
        lwa_paths.append(Path(ref["peak_evolution"]["z500_lwa_root"])/name/f"LWA_{name}.nc")
    with (xr.open_dataset(source["t2m_anomaly"]) as temp,
          xr.open_dataset(lwa_paths[0]) as north,
          xr.open_dataset(lwa_paths[1]) as south):
        if blocking:
            assert lwa_paths[0].parent == Path(match["blocking"]["directory"])
            assert evolution_events.peak_core_centroid_lat.isin(north.lat.values).all()
            assert evolution_events.peak_core_centroid_lon.isin(north.lon.values).all()
        values, baseline = extract(evolution_events, dates, state_width, temp.t2m_anomaly,
                                   north.LWA_A, south.LWA_A, hw_path, ids.to_numpy(),
                                   climatology_months=months, anticyclonic=True)
    state = xr.Dataset(dict(t2m=(("event", "lag"), values[:, :, 0]),
                            lwa=(("event", "lag"), values[:, :, 1]/1e8),
                            heatwave_coverage=(("event", "lag"), values[:, :, 2]*100),
                            lwa_climatology=("event", baseline/1e8)),
                       coords={"event": evolution_events.event_id.to_numpy(), "lag": lags})
    if blocking:
        decay_summary(rank, state)
    budget_src = yaml.safe_load((CONFIG/ref["peak_lwa_budget"]["source_config"]).read_text())["input"]
    base_terms = tuple(BUDGET_STYLES if blocking else HEATING_TERMS)
    daily = extract_fixed_peak_box_budget(chosen.set_index("event_id"), budget_src, BUDGET_WIDTH,
                                          terms=base_terms,
                                          polar_singular_terms=(MOMENTUM,) if blocking else ())
    budget_terms = base_terms if blocking else (*base_terms, F1, F2)
    if blocking:
        assert daily[MOMENTUM].abs().max() < 1e3
    else:
        theta = yaml.safe_load((CONFIG/"QGPVLWA_theta_Fh_decomposition.yaml").read_text())["output"]
        flux_state = Path(theta["root"])/theta["state_scope"]
        sampled = sample_flux(daily, chosen, flux_state, half_width=BUDGET_WIDTH)
        daily = daily.merge(sampled, on=["event_id", "date"], validate="one_to_one")
        invalid = ~daily.in_archive | daily.missing_box_cells.ne(0) | ~np.isfinite(daily[[F1, F2]]).all(axis=1)
        if invalid.any():
            raise ValueError(f"{invalid.sum()} event-days have unavailable lower-boundary heat flux data")
        np.testing.assert_allclose(daily[F1] + daily[F2], daily[F0], rtol=3e-5, atol=1e-4)
        print("Maximum Fh split error:", float(abs(daily[F1] + daily[F2] - daily[F0]).max()), flush=True)
    print("Budget event-day ranges:", daily[list(budget_terms)].agg(["min", "max"]).to_string(), flush=True)
    tendency = daily.set_index(["event_id", "lag"])[list(budget_terms)].to_xarray().rename(event_id="event")
    np.testing.assert_array_equal(tendency.lag, BUDGET_LAGS)
    evolution = {name: state.sel(event=ids) for name, ids in groups.items()}
    budget = {name: tendency.sel(event=ids) for name, ids in groups.items()}
    for name, group in evolution.items():
        np.testing.assert_array_equal(group.event, budget[name].event)
        scores = chosen.set_index("event_id").loc[group.event.values, "score"]
        print(name, group.sizes["event"], "peak T2m score range (K)", (scores.min(), scores.max()),
              "climatological LWA", float(group[CLIM].mean()), flush=True)
    return evolution, budget, ROOT/"figs/AGUA_analysis"/nh_scope/"displacement"


def summarize(groups, fields):
    panels = []
    for name, events in groups.items():
        data = events[fields]
        if CLIM in fields:
            data = data.assign({CLIM: data[CLIM].broadcast_like(data.t2m)})
        panels.append((name, events.sizes["event"], data.mean("event"), intervals(data, terms=fields)))
    return panels


def draw(evolution, budget, target, event_label="ridge", *, paper_layout=False, hemisphere="NH",
         season="MJJAS"):
    days_label = f"Days from {event_label} end"
    cohort = "ridges" if event_label == "ridge" else "Type 1 blocking events"
    ridge_figure = event_label == "ridge" or paper_layout
    budget_styles = BUDGET_STYLES
    if ridge_figure:
        budget_styles = {key: BUDGET_STYLES[key] for key in HEATING_TERMS}
        budget_styles[F0] = (r"$F_h$ · Surface eddy heat flux", *TERMS[F0][1:])
    top = summarize(evolution, list(STATE))
    bottom = summarize(budget, list(budget_styles))
    figure = plt.figure(figsize=(13.7, 9.4) if ridge_figure else (12.6, 8.0), layout="constrained")
    axis_font, tick_font = (12, 12) if ridge_figure else (10, 10)
    layout = figure.add_gridspec(2, 1, height_ratios=(4.1, 3.0))
    topgrid = layout[0].subgridspec(1, 2)
    budgets = layout[1].subgridspec(1, 2)
    top_limits = {}
    for key in ("t2m", "lwa", COVERAGE):
        bounds = np.stack([ci[key].values for _, _, _, ci in top])
        low = min(0, float(bounds.min()))
        upper = float(bounds.max())
        headroom = .57 if ridge_figure and key != COVERAGE else .08
        top_limits[key] = (low, upper+headroom*(upper-low))
    bounds = np.concatenate([ci.to_array().values.ravel() for _, _, _, ci in bottom])
    low, high = min(0, bounds.min()), max(0, bounds.max())
    pad = .075*(high-low)
    for j, (name, n, avg, ci) in enumerate(top):
        g = topgrid[0, j].subgridspec(2, 1, hspace=.025, height_ratios=(2.9, 1))
        ax = figure.add_subplot(g[0])
        bars = figure.add_subplot(g[1], sharex=ax)
        right = ax.twinx()
        for panel, key, label, color, linestyle, marker in (
            (ax, "t2m", "T2m anomaly", T2M_COLOR, "-", "^"),
            (right, "lwa", "Anticyclonic Z500 LWA", LWA_COLOR, "-", "o"),
            (right, CLIM, f"{season} LWA climatology", LWA_COLOR, "--", None),
        ):
            panel.fill_between(avg.lag, ci[key].sel(bound="lower"), ci[key].sel(bound="upper"),
                               alpha=.17, linewidth=0, color=color)
            panel.plot(avg.lag, avg[key], ls=linestyle, marker=marker, lw=1.55, ms=3, color=color, label=label)
        for panel, key, color in ((ax, "t2m", T2M_COLOR), (right, "lwa", LWA_COLOR)):
            panel.set_ylim(top_limits[key])
            panel.tick_params(axis="y", colors=color, labelsize=tick_font)
            panel.yaxis.set_major_locator(MaxNLocator(5))
        fraction = avg[COVERAGE].values
        error = np.maximum(0, np.vstack((fraction-ci[COVERAGE].sel(bound="lower").values,
                                        ci[COVERAGE].sel(bound="upper").values-fraction)))
        bars.bar(avg.lag, fraction, color=COVERAGE_COLOR, width=.78, yerr=error, label="Heatwave coverage",
                 error_kw={"ecolor": ".30", "elinewidth": .75, "capsize": 1.6})
        bars.set(xlim=(avg.lag.min()-.55, avg.lag.max()+.55), ylim=top_limits[COVERAGE],
                 xticks=avg.lag.values[::2], xlabel=days_label)
        bars.yaxis.set_major_locator(MaxNLocator(3))
        bars.tick_params(labelsize=tick_font)
        bars.xaxis.label.set_size(axis_font)
        ax.tick_params(axis="x", labelbottom=False)
        letter = f"({chr(97+j)})"
        if ridge_figure:
            ax.set_title(letter, loc="left", fontsize=14, fontweight="semibold")
        else:
            ax.set_title(f"{letter} {name} · N = {n:,} · ±10° box")
        if j == 0:
            ax.set_ylabel("T2m anomaly (K)", color=T2M_COLOR, fontsize=axis_font)
            bars.set_ylabel("Heatwave\ncoverage (%)", fontsize=axis_font)
        else:
            right.set_ylabel("Anticyclonic Z500 LWA\n(10⁸ m²)", color=LWA_COLOR, fontsize=axis_font)
        for panel in (ax, bars):
            panel.axvline(0, color=".42", lw=.8, ls=":", zorder=5)
            panel.grid(axis="y", alpha=.18)
        legend_axes = (ax, right) if ridge_figure else (ax, right, bars)
        legend_items = [item for panel in legend_axes for item in zip(*panel.get_legend_handles_labels())]
        if ridge_figure:
            right.legend(*zip(*legend_items), loc="upper left", fontsize=11, frameon=False)
            lwa_event = evolution[name].lwa
            decay_rate = ((lwa_event.sel(lag=2)-lwa_event.sel(lag=-2))/4).mean("event").item()
            assert np.isfinite(decay_rate)
            right.text(.98, .94, f"Decay rate: {decay_rate:+.3f} × 10⁸ m² day⁻¹",
                       transform=right.transAxes, ha="right", va="top", fontsize=12)
            print(name, "displayed decay rate", decay_rate, flush=True)
        elif j == 0:
            evolution_legend = legend_items
    for j, (name, n, avg, ci) in enumerate(bottom):
        ax = figure.add_subplot(budgets[0, j])
        for key, (label, color, ls) in budget_styles.items():
            ax.fill_between(avg.lag, ci[key].sel(bound="lower"), ci[key].sel(bound="upper"),
                            alpha=.16, color=color, linewidth=0)
            ax.plot(avg.lag, avg[key], label=label, color=color, ls=ls, lw=1.65)
        ax.axhline(0, color=".55", lw=.7)
        ax.axvline(0, color=".42", lw=.8, ls=":")
        ax.grid(axis="y", alpha=.18)
        ax.set(xticks=BUDGET_LAGS, xlim=(-5.55, 7.55), ylim=(low-pad, high+pad), xlabel=days_label)
        ax.tick_params(labelsize=tick_font)
        ax.xaxis.label.set_size(axis_font)
        letter = f"({chr(99+j)})"
        if ridge_figure:
            ax.set_title(letter, loc="left", fontsize=14, fontweight="semibold")
        else:
            ax.set_title(f"{letter} {name} · N = {n:,} · ±15° box")
        if j == 0:
            ax.set_ylabel("QGPV column LWA tendency\n(m s⁻¹ day⁻¹)", fontsize=axis_font)
            budget_legend = list(zip(*ax.get_legend_handles_labels()))
    legend = budget_legend if ridge_figure else evolution_legend+budget_legend
    figure.legend(*zip(*legend), ncols=4,
                  loc="outside lower center", frameon=False, fontsize=11 if ridge_figure else 8.5)
    if ridge_figure:
        print("Displayed budget y-limits", (low-pad, high+pad), flush=True)
    box_label = f" (±{RIDGE_EXTREME_BOX_HALF_WIDTH}° box)" if ridge_figure else ""
    region = "Southern" if hemisphere == "SH" else "Northern"
    title = (f"{region} Hemisphere {season} {cohort} · Evolution and column LWA budget\n"
             f"Ranked by peak-day T2m anomaly{box_label} · Fixed {event_label} peak-day center\n"
             "Shading and whiskers show pointwise 95% bootstrap confidence intervals")
    if not ridge_figure:
        title += "\nMeridional momentum flux convergence excludes latitude ±90°"
    figure.suptitle(title, fontsize=14 if ridge_figure else 12)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp.png")
    figure.savefig(temp, dpi=300)
    temp.replace(target)
    plt.close(figure)
    print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocking-type1", action="store_true")
    args = parser.parse_args()
    evolution, budget, dest = read_inputs(blocking=args.blocking_type1)
    stem = (STEM.replace("_ridge_end_", "_blocking_type1_end_") if args.blocking_type1
            else STEM.replace("a_", "Fig6_", 1))
    event_label = "blocking" if args.blocking_type1 else "ridge"
    draw(evolution, budget, dest/f"{stem}.png", event_label=event_label)
