"""Plot the 2017 Eurasian ridge and heatwave lifespan with aligned daily budgets."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S17_peak_lwa_budget import TERMS as LWA_TERMS, extract_fixed_peak_box_budget
from S57_eulerian_temperature import budget_error, path_for
from S58_eulerian_temperature_products import STYLE as TEMPERATURE_STYLES
from S59_eulerian_temperature_heatwave_fraction import box_indices
from S60_cooccurred_heatwave_temperature import read_year
from S92_plot_ridge_end_lwa_evolution_budget import CONFIG, ROOT, RIDGE_CONFIG
from S94_ridge_heatwave_decay_case import mean_boxes

RIDGE_ID = 8243
HEATWAVE_ID = 8880
LAGS = np.arange(-8, 2)
STATE_WIDTH = 10
BUDGET_WIDTH = 15
STEM = "NH_MJJAS_Eurasian_ridge_8243_heatwave_8880_endm8p1_temperature_LWA_budgets"
LWA_COLOR = "#126d9b"
T2M_COLOR = "#af3928"
RIDGE_COLOR = "#175674"
HEATWAVE_COLOR = "#a63e2b"
LWA_STYLES = {**LWA_TERMS,
              "F_div_column": ("Zonal flux convergence", "#ad5813", "-"),
              "Fm_div_column": ("Meridional momentum flux convergence", "#474747", "--"),
              "Fh_div_column": ("Lower-boundary eddy heat flux", "#75449a", "-"),
              "dAdt_LRGHR_column": ("Large-scale condensation", "#1378a9", "-"),
              "dAdt_TTSWR_column": ("Shortwave heating", "#bf8b20", ":"),
              "dAdt_TTLWR_column": ("Longwave heating", "#267f81", "--")}


def load():
    ridge_cfg = yaml.safe_load(RIDGE_CONFIG.read_text())["output"]
    frequency = yaml.safe_load((CONFIG/"AGUA_analysis_ridge_heatwave_frequency.yaml").read_text())
    hw = yaml.safe_load((CONFIG/frequency["heatwave_config"]).read_text())["output"]
    ref = yaml.safe_load((CONFIG/"AGUA_analysis_NH_peak_t2m.yaml").read_text())
    sources = yaml.safe_load((CONFIG/ref["peak_lwa_budget"]["source_config"]).read_text())["input"]
    scope = ridge_cfg["directory"]
    ridge_csv = Path(ridge_cfg["root"])/scope/f"events_{scope}.csv"
    hw_csv = Path(hw["data_root"])/hw["directory"]/f"heatwave_{hw['directory']}_{hw['suffix']}.csv"
    ridge = pd.read_csv(ridge_csv, parse_dates=["start", "end", "peak_date"]).loc[lambda f: f.event_id == RIDGE_ID]
    wave = pd.read_csv(hw_csv, usecols=["event_id", "start", "end"], parse_dates=["start", "end"]
                       ).loc[lambda f: f.event_id == HEATWAVE_ID]
    assert len(ridge) == len(wave) == 1 and ridge.hemisphere.iat[0] == "NH"
    r, h = ridge.iloc[0], wave.iloc[0]
    dates = pd.DatetimeIndex(r.end+pd.to_timedelta(LAGS, unit="D"))
    assert dates.year.nunique() == 1 and (h.end-r.end).days == -1 and dates[LAGS==0][0] == r.end
    nh = ref["input"]["scope"].replace("JRA3Q_", "JRA3Q_NH_", 1)
    lwa_file = Path(ref["peak_evolution"]["z500_lwa_root"])/nh/f"LWA_{nh}.nc"
    with xr.open_dataset(lwa_file) as source:
        field = source.LWA_A
        assert field.units == "m2"
        lwa = mean_boxes(field, ridge, LAGS, STATE_WIDTH, anticyclonic=True)[0]/1e8
    with xr.open_dataset(sources["t2m_anomaly"]) as source:
        field = source.t2m_anomaly.sortby("lat")
        assert field.units == "K"
        t2m = mean_boxes(field, ridge, LAGS, STATE_WIDTH)[0]
    year = r.end.year
    with xr.open_dataset(path_for("temperature_budget_anomaly", year)) as source:
        lat, lon = source.lat.values, source.lon.values
    box = box_indices(lat, lon, r.peak_core_centroid_lat, r.peak_core_centroid_lon, BUDGET_WIDTH)
    names = tuple(TEMPERATURE_STYLES)
    values = read_year(year, dates, np.zeros(len(dates), dtype=int), [box], lat, lon, names=names)
    temperature = pd.DataFrame(values[:, :len(names)], columns=names, index=dates)
    assert np.isfinite(temperature).all().all()
    assert np.max(np.abs(budget_error(temperature))) < 5e-5
    print("Temperature common valid area fraction by date:", values[:, -2].round(4).tolist(), flush=True)
    print("Maximum Eulerian budget closure error:", np.max(np.abs(budget_error(temperature))), flush=True)
    lwa_budget = extract_fixed_peak_box_budget(ridge.set_index("event_id"), sources, BUDGET_WIDTH,
                                               terms=LWA_STYLES, polar_singular_terms=("Fm_div_column",), lags=LAGS)
    np.testing.assert_array_equal(lwa_budget.date, dates)
    # Validate the values and units against the parent case analysis.
    np.testing.assert_allclose(lwa[np.isin(LAGS, [-2, 0])], [1.734842, .174766], atol=1e-6)
    np.testing.assert_allclose(lwa_budget.Fh_div_column[LAGS==0], [-1.061844], atol=1e-6)
    frame = pd.DataFrame({"lag": LAGS, "lwa_1e8_m2": lwa, "t2m_anomaly_K": t2m}, index=dates)
    frame = frame.join(temperature).join(lwa_budget.set_index("date")[list(LWA_STYLES)])
    assert len(frame) == len(LAGS) and np.isfinite(frame).all().all()
    assert all(start in frame.index for start in (r.start, h.start))
    print(frame.to_string(float_format=lambda a: f"{a:.5f}"), flush=True)
    dest = ROOT/"figs/AGUA_analysis"/scope.replace("JRA3Q_", "JRA3Q_NH_", 1)/"displacement"
    return r, h, frame, dest


def draw(ridge, wave, data, target):
    days = mdates.date2num(data.index)
    start, end = days[0], days[-1]
    fig, (lifetimes, state, temp, lwa) = plt.subplots(
        4, 1, sharex=True, figsize=(12.8, 9.6), layout="constrained",
        gridspec_kw={"height_ratios": [.67, 1.85, 2.2, 2.4]})
    lifetimes.spines[:].set_visible(False)
    lifetimes.set(ylim=(-.25, 1.6), yticks=[])
    lifetimes.tick_params(axis="x", bottom=False)
    lifetimes.set_title("(a) Anticyclonic Z500 LWA and T2m anomaly · ±10° box", loc="left", fontsize=11.5)
    for yp, event, name, color in ((1, ridge, "Ridge", RIDGE_COLOR), (0, wave, "Heatwave", HEATWAVE_COLOR)):
        left, right = mdates.date2num([event.start, event.end])
        lifetimes.hlines(yp, max(start, left), right, lw=4, color=color)
        lifetimes.plot(max(start, left), yp, marker="<" if left < start else "|", linestyle="none",
                       color=color, ms=8)
        lifetimes.plot(right, yp, marker="|", linestyle="none", color=color, ms=10, mew=1.5)
        label = f"{name}: {event.start:%b %d}–{event.end:%b %d}"
        lifetimes.annotate(label, (start+.12, yp+.18), fontsize=9, color=color)
    for axes in (state, temp, lwa):
        axes.axvspan(mdates.date2num(wave.end), mdates.date2num(ridge.end), color="#dfc3a7", alpha=.20, zorder=0)
        axes.axvline(mdates.date2num(wave.end), color=HEATWAVE_COLOR, lw=.85, ls="--", zorder=1)
        axes.axvline(mdates.date2num(ridge.end), color=".36", lw=.9, ls=":", zorder=1)
        axes.grid(axis="y", color=".90", lw=.75)
    right = state.twinx()
    line_lwa, = state.plot(days, data.lwa_1e8_m2, "-o", ms=3.5, lw=1.85, color=LWA_COLOR,
                           label="Anticyclonic Z500 LWA")
    line_t, = right.plot(days, data.t2m_anomaly_K, "-^", ms=3.5, lw=1.7, color=T2M_COLOR,
                         label="T2m anomaly")
    state.set_ylabel("LWA (10⁸ m²)", color=LWA_COLOR)
    right.set_ylabel("T2m anomaly (K)", color=T2M_COLOR)
    state.tick_params(axis="y", colors=LWA_COLOR)
    right.tick_params(axis="y", colors=T2M_COLOR)
    state.legend(handles=[line_lwa, line_t], loc="upper right", fontsize=9, frameon=False)
    for panel, styles, title, units in (
           (temp, TEMPERATURE_STYLES, "(b) Eulerian temperature tendency anomalies · 800–975 hPa · ±15° box", "K day⁻¹"),
           (lwa, LWA_STYLES, "(c) QGPV column LWA tendencies · ±15° box", "m s⁻¹ day⁻¹")):
        panel.axhline(0, color=".46", lw=.7, zorder=2)
        for term, (label, color, ls) in styles.items():
            panel.plot(days, data[term], color=color, ls=ls, lw=2 if term in ("TEND", "Fh_div_column") else 1.5,
                       marker="o", ms=3 if term in ("TEND", "Fh_div_column") else 2.4, label=label)
        panel.set_title(title, loc="left", fontsize=11.5)
        panel.set_ylabel(units)
        panel.legend(loc="upper center", bbox_to_anchor=(.5, -.045), ncols=3 if panel is temp else 4,
                     fontsize=8.4, frameon=False)
    # Place the actual dates on the shared bottom axis, above the wave-activity legend.
    lwa.set_xlim(start-.45, end+.45)
    lwa.set_xticks(days, [f"{date:%b %d}\n{lag:+d}" if lag else f"{date:%b %d}\nDay 0"
                          for date, lag in zip(data.index, LAGS, strict=True)])
    lwa.tick_params(axis="x", labelsize=8.5)
    lwa.get_legend().set_bbox_to_anchor((.5, -.24))
    for panel in (state, temp):
        panel.tick_params(axis="x", bottom=False, labelbottom=False)
    day_handles = [Line2D([0], [0], color=color, ls=style, label=name)
                   for name, color, style in (("Heatwave last day", HEATWAVE_COLOR, "--"), ("Ridge last day", ".36", ":"))]
    lifetimes.legend(handles=day_handles, loc="center right", ncols=2, fontsize=8.2, frameon=False)
    fig.suptitle(f"Ridge {RIDGE_ID} and heatwave {HEATWAVE_ID} · Western Russia · {ridge.end:%Y}\n"
                 f"Day 0: {ridge.end:%b %d} · Fixed ridge peak-day center "
                 f"({ridge.peak_core_centroid_lat:.1f}°N, {ridge.peak_core_centroid_lon:.1f}°E)", fontsize=13.5)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=300)
    temporary.replace(target)
    plt.close(fig)
    print(target, flush=True)


if __name__ == "__main__":
    ridge, wave, data, dest = load()
    draw(ridge, wave, data, dest/f"{STEM}.png")
