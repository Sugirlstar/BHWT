"""Find and illustrate a Eurasian ridge decay case using the established tracked pairs."""

from pathlib import Path

import cartopy.crs as ccrs
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S5_peak_ridge_evolution import grid_cell_areas
from S57_eulerian_temperature import SCRATCH
from S92_plot_ridge_end_lwa_evolution_budget import CONFIG, ROOT, RIDGE_CONFIG

RIDGE_BOX = (25, 65, 50, 68)
WIDTH = 10
LAGS = np.arange(-6, 6)
CASE_STEM = "NH_MJJAS_Eurasian_ridge_heatwave_end_LWA_Fh_case"


def mean_boxes(field, events, lags, width, *, anticyclonic=False):
    """Read each requested date once and apply the original spherical area mean."""
    lat, lon = field.lat.values, field.lon.values
    calendar = pd.DatetimeIndex(field.time.values)
    area = grid_cell_areas(lat, lon, 6371).reshape(len(lat), len(lon))
    dates = events.end.to_numpy()[:, None]+lags*np.timedelta64(1, "D")
    requests = pd.DataFrame({"date": dates.ravel(), "row": np.repeat(np.arange(len(events)), len(lags)),
                             "lag_index": np.tile(np.arange(len(lags)), len(events))})
    was_requested = pd.DatetimeIndex(requests.date.unique()).sort_values()
    assert was_requested.isin(calendar).all()
    boxes = []
    for e in events.itertuples():
        dy = lat-e.peak_core_centroid_lat
        dx = (lon-e.peak_core_centroid_lon+180)%360-180
        box = np.ix_(np.flatnonzero((dy >= -width) & (dy < width)),
                     np.flatnonzero((dx >= -width) & (dx < width)))
        assert area[box].sum() > 0
        boxes.append((box, area[box]/area[box].sum()))
    values = np.full(dates.shape, np.nan)
    by_day = requests.groupby("date").indices
    for _, months in pd.Series(was_requested).groupby(was_requested.to_period("M")):
        grids = field.sel(time=months.to_numpy()).transpose("time", "lat", "lon").values
        if anticyclonic:
            grids = grids/np.cos(np.deg2rad(lat))[:, None]
        for date, grid in zip(months, grids, strict=True):
            for i in by_day[date]:
                row, lag = requests.row.iat[i], requests.lag_index.iat[i]
                box, weights = boxes[row]
                data = grid[box]
                assert np.isfinite(data).all(), (field.name, int(events.event_id.iat[row]), date)
                values[row, lag] = np.sum(data*weights)
    assert np.isfinite(values).all()
    return values


def select_pairs(ridge, scope, hw_dir, hw_stem, hw_scope):
    pairs_path = SCRATCH/"heatwave_displacement_lonpm10_latpm10/MJJAS_ridge_peak_pairs.csv"
    pairs = pd.read_csv(pairs_path)
    events = pd.read_csv(ridge/f"events_{scope}.csv", parse_dates=["peak_date", "start", "end"])
    west, east, south, north = RIDGE_BOX
    events = events.loc[events.hemisphere.eq("NH") & events.peak_date.dt.month.between(5, 9)
                        & events.peak_core_centroid_lon.between(west, east)
                        & events.peak_core_centroid_lat.between(south, north)]
    tracks = pd.read_csv(hw_dir/f"{hw_stem}.csv", usecols=["event_id", "start", "end", "peak_date", "hemisphere"],
                         parse_dates=["start", "end", "peak_date"])
    tracks = tracks.loc[tracks.hemisphere.eq("NH") & tracks.peak_date.dt.month.between(5, 9)]
    candidates = pairs.merge(events, left_on="ridge_id", right_on="event_id", validate="many_to_one")
    candidates = candidates.merge(tracks.drop(columns="hemisphere").add_prefix("hw_"),
                                  left_on="heatwave_id", right_on="hw_event_id", validate="many_to_one")
    candidates["termination_lag"] = (candidates.hw_end-candidates.end).dt.days
    candidates = candidates.loc[candidates.termination_lag.between(-3, -1) & candidates.hw_end.ge(candidates.start)]
    daily_objects = hw_dir/f"daily_objects_{hw_scope}.csv"
    objects = pd.concat([part.loc[part.event_id.isin(candidates.heatwave_id)]
                         for part in pd.read_csv(daily_objects, chunksize=200000, parse_dates=["date"],
                                                 usecols=["event_id", "date", "centroid_lat", "centroid_lon"])])
    candidates = candidates.merge(objects, left_on=["heatwave_id", "hw_end"],
                                  right_on=["event_id", "date"], validate="many_to_one", suffixes=("", "_object"))
    y1, y2 = np.deg2rad(candidates.peak_core_centroid_lat), np.deg2rad(candidates.centroid_lat)
    dx = (candidates.centroid_lon-candidates.peak_core_centroid_lon+180)%360-180
    dy = candidates.centroid_lat-candidates.peak_core_centroid_lat
    candidates["distance_km"] = 2*6371*np.arcsin(np.sqrt(np.sin((y2-y1)/2)**2+
                                           np.cos(y1)*np.cos(y2)*np.sin(np.deg2rad(dx)/2)**2))
    candidates = candidates.loc[(dx.abs() <= WIDTH) & (dy.abs() <= WIDTH) & candidates.distance_km.le(650)].copy()
    observations = pd.read_csv(ridge/f"event_days_{scope}.csv", parse_dates=["date"],
                               usecols=["date", "event_id", "mask_observation"])
    candidates = candidates.merge(observations, left_on=["ridge_id", "hw_end"], right_on=["event_id", "date"],
                                  validate="many_to_one", suffixes=("", "_ridge_day"))
    mask_file = ridge/f"event_masks_{scope}.nc"
    hw_file = hw_dir/f"{hw_stem}.nc"
    with xr.open_dataset(mask_file) as masks, xr.open_dataset(hw_file) as hw:
        np.testing.assert_array_equal(masks.lat, hw.lat)
        np.testing.assert_array_equal(masks.lon, hw.lon)
        lat, lon = hw.lat.values, hw.lon.values
        weights = grid_cell_areas(lat, lon, 6371)
        labels = hw.event_id.sel(time=np.sort(candidates.hw_end.unique())).load()
        coverage = []
        for item in candidates.itertuples():
            idx = int(item.mask_observation)
            assert masks.event_id.isel(observation=idx).item() == item.ridge_id
            start = int(masks.area_start.isel(observation=idx).item())
            count = int(masks.area_count.isel(observation=idx).item())
            pixels = masks.area_grid_index[start:start+count].values
            footprint = labels.sel(time=item.hw_end).values.ravel() == item.heatwave_id
            assert footprint.any()
            coverage.append(weights[pixels][footprint[pixels]].sum()/weights[footprint].sum())
    candidates["overlap_on_hw_end"] = coverage
    threshold = yaml.safe_load((CONFIG/"AGUA_analysis_ridge_heatwave_frequency.yaml").read_text())["minimum_daily_overlap_fraction"]
    candidates = candidates.loc[candidates.overlap_on_hw_end.gt(threshold)]
    print("Qualifying final-day pairs:", len(candidates), "unique ridges:", candidates.ridge_id.nunique(), flush=True)
    assert len(candidates)
    return candidates, mask_file, hw_file


def draw_case(case, lwa, flux, mask_file, hw_file, temperature_file, target):
    with xr.open_dataset(mask_file) as masks, xr.open_dataset(hw_file) as hw, xr.open_dataset(temperature_file) as t:
        lat, lon = hw.lat.values, hw.lon.values
        idx = int(case.mask_observation)
        start = masks.area_start.isel(observation=idx).item()
        count = masks.area_count.isel(observation=idx).item()
        ridge_mask = np.zeros(len(lat)*len(lon), dtype=bool)
        ridge_mask[masks.area_grid_index[start:start+count].values] = True
        wave = hw.event_id.sel(time=case.hw_end).values == case.heatwave_id
        temp = t.t2m_anomaly.sortby("lat").sel(time=case.hw_end)
        np.testing.assert_array_equal(temp.lat, lat)
        np.testing.assert_array_equal(temp.lon, lon)
        temp = temp.values
    fig = plt.figure(figsize=(11, 5.4), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=(1.16, 1), hspace=.08)
    ax = fig.add_subplot(gs[:, 0], projection=ccrs.PlateCarree())
    extent = (max(0, case.peak_core_centroid_lon-28), case.peak_core_centroid_lon+28,
              case.peak_core_centroid_lat-20, case.peak_core_centroid_lat+18)
    ax.set_extent(extent)
    ax.coastlines(resolution="110m", linewidth=.7)
    ax.set_xticks(np.arange(0, 101, 10)[(np.arange(0,101,10) >= extent[0]) & (np.arange(0,101,10) <= extent[1])])
    ticks = np.arange(30, 90, 10)
    ax.set_yticks(ticks[(ticks >= extent[2]) & (ticks <= extent[3])])
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    mesh = ax.contourf(lon, lat, temp, levels=np.arange(-12, 13, 2), cmap="RdBu_r", extend="both")
    ax.contour(lon, lat, ridge_mask.reshape(len(lat), len(lon)), levels=[.5], colors=["#215f8b"], linewidths=1.6)
    ax.contour(lon, lat, wave, levels=[.5], colors=["#752231"], linewidths=1.7)
    x, y = case.peak_core_centroid_lon, case.peak_core_centroid_lat
    ax.add_patch(Rectangle((x-WIDTH,y-WIDTH), 2*WIDTH, 2*WIDTH, fill=False, ls=":", linewidth=1.35, color="#18202a"))
    ax.plot(x, y, "+", color="#114262", mec="#114262", mew=2, ms=10)
    ax.plot(case.centroid_lon, case.centroid_lat, "x", color="#752231", mew=1.9, ms=8)
    fig.colorbar(mesh, ax=ax, location="bottom", pad=.06, aspect=26, label="T2m anomaly (K)")
    ax.set_title(f"(a) Heatwave last day · {case.hw_end:%Y-%m-%d}")
    handles = [Line2D([0],[0], color=color, label=label, marker=mark, lw=1.45)
               for color, label, mark in (("#215f8b","Ridge footprint and peak center","+"),
                                          ("#752231","Heatwave footprint and last-day center","x"))]
    ax.legend(handles=handles, loc="lower left", fontsize=7.7, framealpha=.9)
    for i, (values, color, ylabel, title) in enumerate((
            (lwa, "#215f8b", "Anticyclonic LWA (10⁸ m²)", "(b) Z500 anticyclonic LWA · ±10° box"),
            (flux, "#762f7f", "LWA tendency (m s⁻¹ day⁻¹)", "(c) Lower-boundary eddy heat flux · ±15° box"))):
        ts = fig.add_subplot(gs[i, 1])
        ts.axvline(case.termination_lag, color="#752231", lw=1, ls="--", label="Heatwave last day")
        ts.axvline(0, color=".30", lw=1, ls=":", label="Ridge last day")
        ts.axhline(0, color=".5", lw=.6)
        ts.plot(LAGS, values, "-o", color=color, lw=1.8, ms=4)
        at = np.isin(LAGS, [-2, 2])
        ts.scatter(LAGS[at], values[at], facecolors="white", edgecolors=color, zorder=6)
        ts.set(xlim=(LAGS[0]-.4,LAGS[-1]+.4), xticks=LAGS, ylabel=ylabel, title=title)
        ts.grid(axis="y", alpha=.25)
        if i == 0:
            ts.tick_params(labelbottom=False)
            ts.legend(loc="best", fontsize=8, frameon=False)
        else:
            ts.set_xlabel("Days from ridge end")
    fig.suptitle(f"Eurasian ridge {case.ridge_id} · ridge ends {case.end:%Y-%m-%d} · heatwave {case.heatwave_id}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=260)
    tmp.replace(target)
    plt.close(fig)
    print(target, flush=True)


def main():
    match = yaml.safe_load((CONFIG/"AGUA_analysis_ridge_heatwave_frequency.yaml").read_text())
    ref = yaml.safe_load((CONFIG/"AGUA_analysis_NH_peak_t2m.yaml").read_text())
    cfg = yaml.safe_load(RIDGE_CONFIG.read_text())["output"]
    budget = yaml.safe_load((CONFIG/ref["peak_lwa_budget"]["source_config"]).read_text())["input"]
    hw = yaml.safe_load((CONFIG/match["heatwave_config"]).read_text())["output"]
    scope = cfg["directory"]
    nh_scope = scope.replace("JRA3Q_", "JRA3Q_NH_", 1)
    ridge = Path(cfg["root"])/scope
    hw_dir = Path(hw["data_root"])/hw["directory"]
    hw_stem = f"heatwave_{hw['directory']}_{hw['suffix']}"
    pairs, mask, heatwave = select_pairs(ridge, scope, hw_dir, hw_stem, hw["directory"])
    events = pairs.drop_duplicates("ridge_id").reset_index(drop=True)
    nh = ref["input"]["scope"].replace("JRA3Q_", "JRA3Q_NH_", 1)
    with xr.open_dataset(Path(ref["peak_evolution"]["z500_lwa_root"])/nh/f"LWA_{nh}.nc") as data:
        lwa = mean_boxes(data.LWA_A, events, LAGS, WIDTH, anticyclonic=True)/1e8
    with xr.open_dataset(Path(budget["budget_root"])/f"Fh_div_column_{budget['budget_period']}.nc") as data:
        flux = mean_boxes(data.Fh_div_column, events, LAGS, 15)*86400
    i2, j2 = np.searchsorted(LAGS, (-2,2))
    i1, j1 = np.searchsorted(LAGS, (-1,1))
    j0, = np.flatnonzero(LAGS == 0)
    changes = events[["ridge_id"]].assign(
        lwa_pre=lwa[:,i2], lwa_post=lwa[:,j2], lwa_delta=lwa[:,j2]-lwa[:,i2],
        fh_pre=flux[:,i2], fh_post=flux[:,j2], fh_delta=flux[:,j2]-flux[:,i2],
        lwa_near=lwa[:,j1]-lwa[:,i1], fh_near=flux[:,j1]-flux[:,i1],
        fh_end=flux[:,j0], lwa_end=lwa[:,j0])
    changes["lwa_fraction_drop"] = -changes.lwa_delta/changes.lwa_pre
    ranked = pairs.merge(changes, on="ridge_id", validate="many_to_one")
    strong = ranked.loc[(ranked.lwa_fraction_drop >= .40) & (ranked.lwa_near < 0)
                        & (ranked.fh_near < 0) & (ranked.fh_delta < 0) & (ranked.fh_pre > 0)].copy()
    assert len(strong)
    strong["rank_score"] = (strong.lwa_delta.rank(pct=True)+strong.fh_delta.rank(pct=True)
                            +strong.fh_near.rank(pct=True)) / 3
    strong = strong.sort_values(["rank_score", "distance_km", "termination_lag"], ascending=[True,True,False])
    fields = ["ridge_id", "heatwave_id", "peak_date", "end", "hw_end", "peak_core_centroid_lat",
              "peak_core_centroid_lon", "centroid_lat", "centroid_lon", "distance_km", "overlap_on_hw_end",
              "lwa_pre", "lwa_end", "lwa_post", "lwa_fraction_drop", "fh_pre", "fh_end", "fh_post", "fh_near"]
    print("Strong pairs:", len(strong), "\n", strong[fields].head(10).to_string(index=False), flush=True)
    case = strong.iloc[0]
    slot, = np.flatnonzero(events.ridge_id.eq(case.ridge_id))
    print("Selected ridge (start/peak/end):", case.start, case.peak_date, case.end,
          "heatwave (start/peak/end):", case.hw_start, case.hw_peak_date, case.hw_end, flush=True)
    print(pd.DataFrame({"lag": LAGS, "LWA_1e8_m2": lwa[slot], "Fh_m_s_day": flux[slot]}).to_string(index=False), flush=True)
    dest = ROOT/"figs/AGUA_analysis"/nh_scope/"displacement"
    draw_case(case, lwa[slot], flux[slot], mask, heatwave, budget["t2m_anomaly"],
              dest/f"{CASE_STEM}_{int(case.ridge_id)}.png")


if __name__ == "__main__":
    main()
