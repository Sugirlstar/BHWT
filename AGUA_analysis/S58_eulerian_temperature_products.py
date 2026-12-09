"""Validate the budget and build climatology, anomalies, and Figure 4 composites."""
import argparse
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
import xarray as xr
import yaml

from S57_eulerian_temperature import (CFG, CLOSURE, CONFIG, FIGURES, FORECAST, HALF, METHOD, PILOT,
                                      SCRATCH, SOURCE, TERMS, atomic_json, budget_error,
                                      check_complete, dates_for_year, field_attrs, path_for)

YEARS = range(CFG["years"][0], CFG["years"][1]+1)
BUDGET_TERMS = tuple(TERMS)
FIGURE_STEM = "Fig4_NH_ridge_endm5p7_temperature_budget_coldest100_hottest100_summer_lonpm15_latpm15"
STYLE = {
    "TEND": ("Total tendency", "black", "-"),
    "HADV": ("Horizontal advection", "#2377a8", "-"),
    "VERT": ("Vertical motion", "#7644a3", "-"),
    "RAD": ("Net radiative heating", "#ba3d3b", "-"),
    "OTHER_DIAB": ("Other diabatic heating", "#39834d", "-"),
    "RES": ("Residual", "#666666", "--"),
}
FIGSIZE = (11.8, 4.5)
DPI = 350
LINE_WIDTH = 1.6
INTERVAL_LABEL = "Shading shows pointwise 95% bootstrap confidence intervals"


def calendar_days(dates):
    # Reuse the calendar convention of the project T2m anomalies.
    import sys
    sys.path.insert(0, str(CONFIG.parents[1]/"Heatwave"))
    from S1_global_t2m_anomaly import calendar_days as t2m_calendar_days
    return t2m_calendar_days(dates)


def save(ds, target, method=METHOD):
    temp = target.with_suffix(".tmp.nc")
    encoding = {}
    for key, var in ds.data_vars.items():
        if var.ndim == 3 and var.dims[-2:] == ("lat", "lon"):
            encoding[key] = dict(zlib=True, complevel=2, chunksizes=(1, 30, 240))
        elif np.issubdtype(var.dtype, np.number):
            encoding[key] = dict(zlib=True, complevel=2)
    ds.attrs.update(complete=1, method=method, source=SOURCE["reference"],
                    pbs_job_id=os.environ.get("PBS_JOBID", "interactive"))
    ds.to_netcdf(temp, encoding=encoding)
    temp.replace(target)
    print(target, flush=True)


def require_years(prefix, padding):
    missing = []
    for year in YEARS:
        path = path_for(prefix, year)
        if not check_complete(path, dates_for_year(year, padding).values):
            missing.append(year)
    if missing:
        raise FileNotFoundError(f"{prefix} missing complete annual files: {missing}")


def inventory():
    """Check source filename coverage, size and year boundaries before production."""
    root = Path(SOURCE["root"])
    missing = []
    sizes = {}
    variables = {**SOURCE["variables"], **{f"midpoint_{key}": spec for key, spec in FORECAST.items()}}
    for year in YEARS:
        days = dates_for_year(year, HALF)
        start, end = days[0], days[-1]+pd.Timedelta(days=1)
        sizes[year] = 0
        for key, (group, variable, _) in variables.items():
            phase, stop = (3, 3) if key == "PS_FC" or key.startswith("midpoint_") else (0, 0 if group.startswith("anl") else 6)
            stamps = pd.date_range(start+pd.Timedelta(hours=phase),
                                   end-pd.Timedelta(hours=stop), freq="6h")
            month_ids = stamps.strftime("%Y%m").to_numpy()
            for month in np.unique(month_ids):
                wanted = stamps[month_ids == month].strftime("%Y%m%d%H").astype("int64").to_numpy()
                hits = np.zeros(len(wanted), dtype="int8")
                for path in (root/group/month).glob(f"jra3q.{group}.*.{variable}.*.nc"):
                    left, right = map(int, re.search(r"(\d{10})_(\d{10})\.nc$", path.name).groups())
                    used = (left <= wanted) & (wanted <= right)
                    hits += used
                    if used.any():
                        sizes[year] += path.stat().st_size
                if np.any(hits != 1):
                    missing.append({"variable": key, "month": month,
                                    "affected_hours": wanted[hits != 1].tolist()})
    result = {"years": [YEARS[0], YEARS[-1]], "source_file_envelope_bytes": sizes,
              "absent_or_overlapping_file_windows": missing}
    PILOT.mkdir(parents=True, exist_ok=True)
    atomic_json(PILOT/"archive_inventory.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if missing:
        raise ValueError(f"{len(missing)} source year/month/variable groups have incomplete coverage")


def describe_pilot():
    path = path_for("temperature_budget_pilot_simpson", root=PILOT)
    days = pd.date_range(CFG["pilot"]["start"], CFG["pilot"]["end"])
    if not check_complete(path, days.values):
        raise FileNotFoundError(path)
    with xr.open_dataset(path) as ds:
        pilot = ds.load()
    with xr.open_dataset(Path(SOURCE["root"])/SOURCE["land_mask"]) as ds:
        land = ds["land-sfc-cn-gauss"].isel(time=0).sel(lat=pilot.lat, lon=pilot.lon).values >= .5
    fields = {key: pilot[key].values.astype("float64") for key in TERMS}
    good = pilot.valid_intervals.values == 4
    for arr in fields.values():
        np.testing.assert_array_equal(np.isfinite(arr), good)
    if np.any(good & (pilot.terrain_intervals.values > 0)):
        raise ValueError("Below-ground columns in the valid mask")
    error = np.nanmax(np.abs(budget_error(fields)))
    if error > 3e-5:
        raise ValueError(f"Unexpected storage closure error: {error}")
    grid_w = np.cos(np.deg2rad(pilot.lat.values))[:, None]
    region = {"NH": np.ones_like(land), "land": land, "ocean": ~land,
              "near_pole_85_90N": np.broadcast_to(pilot.lat.values[:, None] >= 85, land.shape)}
    for lower, upper in zip(range(0, 90, 15), range(15, 91, 15)):
        region[f"{lower}_{upper}N"] = np.broadcast_to(
            (pilot.lat.values[:, None] >= lower) & (pilot.lat.values[:, None] < upper), land.shape)
    stats = {}
    for label, mask in region.items():
        sel = good & mask
        weight = np.broadcast_to(grid_w, good.shape)[sel]
        data = {key: arr[sel] for key, arr in fields.items() if key != "T"}
        data["RESOLVED_SUM"] = sum(data[key] for key in CLOSURE[1:-1])
        sample = {key: {"mean": float(np.average(val, weights=weight)),
                        "rms": float(np.sqrt(np.average(val**2, weights=weight)))}
                  for key, val in data.items()}
        sample["valid_cell_day_fraction"] = float(sel.sum()/(len(days)*mask.sum()))
        sample["residual_to_tendency_rms"] = sample["RES"]["rms"]/sample["TEND"]["rms"]
        sample["residual_to_resolved_rms"] = sample["RES"]["rms"]/sample["RESOLVED_SUM"]["rms"]
        sample["residual_absolute_p95"] = float(np.percentile(abs(data["RES"]), 95))
        stats[label] = sample
    result = json.loads(path.with_suffix(".json").read_text())
    result.update(closure_max_abs_K_day=float(error), region_statistics_K_day=stats)
    atomic_json(PILOT/"pilot_validation_simpson.json", result)
    print(json.dumps(stats, indent=2), flush=True)


def diagnose_pilot():
    """Test the contribution of subdaily sampling to the July pilot residual."""
    from S57_eulerian_temperature import (Archive, PRESSURE, SECONDS, analysis,
                                          interp_heating, mass_mean)
    days = pd.date_range(CFG["pilot"]["start"], CFG["pilot"]["end"])
    with xr.open_dataset(path_for("temperature_budget_pilot_simpson", root=PILOT)) as ds:
        reference = ds[["TEND", "HADV", "VERT", "RAD", "OTHER_DIAB", "RES"]].load()
    dt = pd.Timedelta(hours=6)
    # Compare directly against the archived model dynamical tendency and
    # separately remove the next-analysis minus +6 h forecast temperature increment.
    adhr_source = SOURCE["pilot_dynamical_tendency"]
    diagnostics = {key: [] for key in ("analysis_endpoints", "forecast_midpoint", "simpson",
                   "model_adhr", "simpson_without_increment", "model_adhr_without_increment",
                   "analysis_increment")}
    with Archive(ADHR=adhr_source) as archive, Archive(**FORECAST) as forecast:
        archive.read("T", days[0])
        lat = archive.active["T"][2]["lat"][:241].data.astype("float64")
        previous = analysis(archive, days[0], lat)
        for day in days:
            totals = {key: np.zeros((240, 960)) for key in
                      ("analysis_endpoints", "forecast_midpoint", "simpson",
                       "model_adhr", "analysis_increment")}
            t0 = previous[0].copy()
            for j in range(4):
                stamp = day+j*dt
                upcoming = analysis(archive, stamp+dt, lat)
                ps = archive.read("PS_FC", stamp+dt/2)[:240]
                _, hadv_fc, vert_fc, _ = analysis(forecast, stamp+dt/2, lat, "PS_FC")
                fc_end = forecast.read("T", stamp+dt)[1:, :240]
                fc_sp = forecast.read("PS_FC", stamp+dt)[:240]
                fc_end = np.where(fc_sp[None] >= PRESSURE[:, None, None], fc_end, np.nan)
                totals["analysis_increment"] += mass_mean(upcoming[0]-fc_end)
                adhr = archive.read("ADHR", stamp)[:, :240]
                a, b = archive.hybrid
                dyn = interp_heating(adhr[None], ps, a, b, PRESSURE)[0]
                midpoint_dyn = mass_mean(hadv_fc+vert_fc)*SECONDS
                endpoints = mass_mean((previous[1]+previous[2]+upcoming[1]+upcoming[2])/2)*SECONDS
                totals["analysis_endpoints"] += endpoints/4
                totals["forecast_midpoint"] += midpoint_dyn/4
                totals["simpson"] += (endpoints+2*midpoint_dyn)/12
                totals["model_adhr"] += mass_mean(dyn)*SECONDS/4
                previous = upcoming
            observed = reference.sel(time=day)
            endpoint_tend = mass_mean(previous[0]-t0)
            np.testing.assert_allclose(endpoint_tend[np.isfinite(observed.TEND)],
                                       observed.TEND.values[np.isfinite(observed.TEND)], atol=2e-6)
            base = (observed.TEND-observed.RAD-observed.OTHER_DIAB).values
            inc = totals.pop("analysis_increment")
            paired = np.isfinite(observed.RES)
            np.testing.assert_allclose((base-totals["simpson"])[paired], observed.RES.values[paired],
                                       atol=2e-5)
            diagnostics["analysis_increment"].append(inc)
            for key, field in totals.items():
                diagnostics[key].append(base-field)
                if key in ("simpson", "model_adhr"):
                    diagnostics[f"{key}_without_increment"].append(base-field-inc)
    arrays = {name: np.asarray(values) for name, values in diagnostics.items()}
    common = np.logical_and.reduce([np.isfinite(values) for values in arrays.values()])
    weights = np.broadcast_to(np.cos(np.deg2rad(lat[:240]))[None, :, None], common.shape)
    result = {"matched_cell_days": int(common.sum()), "full_cell_days": int(common.size),
              "summary_K_day": {}}
    for section, valid in {
        "NH": common,
        "0_15N": common & (lat[:240][None, :, None] < 15),
        "30_60N": common & (lat[:240][None, :, None] >= 30) & (lat[:240][None, :, None] < 60),
    }.items():
        scores = {}
        for name, arr in arrays.items():
            scores[name] = {"mean": float(np.average(arr[valid], weights=weights[valid])),
                            "rms": float(np.sqrt(np.average(arr[valid]**2, weights=weights[valid])))}
        result["summary_K_day"][section] = scores
    atomic_json(PILOT/"pilot_sampling_and_increment_diagnostics.json", result)
    print(json.dumps(result, indent=2), flush=True)


def climatology():
    require_years("temperature_budget", HALF)
    doy = calendar_days(dates_for_year(YEARS[0]))
    padded_doy = calendar_days(dates_for_year(YEARS[0], HALF))
    for year in YEARS:
        np.testing.assert_array_equal(padded_doy, calendar_days(dates_for_year(year, HALF)))
    target = path_for("temperature_budget_climatology")
    if check_complete(target, doy, "dayofyear"):
        print("Validated existing climatology", target, flush=True)
        return
    with xr.open_dataset(path_for("temperature_budget", YEARS[0])) as ds:
        coords = {"dayofyear": doy, "lat": ds.lat.values, "lon": ds.lon.values}
    dims = ("dayofyear", "lat", "lon")
    shape = len(padded_doy), len(coords["lat"]), len(coords["lon"])
    counts = np.zeros(shape, dtype="uint16")
    totals = {key: np.zeros(shape, dtype="float64") for key in TERMS}
    for year in YEARS:
        # Read one annual file into memory to keep Lustre reads sequential.
        # Its compressed chunks are laid out by day and then by variable.
        with nc.Dataset(path_for("temperature_budget", year), diskless=True) as ds:
            ds.set_auto_mask(False)
            np.testing.assert_array_equal(ds["lat"][:], coords["lat"])
            np.testing.assert_array_equal(ds["lon"][:], coords["lon"])
            valid = ds["valid_intervals"][:] == 4
            counts += valid
            for key, total in totals.items():
                np.add(total, ds[key][:], out=total, where=valid)
        print("Climatology input year", year, flush=True)
    windows = range(len(doy))
    pooled = np.stack([counts[j:j+2*HALF+1].sum(axis=0) for j in windows]).astype("uint16")
    temp = target.with_suffix(".tmp.nc")
    with nc.Dataset(temp, "w") as out:
        for key, vals in coords.items():
            out.createDimension(key, len(vals))
            coord = out.createVariable(key, "i2" if key == "dayofyear" else "f8", (key,))
            coord[:] = vals
        out["lat"].units, out["lon"].units = "degrees_north", "degrees_east"
        out["dayofyear"].long_name = "Calendar day on a 365-day calendar"
        out.method = METHOD
        out.pbs_job_id = os.environ.get("PBS_JOBID", "interactive")
        out.source = SOURCE["reference"]
        out.baseline_years = f"{YEARS[0]}–{YEARS[-1]}"
        out.climatology = f"Pool valid daily samples within ±{HALF} days; Feb 29 maps to Feb 28"
        kw = dict(zlib=True, complevel=2, chunksizes=(1, 30, 240))
        var = out.createVariable("sample_count", "u2", dims, fill_value=False, **kw)
        var.long_name = "Valid daily grid cells in the calendar-day window across the baseline years"
        var[:] = pooled
        for key in TERMS:
            total = totals.pop(key)
            var = out.createVariable(key, "f4", dims, fill_value=np.nan, **kw)
            var.setncatts(field_attrs(key))
            for j in windows:
                sums = total[j:j+2*HALF+1].sum(axis=0)
                var[j] = np.divide(sums, pooled[j], out=np.full(sums.shape, np.nan), where=pooled[j]>0)
            print("Climatology", key, flush=True)
        out.complete = 1
    temp.replace(target)
    print(target, flush=True)


def anomalies(year):
    days = dates_for_year(year)
    path = path_for("temperature_budget_anomaly", year)
    if check_complete(path, days.values):
        print("Validated existing anomalies", path, flush=True)
        return
    doy = calendar_days(days)
    base = path_for("temperature_budget_climatology")
    if not check_complete(base, doy, "dayofyear"):
        raise FileNotFoundError(base)
    annual = path_for("temperature_budget", year)
    if not check_complete(annual, dates_for_year(year, HALF).values):
        raise FileNotFoundError(annual)
    annual_store = xr.backends.NetCDF4DataStore(nc.Dataset(annual, diskless=True))
    with xr.open_dataset(annual_store) as raw, xr.open_dataset(base) as clim:
        daily = raw.sel(time=days)
        np.testing.assert_array_equal(daily.lat, clim.lat)
        np.testing.assert_array_equal(daily.lon, clim.lon)
        ds = xr.Dataset(coords=daily.coords)
        if "time_bounds" in daily:
            ds["time_bounds"] = daily["time_bounds"].load()
            units = raw.time.encoding["units"]
            ds.time.encoding.update(units=units, calendar="gregorian")
            ds.time_bounds.encoding.update(units=units, calendar="gregorian")
        for key in TERMS:
            data = daily[key].values - clim[key].values
            ds[key] = xr.DataArray(data, dims=daily[key].dims, attrs=field_attrs(key, anomaly=True))
        for key in ("valid_intervals", "terrain_intervals"):
            ds[key] = daily[key].load()
        ds.attrs.update(baseline_years=f"{YEARS[0]}–{YEARS[-1]}", climatology=clim.climatology)
        error = float(np.nanmax(np.abs(budget_error({key: ds[key].values for key in CLOSURE}))))
        if error > 5e-5:
            raise ValueError(f"{year} anomaly closure error: {error}")
        ds.attrs["closure_max_abs_K_day"] = error
        save(ds, path)


def figure4_events():
    """Take the event table from the existing figure's selection entry point."""
    import S17_peak_lwa_budget as figure4
    cfg = yaml.safe_load((CONFIG/"AGUA_analysis_NH_peak_t2m.yaml").read_text())
    ridge_cfg = yaml.safe_load((CONFIG/CFG["events"]["ridge_config"]).read_text())
    scope = ridge_cfg["output"]["directory"]
    ridge = Path(ridge_cfg["output"]["root"])/scope
    nh_scope = scope.replace("JRA3Q_", "JRA3Q_NH_", 1)
    original_output = Path(cfg["input"]["scratch_root"])/"AGUA_analysis"/nh_scope
    selected = []

    def capture_selection(events, budget, half_width):
        selected.append(events.copy())
        return events.reset_index().assign(lag=0)

    # The original function performs ranking and joins ridge end dates before
    # calling the LWA extraction and plotting functions.
    with patch.object(figure4, "extract_fixed_peak_box_budget", capture_selection), \
            patch.object(figure4, "draw_heating_comparison"):
        figure4.plot_temperature_extremes(cfg, original_output, FIGURES, ridge, scope,
                                         end_aligned=True, half_width=CFG["events"]["half_width_degrees"])
    events = selected[0]
    assert len(events) == 200 and events.index.is_unique
    events["group"] = np.repeat(["coldest", "hottest"], [100, 100])
    assert events.score.iloc[:100].max() < events.score.iloc[100:].min()
    t2m = yaml.safe_load((CONFIG/cfg["input"]["t2m_source_config"]).read_text())["input"]["t2m_anomaly"]
    return events, t2m


def event_products():
    require_years("temperature_budget_anomaly", 0)
    events, t2m_path = figure4_events()
    lags = np.arange(CFG["events"]["lags"][0], CFG["events"]["lags"][1]+1)
    window = np.asarray(events.end.values[:, None] + pd.to_timedelta(lags, unit="D").values[None, :])
    sample = pd.DataFrame({"date": window.ravel(), "event": np.repeat(np.arange(len(events)), len(lags)),
                           "lag_index": np.tile(np.arange(len(lags)), len(events))})
    available = pd.DatetimeIndex(np.concatenate([dates_for_year(y).values for y in YEARS]))
    outside = sample.loc[~sample.date.isin(available)]
    if len(outside):
        raise ValueError(f"{len(outside)} Figure 4 event-days outside Apr–Oct: {outside}")
    width = CFG["events"]["half_width_degrees"]
    with xr.open_dataset(path_for("temperature_budget_anomaly", YEARS[0])) as ds:
        lat, lon = ds.lat.values, ds.lon.values
    boxes = []
    for ev in events.itertuples():
        dy = lat-ev.peak_core_centroid_lat
        dx = (lon-ev.peak_core_centroid_lon+180) % 360 - 180
        iy = np.flatnonzero((dy >= -width) & (dy < width))
        ix = np.flatnonzero((dx >= -width) & (dx < width))
        assert len(ix) and len(iy)
        ij = np.ix_(iy, ix)
        points = np.stack(np.meshgrid(lat[iy], lon[ix], indexing="ij"), axis=-1)
        weights = np.broadcast_to(np.cos(np.deg2rad(lat[iy]))[:, None], points.shape[:2])
        boxes.append((ij, points, weights))
    names = (*TERMS, "T2M", "T2M_full_box", "valid_area_fraction", "valid_grid_cells")
    data = {key: np.full(window.shape, np.nan) for key in names}
    with xr.open_dataset(t2m_path) as source:
        t2m = source.t2m_anomaly.sortby("lat").transpose("time", "lat", "lon")
        lat2, lon2 = t2m.lat.values, t2m.lon.values
        np.testing.assert_array_equal(lon2, np.arange(0, 360, 1.25))
        t2m_dates = pd.DatetimeIndex(t2m.time.values)
        chunk = t2m.encoding["chunksizes"][t2m.get_axis_num("time")]
        block = -1
        for year, rows in sample.groupby(sample.date.dt.year):
            with xr.open_dataset(path_for("temperature_budget_anomaly", year)) as annual:
                for day, samples in rows.groupby("date"):
                    fields = annual[list(TERMS)].sel(time=day).load()
                    index = t2m_dates.get_loc(day)
                    if index//chunk != block:
                        block = index//chunk
                        start = block*chunk
                        t2m_grids = t2m.isel(time=slice(start, start+chunk)).values
                    full = t2m_grids[index % chunk]
                    interp = RegularGridInterpolator((lat2, np.r_[lon2, 360.]),
                                                     np.column_stack((full, full[:, 0])))
                    for row in samples.itertuples():
                        ij, points, weights = boxes[row.event]
                        slot = row.event, row.lag_index
                        valid = np.isfinite(fields.T.values[ij])
                        t2 = interp(points)
                        data["valid_area_fraction"][slot] = weights[valid].sum()/weights.sum()
                        data["valid_grid_cells"][slot] = valid.sum()
                        finite = np.isfinite(t2)
                        if finite.any():
                            data["T2M_full_box"][slot] = np.average(t2[finite], weights=weights[finite])
                        common = valid & finite
                        if common.any():
                            data["T2M"][slot] = np.average(t2[common], weights=weights[common])
                        if valid.any():
                            for key in TERMS:
                                val = fields[key].values[ij]
                                np.testing.assert_array_equal(np.isfinite(val), valid)
                                data[key][slot] = np.average(val[valid], weights=weights[valid])
            print("Event extraction", year, flush=True)
    day_count = np.isfinite(data["T"]).sum()
    if day_count == 0:
        raise ValueError("No Figure 4 event-days have valid budget values")
    coords = {"event": events.index.values, "lag": lags, "group": ("event", events.group.values)}
    out = xr.Dataset({key: (("event", "lag"), value) for key, value in data.items()}, coords=coords)
    out["date"] = (("event", "lag"), window)
    for key in ("peak_date", "end", "peak_core_centroid_lat", "peak_core_centroid_lon", "score"):
        out[key] = ("event", events[key].values)
    out.lag.attrs.update(units="day", long_name="Days from the final tracked ridge day")
    out.score.attrs.update(units="K", long_name="Existing Figure 4 peak-day T2m ranking score")
    out.T2M.attrs.update(units="K", long_name="Existing T2m anomaly over valid budget cells")
    out.T2M_full_box.attrs.update(units="K", long_name="Existing T2m anomaly over the full box")
    out.valid_area_fraction.attrs.update(units="1", long_name="Fraction of cosine-weighted box with valid budget")
    for key in TERMS:
        out[key].attrs.update(field_attrs(key, anomaly=True))
    out.attrs.update(spatial_weighting=f"Cosine latitude, fixed ±{width} degree peak-day box",
                     event_selection="Existing S17 Figure 4 ranking and catalog, two cohorts of 100")
    to_average = [key for key in names if key != "valid_grid_cells"]
    composite = out[to_average].groupby("group").mean(dim="event", skipna=True, keep_attrs=True)
    for key in ("T", "T2M", "T2M_full_box"):
        composite[f"{key}_event_count"] = out[key].notnull().groupby("group").sum(dim="event")
    if np.any(composite.T_event_count.values == 0):
        raise ValueError("At least one group and lag has zero valid budget events")
    residual_error = float(np.nanmax(np.abs(budget_error({key: composite[key].values for key in CLOSURE}))))
    if residual_error > 5e-5:
        raise ValueError(f"Composite closure error: {residual_error}")
    comparison = {}
    for group in ("coldest", "hottest"):
        sub = composite.sel(group=group)
        x, y = sub.T.values, sub.T2M.values
        common = np.isfinite(x) & np.isfinite(y)
        comparison[group] = {"event_count_range": [int(sub.T_event_count.min()), int(sub.T_event_count.max())],
                             "valid_area_fraction_range": [float(sub.valid_area_fraction.min()),
                                                           float(sub.valid_area_fraction.max())],
                             "composite_temperature_vs_T2m_correlation": float(np.corrcoef(x[common], y[common])[0, 1]),
                             "composite_temperature_vs_T2m_rmse_K": float(np.sqrt(np.mean((x[common]-y[common])**2)))}
    save(out, path_for("ridge_temperature_budget_event_series"))
    save(composite, path_for("ridge_temperature_budget_composite"))
    atomic_json(SCRATCH/"composite_validation.json",
                {"groups": comparison, "valid_event_days": int(day_count), "total_event_days": int(window.size),
                 "closure_max_abs_K_day": residual_error})
    return composite


def plot_budget_lines(ax, sample, intervals=None):
    for key, (label, color, ls) in STYLE.items():
        if intervals is not None:
            ax.fill_between(sample.lag, intervals[key].sel(bound="lower"),
                            intervals[key].sel(bound="upper"), color=color, alpha=.18, linewidth=0)
        ax.plot(sample.lag, sample[key], color=color, ls=ls, lw=LINE_WIDTH, label=label)


def draw(composite, dest=FIGURES, *, groups=(("coldest", 100), ("hottest", 100)),
         figure_stem=FIGURE_STEM, formats=("png", "pdf"), intervals=None, event_label="ridge"):
    dest.mkdir(parents=True, exist_ok=True)
    event_plural = "ridges" if event_label == "ridge" else f"{event_label} events"
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharex=True, sharey=True, layout="constrained")
    for i, (ax, (group, count)) in enumerate(zip(axes, groups)):
        sample = composite.sel(group=group)
        plot_budget_lines(ax, sample, None if intervals is None else intervals.sel(group=group))
        ax.axhline(0, color=".62", lw=.7)
        ax.axvline(0, color=".45", lw=.8, ls=":")
        ax.grid(axis="y", alpha=.2)
        ax.set(xticks=sample.lag, xlabel=f"Days from {event_label} end",
               title=f"({chr(97+i)}) {group.capitalize()} {event_plural} (N = {count:,})")
    axes[0].set_ylabel("Temperature tendency anomaly (K day⁻¹)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False,
               title=INTERVAL_LABEL if intervals is not None else None)
    for suffix in formats:
        target = dest/f"{figure_stem}.{suffix}"
        temp = dest/f".{figure_stem}.tmp.{suffix}"
        fig.savefig(temp, dpi=DPI)
        temp.replace(target)
    plt.close(fig)


def summarize_production():
    annual = [json.loads(path_for("temperature_budget", y).with_suffix(".json").read_text()) for y in YEARS]
    moments = {key: np.sum([year["nh_weighted_moments"][key] for year in annual], axis=0)
               for key in annual[0]["nh_weighted_moments"]}
    stats = {key: {"mean": float(first/weight), "rms": float(np.sqrt(second/weight))}
             for key, (weight, first, second) in moments.items()}
    count = {key: sum(year["cell_days"][key] for year in annual) for key in annual[0]["cell_days"]}
    missing_grid = {key: sum(year["source_missing_grid_values"][key] for year in annual)
                    for key in annual[0]["source_missing_grid_values"]}
    comp = json.loads((SCRATCH/"composite_validation.json").read_text())
    anomaly_jobs = {}
    for year in YEARS:
        with xr.open_dataset(path_for("temperature_budget_anomaly", year)) as ds:
            anomaly_jobs[str(year)] = ds.pbs_job_id
    with xr.open_dataset(path_for("temperature_budget_climatology")) as ds:
        climate_job = ds.pbs_job_id
    report = {"year_range": [YEARS[0], YEARS[-1]], "completed_annual_files": len(annual),
              "completed_annual_pbs_jobs": {str(y): a["pbs_job_id"] for y, a in zip(YEARS, annual)},
              "completed_anomaly_pbs_jobs": anomaly_jobs, "completed_climatology_pbs_job": climate_job,
              "completed_figure_pbs_job": os.environ.get("PBS_JOBID", "interactive"),
              "cell_day_counts_including_padding": count, "source_missing_grid_values": missing_grid,
              "source_file_envelope_bytes": sum(a["source_file_bytes"] for a in annual),
              "annual_budget_file_bytes": sum(a["output_file_bytes"] for a in annual),
              "area_weighted_NH_daily_budget_K_day": stats, "composite_validation": comp}
    atomic_json(SCRATCH/"production_validation.json", report)
    print("Production validation", json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate-pilot", "diagnose-pilot", "inventory", "climatology", "anomaly", "events", "selection-check"))
    parser.add_argument("--year", type=int)
    args = parser.parse_args()
    if args.stage == "validate-pilot":
        describe_pilot()
    elif args.stage == "diagnose-pilot":
        diagnose_pilot()
    elif args.stage == "inventory":
        inventory()
    elif args.stage == "climatology":
        climatology()
    elif args.stage == "anomaly":
        anomalies(args.year)
    elif args.stage == "selection-check":
        events, _ = figure4_events()
        print(events.groupby("group")[["peak_date", "end"]].agg(["min", "max"]), flush=True)
        lags = CFG["events"]["lags"]
        dates = pd.DatetimeIndex(np.concatenate([dates_for_year(y).values for y in YEARS]))
        windows = [pd.date_range(ev.end + pd.Timedelta(days=lags[0]),
                                 ev.end + pd.Timedelta(days=lags[1])) for ev in events.itertuples()]
        assert all(window.isin(dates).all() for window in windows)
        print("Event-day windows", min(w[0] for w in windows), max(w[-1] for w in windows), flush=True)
        print(events.index.to_list(), flush=True)
    else:
        composite_path = path_for("ridge_temperature_budget_composite")
        event_path = path_for("ridge_temperature_budget_event_series")
        if composite_path.is_file() and event_path.is_file() and (SCRATCH/"composite_validation.json").is_file():
            with xr.open_dataset(event_path) as events, xr.open_dataset(composite_path) as ds:
                assert events.complete == ds.complete == 1
                assert events.sizes["event"] == 200 and ds.sizes == {"group": 2, "lag": 13}
                np.testing.assert_array_equal(ds.lag, np.arange(-5, 8))
                composite = ds.load()
            print("Validated existing event and composite files", flush=True)
        else:
            composite = event_products()
        if not all((FIGURES/f"{FIGURE_STEM}.{ext}").is_file() for ext in ("pdf", "png")):
            draw(composite)
        summarize_production()


if __name__ == "__main__":
    main()
