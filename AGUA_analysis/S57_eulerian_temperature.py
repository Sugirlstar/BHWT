"""Six-hour Eulerian temperature terms on the GDEX N240 Gaussian grid."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
from time import perf_counter

import netCDF4 as nc
from numba import njit
import numpy as np
import pandas as pd
import xarray as xr
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/variations"
CFG = yaml.safe_load((CONFIG / "AGUA_analysis_eulerian_temperature.yaml").read_text())
SOURCE = yaml.safe_load((ROOT / "config/datasets" / CFG["dataset"]).read_text())
TERMS = {
    "T": "Mass-weighted lower-tropospheric temperature",
    "TEND": "Local temperature tendency",
    "HADV": "Horizontal temperature advection",
    "VERT": "Vertical temperature advection plus adiabatic heating",
    "SW": "Shortwave radiative heating",
    "LW": "Longwave radiative heating",
    "RAD": "Net atmospheric radiative heating",
    "VD": "Vertical diffusion heating",
    "CONV": "Convective heating",
    "LS": "Large-scale condensation heating",
    "OTHER_DIAB": "Sum of vertical diffusion, convection and large-scale condensation heating",
    "RES": "Residual of the Eulerian temperature budget",
}
HEATING = ("SW", "LW", "VD", "CONV", "LS")
FORECAST = SOURCE["forecast_midpoint_variables"]
OUTPUT = CFG["output"]
SCOPE = OUTPUT["directory"]
SCRATCH = Path(OUTPUT["scratch_root"]) / "AGUA_analysis" / SCOPE
PILOT = Path(OUTPUT["scratch_root"]) / "test/AGUA_analysis" / SCOPE
FIGURES = ROOT / OUTPUT["figure_directory"]
HALF = CFG["climatology"]["half_window_days"]
PRESSURE = np.asarray(CFG["pressure_hpa"], dtype="float64") * 100
P_PAD = np.r_[CFG["upper_derivative_padding_hpa"] * 100, PRESSURE]
DT = CFG["calculation_frequency_hours"]
SECONDS = 86400
LAT = None
LON = None
TIME_ORIGIN = pd.Timestamp("1900-01-01")
METHOD = (
    "Pressure-coordinate Eulerian budget; N240 Gaussian expanded by GDEX; "
    "analysis endpoint temperature differences; Simpson advection with +3 h forecast midpoint; "
    "0–6 h forecast heating, hybrid pressure from forecast surface pressure at +3 h, "
    "log-pressure interpolation; fixed 800–975 hPa trapezoidal mass integral; "
    "complete four intervals and common full-layer mask; UTC dates mark interval start."
)
CLOSURE = ("TEND", "HADV", "VERT", "RAD", "OTHER_DIAB", "RES")


def dates_for_year(year, padding=0):
    start, end = [pd.Timestamp(f"{year}-{d}") for d in CFG["daily_period"]]
    delta = pd.Timedelta(days=padding)
    return pd.date_range(start-delta, end+delta)


def path_for(prefix, year=None, root=SCRATCH):
    year_suffix = f"_{year}" if year is not None else ""
    return root / f"{prefix}_{SCOPE}{year_suffix}.nc"


def atomic_json(path, data):
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def field_attrs(name, anomaly=False):
    return {"long_name": TERMS[name] + (" anomaly" if anomaly else ""),
            "units": "K" if name == "T" else "K day-1"}


def check_complete(path, times, coordinate="time"):
    if not path.is_file():
        return False
    with xr.open_dataset(path) as ds:
        if ds.attrs.get("complete") != 1 or set(TERMS) - set(ds):
            raise ValueError(f"Invalid output: {path}")
        np.testing.assert_array_equal(ds[coordinate].values, np.asarray(times))
    return True


class Archive:
    def __init__(self, pressure_levels=None, temperature_levels=None, *, hemisphere="NH", **variables):
        self.pressure_levels = PRESSURE if pressure_levels is None else np.asarray(pressure_levels)
        self.temperature_levels = P_PAD if temperature_levels is None else np.asarray(temperature_levels)
        self.pressure_read = {}
        self.variables = {**SOURCE["variables"], **variables}
        self.active = {}
        self.hybrid = None
        self.file_bytes = {}
        self.absent = {name: 0 for name in self.variables}
        self.source_missing = self.absent.copy()
        self.hemisphere = hemisphere

    def latitude_slice(self, count):
        return slice(480-count, 480) if self.hemisphere == "SH" else slice(0, count)

    def latitudes(self, field, count):
        lat = field[self.latitude_slice(count)]
        return lat[::-1] if self.hemisphere == "SH" else lat

    def __enter__(self):
        self.stack = ExitStack()
        self.stack.__enter__()
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def read(self, name, date, latitude_count=241):
        global LAT, LON
        group, name_nc, unit = self.variables[name]
        date_id = int(date.strftime("%Y%m%d%H"))
        bounds = self.active.get(name)
        if bounds is None or not bounds[0] <= date_id <= bounds[1]:
            if bounds is not None:
                bounds[2].close()
                del self.active[name]
            for path in sorted((Path(SOURCE["root"])/group/date.strftime("%Y%m")).glob(
                    f"jra3q.{group}.*.{name_nc}.*.nc")):
                first, last = map(int, re.search(r"(\d{10})_(\d{10})\.nc$", path.name).groups())
                if first <= date_id <= last:
                    ds = nc.Dataset(path)
                    self.stack.callback(lambda handle=ds: handle.isopen() and handle.close())
                    var = ds[name_nc]
                    expected_step = "6-hour average" if name in (*HEATING, "ADHR") else (
                        "1-hour instantaneous" if name == "PS_FC" else "3-hour instantaneous" if group == "fcst_p" else "6-hour")
                    if var.units != unit or var.time_step != expected_step:
                        raise ValueError(f"Unexpected units or time step: {path}")
                    lat = ds["lat"][:].data
                    lon = ds["lon"][:].data
                    if LAT is None:
                        LAT, LON = self.latitudes(lat, 240).astype("float64"), lon.astype("float64")
                    np.testing.assert_array_equal(self.latitudes(lat, 240), LAT)
                    np.testing.assert_array_equal(lon, LON)
                    assert lat[239] > 0 > lat[240] and len(lon) == 960
                    if name in (*HEATING, "ADHR"):
                        a = ds["a_hybrid_level"][:].data
                        b = ds["b_hybrid_level"][:].data
                        # Select all lower levels that could bracket the highest target altitude at surface pressure <= 1100 hPa.
                        levels = np.flatnonzero(a + b*110000 >= self.pressure_levels[0])[-1] + 2
                        coeffs = np.array([a[:levels], b[:levels]])
                        if self.hybrid is None:
                            self.hybrid = coeffs
                        np.testing.assert_array_equal(self.hybrid, coeffs)
                        vertical = slice(0, levels)
                        dims = ("time", "hybrid_level", "lat", "lon")
                    elif name in ("PS", "PS_FC"):
                        vertical = None
                        dims = ("time", "lat", "lon")
                    else:
                        pressure = ds["pressure_level"]
                        assert pressure.units == "hPa"
                        wanted = self.temperature_levels if name == "T" else self.pressure_levels
                        idx = np.searchsorted(pressure[:], wanted/100)
                        np.testing.assert_array_equal(pressure[idx]*100, wanted)
                        vertical = slice(idx[0], idx[-1]+1)
                        self.pressure_read[name] = pressure[vertical].data * 100
                        dims = ("time", "pressure_level", "lat", "lon")
                    assert var.dimensions == dims
                    coord = ds["time"]
                    assert coord.units == "hours since 1900-01-01 00:00:00"
                    stamp = coord[:].data
                    assert np.all(np.diff(stamp) > 0)
                    np.testing.assert_array_equal(
                        (TIME_ORIGIN + pd.to_timedelta(stamp, unit="h")).strftime("%Y%m%d%H").astype("int64"),
                        ds["utc_date_int"][:])
                    self.file_bytes[str(path)] = path.stat().st_size
                    bounds = first, last, ds, var, stamp, vertical
                    self.active[name] = bounds
                    break
            else:
                raise FileNotFoundError(f"No {name} file for {date} in {group}")
        _, _, _, var, stamp, vertical = bounds
        index = np.searchsorted(stamp, (date-TIME_ORIGIN)/pd.Timedelta(hours=1))
        if index == len(stamp) or TIME_ORIGIN + pd.Timedelta(hours=int(stamp[index])) != date:
            self.absent[name] += 1
            shape = (latitude_count, len(LON)) if vertical is None else (
                vertical.stop-vertical.start, latitude_count, len(LON))
            return np.full(shape, np.nan, dtype="float32")
        rows = self.latitude_slice(latitude_count)
        data = var[index, rows] if vertical is None else var[index, vertical, rows]
        if self.hemisphere == "SH":
            data = data[..., ::-1, :]
        array = np.ma.filled(data.astype("float32"), np.nan)
        self.source_missing[name] += int(np.count_nonzero(~np.isfinite(array)))
        return array


def derivatives(temperature, lat, lon):
    lat_radians, lon_radians = np.deg2rad(lat), np.deg2rad(lon)
    dx = (np.roll(temperature, -1, axis=-1) - np.roll(temperature, 1, axis=-1))
    dx /= (2*(lon_radians[1]-lon_radians[0]) * CFG["earth_radius_m"]
           * np.cos(lat_radians)[None, :, None]).astype("float32")
    dy = np.gradient(temperature, lat_radians, axis=-2, edge_order=2) / CFG["earth_radius_m"]
    return dx, dy


def vertical_gradient(temperature):
    # P_PAD contains 775 hPa for the upper stencil. At 975 hPa, all stencil
    # pressures are in the layer to avoid an artificial 1000-hPa terrain cutoff.
    return np.gradient(temperature, P_PAD, axis=0, edge_order=2)[1:]


def analysis(archive, date, lat, pressure_key="PS"):
    temp = archive.read("T", date)
    sp = archive.read(pressure_key, date)
    temp = np.where((sp[None] >= P_PAD[:, None, None]), temp, np.nan)
    dx, dy = derivatives(temp[1:], lat, LON)
    u = archive.read("U", date)
    v = archive.read("V", date)
    omega = archive.read("OMEGA", date)
    temp_nh = temp[1:, :240]
    hadv = -(u[:, :240]*dx[:, :240] + v[:, :240]*dy[:, :240])
    dtdp = vertical_gradient(temp)[:, :240]
    adiabatic = (CFG["gas_constant"]/CFG["specific_heat"])*temp_nh/PRESSURE[:, None, None]
    vert = -omega[:, :240]*(dtdp-adiabatic)
    return temp_nh, hadv, vert, sp[:240]


@njit
def interp_heating(values, ps, a, b, target, minimum_surface_pressure=97500):
    """Linearly interpolate in log-pressure between above-ground model centers."""
    nvar, _, ny, nx = values.shape
    out = np.full((nvar, len(target), ny, nx), np.nan, np.float32)
    for j in range(ny):
        for i in range(nx):
            sp = ps[j, i]
            if not minimum_surface_pressure <= sp <= 110000:
                continue
            k = 0
            for m in range(len(target)-1, -1, -1):
                p = target[m]
                while k+1 < len(a) and a[k+1]+b[k+1]*sp > p:
                    k += 1
                if k+1 == len(a):
                    break
                p0, p1 = a[k]+b[k]*sp, a[k+1]+b[k+1]*sp
                if p0 > sp or p > p0 or p1 > p:
                    continue
                w = np.log(p/p0)/np.log(p1/p0)
                for l in range(nvar):
                    out[l, m, j, i] = (1-w)*values[l, k, j, i]+w*values[l, k+1, j, i]
    return out


def mass_mean(field):
    return np.trapz(field, PRESSURE, axis=0)/(PRESSURE[-1]-PRESSURE[0])


def budget_error(fields):
    return fields["TEND"] - sum(fields[key] for key in CLOSURE[1:])


def write_day_file(output, days, pilot, *, hemisphere="NH"):
    output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    temp = output.with_suffix(".tmp.nc")
    dt = pd.Timedelta(hours=DT)
    with (Archive(hemisphere=hemisphere) as archive, Archive(hemisphere=hemisphere, **FORECAST) as forecast,
          nc.Dataset(temp, "w") as out):
        # Read coordinates from the first analysis, including a one-row equatorial halo.
        archive.read("T", days[0])
        lat = archive.latitudes(archive.active["T"][2]["lat"], 241).data.astype("float64")
        for dim, vals, units in [
                ("time", (days-TIME_ORIGIN).days, "days since 1900-01-01 00:00:00"),
                ("lat", LAT, "degrees_north"), ("lon", LON, "degrees_east")]:
            out.createDimension(dim, len(vals))
            axis = out.createVariable(dim, "f8", (dim,))
            axis[:] = vals
            axis.units = units
        out["time"].calendar = "gregorian"
        out.createDimension("bounds", 2)
        time_bounds = out.createVariable("time_bounds", "f8", ("time", "bounds"))
        time_bounds[:] = np.column_stack(((days-TIME_ORIGIN).days, (days-TIME_ORIGIN).days+1))
        out["time"].bounds = "time_bounds"
        out["lat"].standard_name = "latitude"
        out["lon"].standard_name = "longitude"
        out.Conventions = "CF-1.10"
        out.pbs_job_id = os.environ.get("PBS_JOBID", "interactive")
        out.method = METHOD
        out.source = SOURCE["reference"]
        out.pressure_layer_hpa = "800–975"
        dims = ("time", "lat", "lon")
        kwargs = dict(zlib=True, complevel=2, chunksizes=(1, 30, 240))
        for key in TERMS:
            out.createVariable(key, "f4", dims, fill_value=np.nan, **kwargs).setncatts(field_attrs(key))
        out.createVariable("valid_intervals", "u1", dims, fill_value=False, **kwargs).setncatts(
            {"long_name": "Count of valid six-hour intervals; daily values require four", "units": "1"})
        out.createVariable("terrain_intervals", "u1", dims, fill_value=False, **kwargs).setncatts(
            {"long_name": "Count of intervals with endpoint or midpoint surface pressure below 975 hPa", "units": "1"})
        records = []
        weights = np.cos(np.deg2rad(LAT))[:, None]
        weighted_terms = {key: np.zeros(3) for key in (*CLOSURE, "RESOLVED_SUM")}
        previous = analysis(archive, days[0], lat)
        hours = range(0, 24, DT)
        for day_i, day in enumerate(days):
            if day_i and day-days[day_i-1] != pd.Timedelta(days=1):
                previous = analysis(archive, day, lat)
            total = np.zeros((9, 240, 960), dtype="float64")
            valid_count = np.zeros((240, 960), dtype="uint8")
            terrain_count = valid_count.copy()
            if pilot:
                half_hour_sample = []
            for hour in hours:
                stamp = day + pd.Timedelta(hours=hour)
                following = analysis(archive, stamp+dt, lat)
                _, hmid, vmid, midpoint_ps = analysis(forecast, stamp+dt/2, lat, "PS_FC")
                rates = np.stack([archive.read(key, stamp)[:, :240] for key in HEATING])
                a, b = archive.hybrid
                heat = interp_heating(rates, midpoint_ps, a, b, PRESSURE)
                del rates
                t0, h0, v0, sp0 = previous
                t1, h1, v1, sp1 = following
                values = np.stack([
                    mass_mean((t1+t0)/2), mass_mean(t1-t0)*(24/DT),
                    mass_mean((h0+4*hmid+h1)/6)*SECONDS, mass_mean((v0+4*vmid+v1)/6)*SECONDS,
                    *(mass_mean(rate)*SECONDS for rate in heat)])
                high_terrain = np.minimum(np.minimum(sp0, sp1), midpoint_ps) < PRESSURE[-1]
                good = np.isfinite(values).all(axis=0) & ~high_terrain
                total += np.where(good, values, 0)
                valid_count += good
                terrain_count += high_terrain
                previous = following
                if pilot:
                    half_hour_sample.append(float(np.nanmean(values[4])))
            daily = np.where(valid_count == len(hours), total/len(hours), np.nan)
            fields = dict(zip(("T", "TEND", "HADV", "VERT", *HEATING), daily))
            fields["RAD"] = fields["SW"]+fields["LW"]
            fields["OTHER_DIAB"] = fields["VD"]+fields["CONV"]+fields["LS"]
            resolved = sum(fields[key] for key in CLOSURE[1:-1])
            fields["RES"] = fields["TEND"]-resolved
            for key, values in [*((key, fields[key]) for key in CLOSURE), ("RESOLVED_SUM", resolved)]:
                area = np.where(np.isfinite(values), weights, 0)
                values = np.nan_to_num(values, nan=0)
                weighted_terms[key] += [area.sum(), (area*values).sum(), (area*values**2).sum()]
            for key in TERMS:
                out[key][day_i] = fields[key]
            out["valid_intervals"][day_i] = valid_count
            out["terrain_intervals"][day_i] = terrain_count
            if pilot:
                print(day, "NH mean SW by forecast start UTC", half_hour_sample, flush=True)
            if pilot or day_i % 14 == 0:
                print(day.date(), "full-layer cells", int((valid_count==4).sum()),
                      "terrain cells", int((terrain_count>0).sum()), flush=True)
            records.append([int((valid_count==4).sum()), int((terrain_count>0).sum()),
                            int(((valid_count<4) & (terrain_count==0)).sum())])
        if not np.all(np.asarray(records)[:, 0] > 0):
            raise ValueError(f"At least one day has no {hemisphere} budget coverage")
        absent = {**archive.absent, **{f"midpoint_{key}": forecast.absent[key]
                                     for key in (*FORECAST, "PS_FC")}}
        if any(absent.values()):
            raise ValueError(f"Missing source timestamps: {absent}")
        out.complete = 1
    summary = {"pbs_job_id": os.environ.get("PBS_JOBID", "interactive"),
               "days": [str(days[0].date()), str(days[-1].date())],
               "cells_per_day": 240*960,
               "min_daily_valid_cells": min(r[0] for r in records),
               "max_daily_valid_cells": max(r[0] for r in records),
               "cell_days": dict(zip(("valid", "terrain", "other_invalid"),
                                     np.sum(records, axis=0).astype(int).tolist())),
               "source_missing_grid_values": {
                   **archive.source_missing, **{f"midpoint_{key}": forecast.source_missing[key]
                                                for key in (*FORECAST, "PS_FC")}},
               f"{hemisphere.lower()}_weighted_moments": dict(zip(weighted_terms,
                                                                 [v.tolist() for v in weighted_terms.values()])),
               "missing_source_timestamps": absent,
               "source_file_bytes": sum({**archive.file_bytes, **forecast.file_bytes}.values()),
               "output_file_bytes": temp.stat().st_size,
               "seconds": perf_counter()-start}
    atomic_json(output.with_suffix(".json"), summary)
    temp.replace(output)
    print(output, summary, flush=True)


def analytic_checks():
    lam = np.arange(960)*.375
    phi = np.arange(90, -1, -.375)[1:]
    t = np.broadcast_to(np.sin(np.deg2rad(lam)), (1, len(phi), len(lam)))
    dx, dy = derivatives(t, phi, lam)
    expected = np.cos(np.deg2rad(lam))[None, None, :]/(
        CFG["earth_radius_m"]*np.cos(np.deg2rad(phi))[None, :, None])
    np.testing.assert_allclose(dx, expected, rtol=1e-5, atol=1e-17)
    np.testing.assert_allclose(dy, 0, atol=1e-16)
    np.testing.assert_allclose(vertical_gradient((280+(P_PAD/1e5)**2)[:, None, None])[:, 0, 0],
                               2*PRESSURE/1e10, atol=1e-14)
    np.testing.assert_allclose(mass_mean(PRESSURE[:, None, None]),
                               (PRESSURE[0]+PRESSURE[-1])/2)
    a = np.zeros(3)
    b = np.array([.998, .90, .75])
    ps = np.array([[100000., 97000.]])
    values = np.broadcast_to(np.log(100000*b)[None, :, None, None], (1, 3, 1, 2)).copy()
    test = interp_heating(values, ps, a, b, PRESSURE)
    np.testing.assert_allclose(test[0, :, 0, 0], np.log(PRESSURE), rtol=1e-7)
    assert not np.isfinite(test[0, :, 0, 1]).any()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", nargs="?", type=int)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.pilot:
        analytic_checks()
        days = pd.date_range(CFG["pilot"]["start"], CFG["pilot"]["end"])
        target = path_for("temperature_budget_pilot_simpson", root=PILOT)
    else:
        if args.year not in range(CFG["years"][0], CFG["years"][1]+1):
            parser.error("provide a production year or --pilot")
        days = dates_for_year(args.year, HALF)
        target = path_for("temperature_budget", args.year)
    if check_complete(target, days.values):
        print("Validated existing output", target, flush=True)
    else:
        write_day_file(target, days, args.pilot)


if __name__ == "__main__":
    main()
