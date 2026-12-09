"""Compute the global daily T2m anomaly using the project climatology convention."""
import os
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"

import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml


HERE = Path(__file__).resolve().parent
CONFIG = HERE.parent / "config/variations/Heatwave_t2m_preprocessing_global_daily_AS_1980_2025.yaml"


def calendar_days(time):
    dates = pd.DatetimeIndex(time)
    doy = dates.dayofyear.to_numpy().copy()
    doy[(dates.month == 2) & (dates.day == 29)] = 59
    doy[dates.is_leap_year & (dates.month > 2)] -= 1
    return doy


def init_worker(temperature, doy, half_window):
    global TEMPERATURE, DOY, HALF_WINDOW
    TEMPERATURE, DOY, HALF_WINDOW = temperature, doy, half_window


def mean_for_day(day):
    window = (np.arange(day - HALF_WINDOW, day + HALF_WINDOW + 1) - 1) % 365 + 1
    return np.nanmean(TEMPERATURE[np.isin(DOY, window)], axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    outdir = Path(cfg["output"]["data_root"]) / cfg["output"]["directory"]
    clim_cfg = cfg["climatology"]
    if clim_cfg["leap_day"] != "feb28":
        raise ValueError("The project convention maps leap day to Feb 28")

    with xr.open_dataset(outdir / cfg["output"]["daily_t2m_file"]) as source:
        daily = source.t2m.sortby("lat").load()
    expected = pd.date_range(cfg["time"]["start"], cfg["time"]["end"]).values
    np.testing.assert_array_equal(daily.time.values, expected)
    baseline = daily.sel(time=slice(clim_cfg["baseline_start"], clim_cfg["baseline_end"]))
    baseline_c = baseline.astype("float32") - np.float32(273.15)
    workers = int(cfg["processing"]["anomaly_workers"])
    with mp.get_context("fork").Pool(
        workers, initializer=init_worker,
        initargs=(baseline_c.values, calendar_days(baseline.time.values),
                  int(clim_cfg["half_window_days"])),
    ) as pool:
        means = pool.map(mean_for_day, range(1, 366))

    climatology = xr.DataArray(
        np.stack(means), dims=("dayofyear", "lat", "lon"),
        coords={"dayofyear": np.arange(1, 366), "lat": daily.lat, "lon": daily.lon},
        name="t2m_climatology",
    )
    doy = xr.DataArray(calendar_days(daily.time.values), dims="time", coords={"time": daily.time})
    anomaly = (daily.astype("float32") - np.float32(273.15) -
               climatology.sel(dayofyear=doy)).drop_vars("dayofyear").rename("t2m_anomaly")
    climatology.attrs.update(units="degC", long_name="15-day circular-window daily T2m climatology")
    anomaly.attrs.update(units="K", long_name="Daily T2m minus calendar-day climatology")
    metadata = {
        "baseline_start": clim_cfg["baseline_start"],
        "baseline_end": clim_cfg["baseline_end"],
        "half_window_days": int(clim_cfg["half_window_days"]),
        "leap_day": "Feb 29 maps to Feb 28; March onward shifts by one in leap years",
        "detrending": "none",
        "source": "JRA-3Q 6-hourly T2m, daily mean of four analyses",
    }
    for field, filename in [
        (climatology, cfg["output"]["t2m_climatology_file"]),
        (anomaly, cfg["output"]["t2m_anomaly_file"]),
    ]:
        result = field.to_dataset()
        result.attrs.update(metadata)
        target = outdir / filename
        temporary = target.with_suffix(".tmp.nc")
        result.to_netcdf(temporary, encoding={field.name: {
            "dtype": "float32", "zlib": True, "complevel": 4
        }})
        temporary.replace(target)
        print(f"Saved {target}", flush=True)


if __name__ == "__main__":
    main()
