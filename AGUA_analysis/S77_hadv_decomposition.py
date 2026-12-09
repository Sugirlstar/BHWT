"""Five-term pressure-coordinate advection anomalies for the Ocean/Land ridge composite."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
from shutil import copyfile

import netCDF4 as nc
import numpy as np
import pandas as pd
import xarray as xr

import S57_eulerian_temperature as base
from S58_eulerian_temperature_products import YEARS, calendar_days, save
from S59_eulerian_temperature_heatwave_fraction import FRACTION, box_indices
from S71_surface_end_temperature_budget import BASE, TAG

ROOT = base.SCRATCH/"HADV_decomposition_ocean_land"
REF = base.path_for(f"{BASE}_event_series_{TAG}")
CLIM = base.path_for("temperature_budget_climatology")
COMPONENTS = ("ubar_dTx", "vbar_dTy", "up_dTbarx", "vp_dTbary", "nonlinear")
BLOCK_DAYS = 25
YEAR_BATCH = 6
HOURS = (0, 3, 6, 9, 12, 15, 18, 21, 24)
WEIGHTS = np.array((1, 4, 2, 4, 2, 4, 2, 4, 1))*(base.SECONDS/24)
# The 9 phase contributions sum to the four Simpson interval means in K/day.
GRID = (240, 960)
SHAPE = (len(HOURS), 4, len(base.PRESSURE), *GRID)
TOLERANCE = 2e-5
METHOD = ("Daily HADV anomaly decomposition on 800–975 hPa, original Simpson phases and common mask; "
          "1980–2025 centred 15-day phase-specific means of wind and temperature gradient; "
          "resolved eddy covariance removed from nonlinear anomaly")


def calendar():
    with xr.open_dataset(REF) as ds:
        dates = pd.DatetimeIndex(np.unique(ds.date.values))
    target = np.unique(calendar_days(dates))
    return [target[i:i+BLOCK_DAYS] for i in range(0, len(target), BLOCK_DAYS)]


def dates_at(year, doy):
    days = base.dates_for_year(year, base.HALF)
    index = pd.Index(calendar_days(days)).get_indexer(doy)
    assert (index >= 0).all()
    return days[index], index


def phase_fields(archive, date, key):
    t = archive.read("T", date)
    lat = archive.latitudes(archive.active["T"][2]["lat"], 241).data.astype("float64")
    ps = archive.read(key, date)
    temperature = np.where(ps[None] >= base.PRESSURE[:, None, None], t, np.nan)
    dx, dy = base.derivatives(temperature, lat, base.LON)
    return np.stack((archive.read("U", date, latitude_count=240), archive.read("V", date, latitude_count=240),
                     dx[:, :240], dy[:, :240]), dtype="float32")


def day_phases(analysis, forecast, days):
    previous_date, previous = None, None
    for day in days:
        for p, hour in enumerate(HOURS):
            stamp = day+pd.Timedelta(hours=hour)
            if hour % 6 == 3:
                field = phase_fields(forecast, stamp, "PS_FC")
            elif stamp == previous_date:
                field = previous
            else:
                field = phase_fields(analysis, stamp, "PS")
            yield day, p, field
            if hour == 24:
                previous_date, previous = stamp, field


def source_archives(stack, hemisphere="NH"):
    return (stack.enter_context(base.Archive(temperature_levels=base.PRESSURE, hemisphere=hemisphere)),
            stack.enter_context(base.Archive(temperature_levels=base.PRESSURE, hemisphere=hemisphere, **base.FORECAST)))


def partial(block, batch, *, target=None, root=ROOT, reuse=()):
    if target is None:
        target = calendar()[block]
    doy = np.arange(target[0]-base.HALF, target[-1]+base.HALF+1)
    folder = root/f"partial_{block:02d}_{batch:02d}"
    if folder.is_dir():
        return
    batch_years = list(YEARS)[batch*YEAR_BATCH:(batch+1)*YEAR_BATCH]
    sums = np.zeros((len(doy), *SHAPE), dtype="float32")
    counts = np.zeros((len(doy), *GRID), dtype="uint16")
    have = np.zeros(len(doy), dtype=bool)
    for cached_block in reuse:
        cached_target = calendar()[cached_block]
        cached_start = cached_target[0]-base.HALF
        take = (doy >= cached_start) & (doy <= cached_target[-1]+base.HALF) & ~have
        if take.any():
            part = ROOT/f"partial_{cached_block:02d}_{batch:02d}"
            first, last = (doy[take][[0, -1]]-cached_start)
            assert np.count_nonzero(take) == last-first+1
            source = part/"sum.npy"
            header = np.load(source, mmap_mode="r")
            with source.open("rb", buffering=0) as stream:
                stream.seek(header.offset+int(first)*sums[0].nbytes)
                for index in np.flatnonzero(take):
                    assert stream.readinto(memoryview(sums[index]).cast("B")) == sums[index].nbytes
            del header
            counts[take] = np.load(part/"count.npy")[first:last+1]
            have[take] = True
    remaining = np.flatnonzero(~have)
    with ExitStack() as stack:
        analysis, forecast = source_archives(stack)
        for year in batch_years if len(remaining) else ():
            days, index = dates_at(year, doy[remaining])
            with nc.Dataset(base.path_for("temperature_budget", year)) as old:
                old.set_auto_mask(False)
                assert old.complete == 1
                valid = old["valid_intervals"][index] == 4
            counts[remaining] += valid
            for i, (day, phase, fields) in enumerate(day_phases(analysis, forecast, days)):
                k = i//len(HOURS)
                j = remaining[k]
                np.add(sums[j, phase], fields, where=valid[k], out=sums[j, phase])
                if phase == 8:
                    assert np.isfinite(sums[j, phase]).all()
            if any(analysis.absent.values()) or any(forecast.absent.values()):
                raise ValueError(f"Missing analysis/forecast timestamps near {year}")
            print("Partial", block, batch, "through", year, flush=True)
    assert all(np.isfinite(day).all() for day in sums)
    temp = folder.with_name(f".{folder.name}_tmp")
    temp.mkdir(exist_ok=True)
    np.save(temp/"sum.npy", sums)
    np.save(temp/"count.npy", counts)
    temp.rename(folder)
    print(folder, flush=True)


def climatology(block, *, target=None, root=ROOT):
    if target is None:
        target = calendar()[block]
    file = root/f"climatology_{block:02d}.npy"
    if file.is_file():
        return
    n = target[-1]-target[0]+2*base.HALF+1
    total = np.zeros((n, *SHAPE), dtype="float32")
    counts = np.zeros((n, *GRID), dtype="uint16")
    # Large sequential reads avoid faulting the Lustre-backed input page by page.
    buffer = np.empty(SHAPE, dtype="float32")
    raw = memoryview(buffer).cast("B")
    for j in range((len(YEARS)+YEAR_BATCH-1)//YEAR_BATCH):
        part = root/f"partial_{block:02d}_{j:02d}"
        counts += np.load(part/"count.npy")
        source = part/"sum.npy"
        header = np.load(source, mmap_mode="r")
        assert header.shape == total.shape and header.dtype == total.dtype and header.flags.c_contiguous
        with source.open("rb", buffering=0) as stream:
            stream.seek(header.offset)
            for i in range(n):
                assert stream.readinto(raw) == buffer.nbytes
                total[i] += buffer
        del header
        print("Climatology", block, "combined batch", j, flush=True)
    size = 2*base.HALF+1
    temp = file.with_suffix(f".{os.getpid()}.tmp.npy")
    out = np.lib.format.open_memmap(temp, mode="w+", dtype="float32", shape=(len(target),*SHAPE))
    with xr.open_dataset(CLIM) as ref:
        ref_count = ref.sample_count.sel(dayofyear=target).values
    rolling = total[:size].sum(axis=0, dtype="float64")
    previous = 0
    for i, day in enumerate(target):
        offset = int(day-target[0])
        for j in range(previous, offset):
            rolling -= total[j]
            rolling += total[j+size]
        count = counts[offset:offset+size].sum(axis=0)
        np.testing.assert_array_equal(count, ref_count[i])
        out[i] = np.divide(rolling, count, out=np.full_like(rolling, np.nan), where=count>0)
        previous = offset
    out.flush()
    del out
    temp.replace(file)
    print(file, flush=True)


def products(field, bg):
    u, v, dx, dy = field
    ub, vb, dxb, dyb = bg
    ua, va, dxa, dya = field-bg
    fields = np.stack((-ub*dxa, -vb*dya, -ua*dxb, -va*dyb,
                       -(ua*dxa+va*dya), -(ub*dxb+vb*dyb)))
    return base.mass_mean(np.moveaxis(fields, 1, 0))


def samples():
    with xr.open_dataset(REF) as ds:
        events = ds[["date", "peak_core_centroid_lat", "peak_core_centroid_lon",
                     "HADV", FRACTION, "valid_area_fraction"]].load()
    dates = events.date.values
    table = pd.DataFrame({"date": dates.ravel(), "event": np.repeat(np.arange(dates.shape[0]), dates.shape[1]),
                          "position": np.arange(dates.size)})
    return events, table


def evaluate(year, early=False):
    early_file = ROOT/f"early_events_{year}.npz"
    file = early_file if early else ROOT/f"events_{year}.npz"
    if file.is_file():
        return
    events, frame = samples()
    year_rows = frame.loc[frame.date.dt.year==year]
    blocks = calendar()
    cached_position = np.empty(0, dtype="int64")
    cached_values = np.empty((0, len(COMPONENTS)))
    if early:
        first_days = np.concatenate(blocks[:3])
        year_rows = year_rows.loc[np.isin(calendar_days(pd.DatetimeIndex(year_rows.date)), first_days)]
    elif early_file.is_file():
        with np.load(early_file) as cached:
            cached_position, cached_values = cached["position"], cached["values"]
        assert np.isin(cached_position, year_rows.position).all()
    rows = year_rows.loc[~year_rows.position.isin(cached_position)].reset_index(drop=True)
    if not len(rows):
        if len(cached_position):
            temp = file.with_suffix(".tmp.npz")
            copyfile(early_file, temp)
            temp.replace(file)
        return
    values, wanted = evaluate_rows(year, rows, events.peak_core_centroid_lat.values,
                                   events.peak_core_centroid_lon.values,
                                   base.CFG["events"]["half_width_degrees"],
                                   [(doy, ROOT/f"climatology_{j:02d}.npy") for j, doy in enumerate(blocks)])
    position = np.concatenate((rows.position.to_numpy(), cached_position))
    values = np.concatenate((values, cached_values))
    order = np.argsort(position)
    position, values = position[order], values[order]
    np.testing.assert_array_equal(position, year_rows.position)
    ref = events.HADV.values.ravel()[position]
    np.testing.assert_array_equal(np.isfinite(values).all(axis=1), np.isfinite(ref))
    error = float(np.nanmax(abs(values.sum(axis=1)-ref)))
    assert error < TOLERANCE, (year, error)
    temp = file.with_suffix(".tmp.npz")
    np.savez(temp, position=position, values=values, closure=error)
    temp.replace(file)
    print(year, len(wanted), len(rows), "computed", len(cached_position),
          "reused, max closure error", error, flush=True)


def evaluate_rows(year, rows, y_center, x_center, width, climate_files):
    wanted = pd.DatetimeIndex(sorted(rows.date.unique()))
    _, raw_index = dates_at(year, calendar_days(wanted))
    day_indices = {d: i for i, d in enumerate(wanted)}
    boxes = {}
    with nc.Dataset(base.path_for("temperature_budget", year)) as old:
        old.set_auto_mask(False)
        lat, lon = old["lat"][:], old["lon"][:]
        valid = old["valid_intervals"][raw_index] == 4
    for j in np.unique(rows.event):
        boxes[j] = box_indices(lat, lon, y_center[j], x_center[j], width)
    with xr.open_dataset(CLIM) as source:
        hadv_clim = source.HADV.sel(dayofyear=calendar_days(wanted)).values
    bloc = {}
    wanted_doy = calendar_days(wanted)
    for doy, path in climate_files:
        use = np.flatnonzero(np.isin(doy, wanted_doy))
        if len(use):
            header = np.load(path, mmap_mode="r")
            assert header.shape == (len(doy), *SHAPE) and header.dtype == np.dtype("float32")
            day_bytes = header[0].nbytes
            bloc.update({int(doy[i]): (path, header.offset+int(i)*day_bytes) for i in use})
            del header
    assert set(wanted_doy) == set(bloc)
    positions = rows.groupby("date").indices
    slot_doy = dict(zip(wanted, calendar_days(wanted)))
    values = np.zeros((len(rows), len(COMPONENTS)))
    with ExitStack() as stack:
        analysis, forecast = source_archives(stack)
        for day, phase, field in day_phases(analysis, forecast, wanted):
            day_i = day_indices[day]
            if phase == 0:
                path, offset = bloc[slot_doy[day]]
                daily_bg = np.memmap(path, mode="r", dtype="float32", offset=offset, shape=SHAPE)
            bg = daily_bg[phase]
            for i in positions[day]:
                iy, ix = boxes[rows.event.iat[i]]
                keep = valid[day_i][iy, ix]
                if not keep.any():
                    values[i] = np.nan
                    continue
                r, s = np.broadcast_arrays(iy, ix)
                y, x = r[keep], s[keep]
                weights = np.cos(np.deg2rad(lat[y]))
                current = field[..., y, x].astype("float64")
                mean = bg[..., y, x].astype("float64")
                terms = products(current, mean)
                values[i] += WEIGHTS[phase]*np.average(terms[:5], axis=1, weights=weights)
                values[i, -1] += WEIGHTS[phase]*np.average(terms[5], weights=weights)
                if phase == 8:
                    values[i, -1] -= np.average(hadv_clim[day_i, y, x], weights=weights)
            if phase == 8:
                del bg, daily_bg
    return values, wanted


def pilot():
    year = 2023
    days = pd.date_range("2023-07-13", "2023-07-16")
    _, ind = dates_at(year, calendar_days(days))
    with xr.open_dataset(base.path_for("temperature_budget", year)) as old:
        ref = old.HADV.isel(time=ind).values
    # A finite background from another observed day tests all cross terms and the covariance centring.
    past = pd.date_range("2022-07-13", periods=len(days))
    full = np.zeros((len(days), 6, *GRID))
    with ExitStack() as stack:
        a1, f1 = source_archives(stack)
        a2, f2 = source_archives(stack)
        for i, ((day, phase, field), (_, _, bg)) in enumerate(zip(
                day_phases(a1, f1, days), day_phases(a2, f2, past), strict=True)):
            j = i//len(HOURS)
            terms = products(field.astype("float64"), bg.astype("float64"))
            full[j] += terms*WEIGHTS[phase]
    area = np.isfinite(ref) & np.isfinite(full).all(axis=1)
    assert area.sum() > 500_000
    err = np.max(abs(full.sum(axis=1)[area]-ref[area]))
    assert err < TOLERANCE, err
    print("Pilot grid-day coverage", area.sum(), "original HADV max error", err, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "partial", "climatology", "evaluate", "early", "inventory"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    batches = (len(YEARS)+YEAR_BATCH-1)//YEAR_BATCH
    if args.stage == "inventory":
        print(len(calendar()), batches)
    elif args.stage == "pilot":
        pilot()
    elif args.stage == "partial":
        partial(*divmod(args.index, batches))
    elif args.stage == "climatology":
        climatology(args.index)
    else:
        evaluate(args.index, early=args.stage == "early")


if __name__ == "__main__":
    main()
