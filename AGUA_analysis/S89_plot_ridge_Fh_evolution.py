"""Day −3 to +3 lower-boundary Fh maps for the MJJAS ridge cohorts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S8_ridge_budget import CONFIG, settings, sample_geometry, sample_patch
from S10_plot_ridge_budget import levels
from S17_peak_lwa_budget import RIDGE_EXTREME_BOX_HALF_WIDTH, rank_summer_peak_temperature
from S85_plot_peak_Fh_decomposition import F0, F1, F2, FH, LAT, LON, TAG, load_fh_parts

LAGS = np.arange(-3, 4)
GROUPS = ("all", "land", "ocean", "hottest100", "coldest100")
TERMS = (F0, F1, F2, "Z_anomaly")
PRODUCT = "NH_MJJAS_ridge_peakm3p3_Fh_decomposition_latlon"
END_PRODUCT = PRODUCT.replace("peakm3p3", "endm3p3")
END_MAP_STEM = END_PRODUCT.replace("endm3p3", "endm3p2")
END_EXTREMES_PRODUCT = (
    f"{END_MAP_STEM}_rank_lonpm{RIDGE_EXTREME_BOX_HALF_WIDTH}_latpm{RIDGE_EXTREME_BOX_HALF_WIDTH}"
)
EXTREME_GROUPS = ("coldest100", "hottest100")
CONTOUR_INTERVAL = 40
END_FONTS = {"title": 16, "panel": 14, "lag": 13, "axis": 13, "tick": 11, "contour": 9}
END_LABEL_SCALE = 1.5
DPI = 180


def slice_field(stack, path, key, dates, units, pressure=None):
    field = stack.enter_context(xr.open_dataset(path))[key]
    if pressure is not None:
        field = field.sel(pressure_level=pressure, drop=True)
    field = field.transpose("time", "lat", "lon")
    assert field.units == units
    np.testing.assert_array_equal(field.lat, LAT)
    np.testing.assert_array_equal(field.lon, LON)
    wanted = pd.DatetimeIndex(field.time.values).get_indexer(dates)
    assert (wanted >= 0).all()
    return field.isel(time=wanted).values


def accumulate(rows, geometries, memberships, source, state, sample_shape):
    from contextlib import ExitStack

    requests = rows.groupby("date", sort=True).indices
    dates = pd.DatetimeIndex(requests)
    with ExitStack() as stack:
        daily = Path(source["budget_root"])/f"{F0}_{source['budget_period']}.nc"
        original = slice_field(stack, daily, F0, dates, "m s-2")
        z500 = slice_field(stack, source["z500_anomaly"], "Z_anomaly", dates, "m", pressure=500)
    totals = np.zeros(sample_shape, dtype="float64")
    counts = np.zeros(sample_shape[:2], dtype="int32")
    for i, date in enumerate(dates):
        f1, f2 = load_fh_parts(state, date)
        fields = np.stack((original[i]*86400, f1, f2, z500[i]))
        for row in requests[date]:
            event, k = rows.event_id.iat[row], rows.lag_index.iat[row]
            patch = sample_patch(fields, geometries[event])
            if not np.isfinite(patch).all():
                raise ValueError(f"{date:%Y-%m-%d}, ridge {event}: nonfinite Fh or Z500 map values")
            groups = memberships[event]
            totals[groups, k] += patch
            counts[groups, k] += 1
    print(dates[0].year, len(dates), "unique dates,", len(rows), "event-days", flush=True)
    return totals, counts


def calculate(cfg, source, out, product, *, ridge_end=False, temperature_extremes=False):
    ref = yaml.safe_load((CONFIG/"AGUA_analysis_NH_peak_t2m.yaml").read_text())
    theta = yaml.safe_load((CONFIG/"QGPVLWA_theta_Fh_decomposition.yaml").read_text())["output"]
    state = Path(theta["root"])/theta["state_scope"]
    width = dict.fromkeys(("lon", "lat"), RIDGE_EXTREME_BOX_HALF_WIDTH) if temperature_extremes else None
    events = rank_summer_peak_temperature(ref, out, width=width)
    assert events.event_id.is_unique and len(events) >= 200
    assert events.surface.isin(("land", "ocean")).all()
    extremes = {EXTREME_GROUPS[0]: events.head(100), EXTREME_GROUPS[1]: events.tail(100)}
    coldest = set(extremes["coldest100"].event_id)
    hottest = set(extremes["hottest100"].event_id)
    composite_groups = GROUPS
    lags = LAGS
    if temperature_extremes:
        events = pd.concat(extremes.values(), ignore_index=True)
        composite_groups = EXTREME_GROUPS
        lags = LAGS[LAGS <= 2]
    memberships = {}
    geometry = {}
    for e in events.itertuples(index=False):
        geom, cell_area = sample_geometry(e.peak_core_centroid_lat, e.peak_core_centroid_lon, cfg)
        geometry[e.event_id] = geom
        groups = [] if temperature_extremes else [0, GROUPS.index(e.surface)]
        if e.event_id in coldest:
            groups.append(composite_groups.index("coldest100"))
        elif e.event_id in hottest:
            groups.append(composite_groups.index("hottest100"))
        memberships[e.event_id] = groups
    shape = cell_area.shape
    anchor = "end" if ridge_end else "peak_date"
    if ridge_end:
        ridge = yaml.safe_load((CONFIG/cfg["ridge_config"]).read_text())["output"]
        scope = ridge["directory"]
        catalog = Path(ridge["root"])/scope/f"events_{scope}.csv"
        ends = pd.read_csv(catalog, usecols=["event_id", "end"], parse_dates=["end"])
        events = events.merge(ends, on="event_id", validate="one_to_one", how="left")
        assert events.end.ge(events.peak_date).all()
    cross = events[["event_id", anchor]].merge(
        pd.DataFrame({"lag_index": np.arange(len(lags)), "lag": lags}), how="cross")
    cross["date"] = cross[anchor]+pd.to_timedelta(cross.lag, unit="D")
    np.testing.assert_array_equal(cross.loc[cross.lag.eq(0), "date"], events[anchor])
    print(f"Day 0 is the catalogued {'ridge end' if ridge_end else 'ridge peak'} for all {len(events):,} events",
          flush=True)
    sample_shape = (len(composite_groups), len(lags), len(TERMS), *shape)
    totals = np.zeros(sample_shape, dtype="float64")
    counts = np.zeros(sample_shape[:2], dtype="int32")
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = []
        for _, rows in cross.groupby(cross.date.dt.year):
            ids = rows.event_id.unique()
            jobs.append(pool.submit(accumulate, rows, {e: geometry[e] for e in ids},
                                    {e: memberships[e] for e in ids}, source, state, sample_shape))
        for job in jobs:
            fields, n = job.result()
            totals += fields
            counts += n
    expected = [100, 100]
    if not temperature_extremes:
        expected = [len(events), int(events.surface.eq("land").sum()),
                    int(events.surface.eq("ocean").sum()), *expected]
        np.testing.assert_allclose(totals[0], totals[1]+totals[2], rtol=0, atol=1e-7)
    np.testing.assert_array_equal(counts, np.broadcast_to(np.array(expected)[:, None], counts.shape))
    domain = cfg["domain"]
    dy = domain["latitude_half_width"]
    dx = domain["longitude_half_width"]
    step = domain["resolution_degrees"]
    coords = {"group": list(composite_groups), "lag": lags,
              "relative_lat": np.arange(-dy, dy+step/2, step),
              "relative_lon": np.arange(-dx, dx+step/2, step)}
    mean = totals/counts[:, :, None, None, None]
    dims = ("group", "lag", "relative_lat", "relative_lon")
    result = xr.Dataset(coords=coords)
    for i, key in enumerate(TERMS):
        result[key] = (dims, mean[:, :, i], {"units": "m" if key=="Z_anomaly" else "m s-1 day-1"})
    result["event_count"] = (("group", "lag"), counts)
    error = float(abs(result[F1]+result[F2]-result[F0]).max())
    assert error < 1e-4
    if not ridge_end:
        with xr.open_dataset(out/f"{TAG}_latlon.nc") as original:
            for name in ("hottest100", "coldest100"):
                for key in TERMS:
                    old_key = "z500_anomaly" if key == "Z_anomaly" else key
                    np.testing.assert_allclose(result[key].sel(group=name, lag=0), original[old_key].sel(surface=name),
                                               rtol=3e-6, atol=1e-5)
    result.attrs.update(event_selection="NH ridges whose catalogue peak day is in MJJAS",
                        geometry="Fixed peak-day ridge-core centroid; native-grid bilinear interpolation",
                        weighting="Equal weight per event at every lag",
                        alignment="ridge end" if ridge_end else "ridge peak",
                        max_Fh_reconstruction_error_m_s_day=error)
    if temperature_extremes:
        result["event_id"] = (("group", "temperature_rank"), np.stack([table.event_id for table in extremes.values()]))
        result["peak_t2m_score"] = (("group", "temperature_rank"),
                                    np.stack([table.score for table in extremes.values()]), {"units": "K"})
        result.attrs.update(temperature_rank_half_width_degrees=RIDGE_EXTREME_BOX_HALF_WIDTH,
                            temperature_ranking="Peak-day grid-cell-area mean T2m anomaly; ties by event ID")
        for label, table in extremes.items():
            print(label, "peak T2m score range (K)", (table.score.min(), table.score.max()), flush=True)
    target = out/f"{product}.nc"
    tmp = target.with_suffix(".tmp.nc")
    result.to_netcdf(tmp)
    tmp.replace(target)
    print(dict(zip(composite_groups, expected)), "maximum Fh reconstruction difference", error, flush=True)
    return result


def draw(result, columns, filename, dest, shade, *, ridge_end=False):
    fonts = END_FONTS if ridge_end else {"title": 12, "panel": 12, "lag": 10, "axis": 10, "tick": 10, "contour": 6}
    plot_lags = result.lag.values
    figsize = (4.3*len(columns), 17.8) if ridge_end else (3.9*len(columns), 15.4)
    fig, axes = plt.subplots(len(plot_lags), len(columns), sharex=True, sharey=True, squeeze=False,
                             figsize=figsize, layout="constrained")
    x, y = result.relative_lon.values, result.relative_lat.values
    for i, lag in enumerate(plot_lags):
        for j, (group, var, title) in enumerate(columns):
            ax = axes[i, j]
            patch = result.sel(group=group, lag=lag)
            image = ax.contourf(x, y, patch[var], levels=shade, cmap="RdBu_r", extend="both")
            z = patch.Z_anomaly.values
            edge = int(np.ceil(np.max(abs(z))/CONTOUR_INTERVAL))
            contours = np.arange(-edge, edge+1)*CONTOUR_INTERVAL
            active = contours[(contours != 0) & (contours > z.min()) & (contours < z.max())]
            if active.size:
                lines = ax.contour(x, y, z, levels=active, colors="#242424", linewidths=.55)
                ax.clabel(lines, fmt="%d", fontsize=fonts["contour"])
            ax.set(xticks=np.arange(x.min(), x.max()+1, 15), yticks=np.arange(y.min(), y.max()+1, 10))
            ax.tick_params(labelsize=fonts["tick"])
            ax.axvline(0, color=".46", lw=.45)
            ax.axhline(0, color=".46", lw=.45)
            ax.plot(0, 0, "k+", ms=4.5)
            if i == 0:
                if not ridge_end:
                    n = int(result.event_count.sel(group=group, lag=0))
                    title = f"{title}\nN = {n:,}"
                ax.set_title(title, fontsize=END_LABEL_SCALE*fonts["lag"] if ridge_end else fonts["panel"])
            if j == 0:
                label = ("Day 0 (Termination)" if ridge_end else "Day 0") if lag == 0 else f"Day {lag:+d}"
                if ridge_end:
                    ax.tick_params(axis="y", labelsize=END_LABEL_SCALE*fonts["tick"])
                    ax.set_ylabel("Latitude offset (°)", fontsize=END_LABEL_SCALE*fonts["axis"], labelpad=3)
                    ax.text(-.38, .5, label, transform=ax.transAxes, rotation=90,
                            ha="center", va="center", fontweight="semibold", fontsize=END_LABEL_SCALE*fonts["lag"])
                else:
                    ax.set_ylabel(label, fontweight="semibold", fontsize=fonts["lag"])
    if ridge_end:
        axes[-1, len(columns)//2].set_xlabel("Longitude offset (°)", fontsize=END_LABEL_SCALE*fonts["axis"])
    else:
        fig.supxlabel("Longitude offset (°)", fontsize=fonts["axis"])
        fig.supylabel("Latitude offset (°)", fontsize=fonts["axis"])
        fig.suptitle(f"NH MJJAS ridge peak-relative evolution\n"
                     f"Contours show Z500 anomalies every {CONTOUR_INTERVAL} m", fontsize=fonts["title"])
    scale = END_LABEL_SCALE if ridge_end else 1
    bar = fig.colorbar(image, ax=axes, orientation="horizontal", shrink=scale*.62, aspect=40 if ridge_end else 35,
                       ticks=np.linspace(shade[0], shade[-1], 5), **({"pad": .012} if ridge_end else {}))
    label = "LWA tendency" if ridge_end else "Lower-boundary LWA tendency (m s⁻¹ day⁻¹)"
    bar.set_label(label, fontsize=scale*fonts["axis"])
    bar.ax.tick_params(labelsize=scale*fonts["tick"])
    target = dest/f"{filename}.png"
    tmp = target.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=DPI)
    tmp.replace(target)
    plt.close(fig)
    print(target, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--ridge-end", action="store_true", help="Align the maps to termination")
    parser.add_argument("--temperature-extremes", action="store_true",
                        help=f"Draw termination maps for the coldest and hottest 100 using ±{RIDGE_EXTREME_BOX_HALF_WIDTH}° ranking")
    args = parser.parse_args()
    if args.temperature_extremes and not args.ridge_end:
        parser.error("--temperature-extremes requires --ridge-end")
    cfg, source, out, dest, _ = settings()
    product = END_PRODUCT if args.ridge_end else PRODUCT
    if args.temperature_extremes:
        product = END_EXTREMES_PRODUCT
    if args.plot_only:
        with xr.open_dataset(out/f"{product}.nc") as ds:
            result = ds.load()
    else:
        result = calculate(cfg, source, out, product, ridge_end=args.ridge_end,
                           temperature_extremes=args.temperature_extremes)
    dest = dest/"displacement"
    dest.mkdir(parents=True, exist_ok=True)
    if args.ridge_end:
        result = result.sel(lag=slice(-3, 2))
        groups = EXTREME_GROUPS if args.temperature_extremes else ("all",)
        limit = np.ceil(float(abs(result[[F0, F1, F2]].sel(group=list(groups)).to_array()).max()))
        shade = np.linspace(-limit, limit, 17)
        panels = [(F0, r"$F_h$"),
                  (F1, r"$F_{h1}$ ($\theta-\overline{\theta}_{\rm clim}$)"),
                  (F2, r"$F_{h2}$ ($\overline{\theta}_{\rm clim}-\theta_{\rm ref}$)")]
        for group in groups:
            suffix = "all_ridges" if group == "all" else group
            columns = [(group, field, title) for field, title in panels]
            draw(result, columns, f"Fig5_{END_MAP_STEM}_{suffix}", dest, shade, ridge_end=True)
        return
    shade = levels(result[[F0, F1, F2]].to_array())
    columns = [("all", F0, r"$F_h$ · Lower boundary"), ("all", F1, FH[F1]), ("all", F2, FH[F2])]
    draw(result, columns, f"{product}_all_ridges", dest, shade)
    draw(result, [("land", F1, "Land · "+FH[F1]), ("ocean", F1, "Ocean · "+FH[F1])],
         f"{PRODUCT}_Fh1_land_ocean", dest, shade)
    draw(result, [("hottest100", F1, "Hottest · "+FH[F1]), ("coldest100", F1, "Coldest · "+FH[F1])],
         f"{PRODUCT}_Fh1_hottest100_coldest100", dest, shade)


if __name__ == "__main__":
    main()
