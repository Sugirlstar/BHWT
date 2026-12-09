"""End- or onset-aligned Eulerian temperature budgets for NH MJJAS ocean and land ridges."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S2_ridge_frequency import FREQUENCY_STEM
from S57_eulerian_temperature import (
    CFG, CLOSURE, CONFIG, FIGURES, SCRATCH, TERMS, budget_error, field_attrs, path_for)
from S58_eulerian_temperature_products import FIGURE_STEM, save
from S59_eulerian_temperature_heatwave_fraction import (
    BASE, FRACTION, add_heatwave_fraction, box_indices, draw, heatwave_masks)
from S60_cooccurred_heatwave_temperature import read_year

GROUPS = ("ocean", "land")
TAG = "end_heatwave_fraction_ocean_land"
STEM = FIGURE_STEM.replace("coldest100_hottest100", "ocean_land")
BUDGET_FIELDS = (*TERMS, "valid_area_fraction", "valid_grid_cells")


def load_ridges():
    cfg = yaml.safe_load((CONFIG/"AGUA_analysis_NH_peak_t2m.yaml").read_text())
    ridge = yaml.safe_load((CONFIG/CFG["events"]["ridge_config"]).read_text())["output"]
    scope = ridge["directory"]
    suffix = scope.removeprefix(cfg["input"]["scope"])
    surface_path = SCRATCH.parent/(cfg["output"]["scope"]+suffix)/f"{FREQUENCY_STEM}_events.csv"
    labels = pd.read_csv(surface_path, parse_dates=["peak_date"]).set_index("event_id", verify_integrity=True)
    catalogue = pd.read_csv(Path(ridge["root"])/scope/f"events_{scope}.csv",
                            parse_dates=["start", "end", "peak_date"]).set_index("event_id", verify_integrity=True)
    eligible = catalogue.loc[catalogue.hemisphere.eq(cfg["selection"]["hemisphere"]) &
                             catalogue.peak_date.dt.month.isin(CFG["target_season"])]
    selected = labels.loc[eligible.index]
    np.testing.assert_array_equal(selected.peak_date, eligible.peak_date)
    for field in ("peak_core_centroid_lat", "peak_core_centroid_lon"):
        np.testing.assert_allclose(selected[field], eligible[field], rtol=0, atol=1e-12)
    land_cut = cfg["selection"]["land_fraction_minimum"]
    fraction = selected.peak_land_area_fraction
    assert fraction.between(0, 1).all()
    np.testing.assert_array_equal(selected.surface, np.where(fraction >= land_cut, "land", "ocean"))
    return eligible.assign(surface=selected.surface, peak_land_area_fraction=fraction), surface_path, land_cut


def extract_year(year, events, lat, lon, mask, heatwave_ids):
    names = ("peak_core_centroid_lat", "peak_core_centroid_lon")
    boxes = [box_indices(lat, lon, a, b) for a, b in zip(*(events[name].values for name in names))]
    assert all(iy.size and ix.size for iy, ix in boxes)
    source = events.date.values
    event_i = np.broadcast_to(np.arange(len(boxes))[:, None], source.shape)
    budget = read_year(year, source.ravel(), event_i.ravel(), boxes, lat, lon)
    for i, name in enumerate(BUDGET_FIELDS):
        attrs = field_attrs(name, anomaly=True) if name in TERMS else {}
        events[name] = (("event", "lag"), budget[:, i].reshape(source.shape), attrs)
    add_heatwave_fraction(events, mask, heatwave_ids)
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", choices=("end", "onset"), default="end")
    anchor = parser.parse_args().anchor
    anchor_field, anchor_day = ("end", "last") if anchor == "end" else ("start", "first")
    tag = f"{anchor}_heatwave_fraction_ocean_land"
    ridges, label_path, land_cut = load_ridges()
    year = ridges[anchor_field].dt.year
    lags = np.arange(CFG["events"]["lags"][0], CFG["events"]["lags"][1]+1)
    columns = ["start", "end", "peak_date", "peak_core_centroid_lat", "peak_core_centroid_lon",
               "peak_land_area_fraction"]
    events = xr.Dataset({k: ("event", ridges[k].to_numpy()) for k in columns},
                        coords={"event": ridges.index.to_numpy(), "lag": lags,
                                "group": ("event", ridges.surface.to_numpy(dtype=str))})
    events["date"] = events[anchor_field] + events.lag*np.timedelta64(1, "D")
    np.testing.assert_array_equal(events.date.sel(lag=0), events[anchor_field])
    np.testing.assert_array_equal(events.date.dt.year, np.broadcast_to(year.to_numpy()[:, None], events.date.shape))
    events.attrs.update(alignment=f"Day 0 is the {anchor_day} tracked ridge day",
                        event_selection="All NH ridges whose peak day occurs in MJJAS",
                        surface_catalog=str(label_path),
                        surface_classification=f"Land if peak-day tracked ridge land-area fraction >= {land_cut:g}",
                        spatial_weighting="Cosine latitude in fixed +/-15 degree ridge peak-core-centroid box")
    with xr.open_dataset(path_for("temperature_budget_anomaly", int(year.min()))) as ds:
        lat, lon = ds.lat.values, ds.lon.values
    mask, heatwave_ids = heatwave_masks()
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(extract_year, int(y), events.isel(event=idx), lat, lon, mask, heatwave_ids)
                for y, idx in year.groupby(year).indices.items()]
        data = xr.concat([job.result() for job in jobs], dim="event").sel(event=events.event)

    # The overlapping events reproduce the original peak-box budgets and mask counts.
    with xr.open_dataset(path_for(f"{BASE}_event_series_{anchor}_heatwave_fraction")) as ref:
        overlap = data.sel(event=ref.event)
        np.testing.assert_array_equal(overlap.date, ref.date)
        for key in (*TERMS, FRACTION):
            np.testing.assert_allclose(overlap[key], ref[key], rtol=0, atol=1e-8)

    mean = data[[*TERMS, FRACTION, "valid_area_fraction"]].groupby("group").mean("event", skipna=True, keep_attrs=True)
    for key in ("T", FRACTION):
        mean[f"{key}_event_count"] = data[key].notnull().groupby("group").sum("event")
    groups = [(g, int((data.group == g).sum())) for g in GROUPS]
    for group, n in groups:
        for field in ("T", FRACTION):
            print(group, field, "events by lag", mean[f"{field}_event_count"].sel(group=group).values.tolist())
        print(group, "Day 0 heatwave fraction (%)", 100*mean[FRACTION].sel(group=group, lag=0).item())
        assert n > 0 and (mean.T_event_count.sel(group=group) > 0).all()
    print("Missing heatwave mask cell samples", int(data.missing_heatwave_mask_cells.sum()), flush=True)
    assert float(abs(budget_error(mean)).max()) < 5e-5
    mean.attrs.update(data.attrs, composite_weighting="Equal weight per event at each lag")
    for name, ds in (("event_series", data), ("composite", mean)):
        save(ds, path_for(f"{BASE}_{name}_{tag}"))
    values = mean[list(CLOSURE)].to_array()
    low, high = float(values.min()), float(values.max())
    pad = 0.05*(high-low)
    upper = 100*float(mean[FRACTION].max())
    draw(mean, anchor, (low-pad, high+pad), max(1., 1.32*upper),
         dest=FIGURES, groups=groups, figure_stem=STEM, formats=("png",))
    stem = STEM.replace("endm5p7", f"{anchor}m5p7")
    print(FIGURES/f"{stem}_heatwave_fraction.png", flush=True)


if __name__ == "__main__":
    main()
