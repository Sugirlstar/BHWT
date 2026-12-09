"""Build the paper's interior-peak Granger catalogue using the archived matching rules."""
import argparse
from io import StringIO
from pathlib import Path
import sys

from netCDF4 import Dataset
import pandas as pd

from S102_lifecycle_varying_granger import CONFIG, ROOT, source_config

# The original year-round matching implementation lives in this module.
sys.path.insert(0, str(ROOT / "test/AGUA_analysis"))
from S70_ridge_onset_granger import config, match_heatwaves, read_ridges
from Heatwave.common import cell_areas
import yaml


DATES = ["start", "end", "peak_date"]


def to_catalogue(events):
    # The original match table passed through pandas CSV before NetCDF.
    table = StringIO(events.to_csv())
    return pd.read_csv(table, parse_dates=DATES, index_col="event_id").to_xarray()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Override the output NetCDF path.")
    args = parser.parse_args()

    original = config("AGUA_analysis_ridge_onset_granger.yaml")
    matching = source_config(original["matching_config"])
    ridge = source_config(original["ridge_config"])
    heatwaves = source_config(matching["heatwave_config"])
    formal = yaml.safe_load(CONFIG.read_text())
    calendar = pd.date_range(ridge["time"]["start"], ridge["time"]["end"])
    scope = ridge["output"]["directory"]
    directory = Path(ridge["output"]["root"]) / scope
    events, footprints, lat, lon = read_ridges(directory, scope, original["region"])
    area = cell_areas(lat, lon, heatwaves["identification"]["earth_radius_km"]).ravel()
    hw_cfg = heatwaves["output"]
    hw_scope = hw_cfg["directory"]
    hw_dir = Path(hw_cfg["data_root"]) / hw_scope
    tracks = pd.read_csv(hw_dir / f"tracks_{hw_scope}.csv", usecols=["track_id", "physical_retained"])
    with Dataset(hw_dir / f"heatwave_{hw_scope}_{hw_cfg['suffix']}.nc") as hw:
        matched = match_heatwaves(hw, tracks, footprints, calendar, area, matching["minimum_daily_overlap_fraction"])

    columns = [*DATES, "peak_core_centroid_lat", "peak_core_centroid_lon"]
    eligible = events.loc[sorted(matched), columns]
    eligible = eligible.loc[eligible.start.lt(eligible.peak_date) & eligible.peak_date.lt(eligible.end)]
    lwa = source_config(formal["lwa_source_config"])
    nh_scope = scope.replace("JRA3Q_", "JRA3Q_NH_", 1)
    numeric = Path(lwa["input"]["scratch_root"]) / "AGUA_analysis" / nh_scope / formal["output_directory"]
    target = args.output or numeric / formal["cohort_catalogue"]
    target.parent.mkdir(parents=True, exist_ok=True)
    to_catalogue(eligible).to_netcdf(target)
    print(f"{len(eligible):,} matched ridges with interior peaks", flush=True)
    print(target, flush=True)


if __name__ == "__main__":
    main()
