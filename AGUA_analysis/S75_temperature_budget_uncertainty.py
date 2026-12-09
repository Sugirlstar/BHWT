"""Add pointwise event-bootstrap confidence intervals to the Eulerian budget figures."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr

from S57_eulerian_temperature import FIGURES, path_for
from S58_eulerian_temperature_products import STYLE, draw as draw_budget
from S59_eulerian_temperature_heatwave_fraction import BASE, FRACTION, draw as draw_fraction
from S60_cooccurred_heatwave_temperature import PREFIX, draw as draw_heatwave
from S62_tian_temperature_budget import DEST as TIAN, path_for as tian_path
from S71_surface_end_temperature_budget import GROUPS, STEM

SEED = 20261202
ROUNDS = 2000
PERCENTILES = (2.5, 97.5)
TERMS = list(STYLE)
REMOVED = f"{STEM}_heatwave_overlap_t2m_anomaly.png"


def intervals(events, terms=TERMS):
    """Use the same event draws for all terms, lags and alignments in a cohort."""
    if "group" in events.coords:
        return xr.concat([intervals(cohort.drop_vars("group"), terms).expand_dims(group=[group])
                          for group, cohort in events.groupby("group")], dim="group")
    vector = events[terms].to_array("term").transpose("event", ...)
    n = vector.sizes["event"]
    assert n > 1
    values = vector.values.reshape(n, -1)
    finite = np.isfinite(values)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n, np.full(n, 1/n), size=ROUNDS)
    totals = weights @ np.where(finite, values, 0.)
    count = n if finite.all() else weights @ finite.astype("float64")
    draws = np.divide(totals, count, out=np.full_like(totals, np.nan), where=count>0)
    bounds = np.nanpercentile(draws, PERCENTILES, axis=0).reshape(2, *vector.shape[1:])
    assert np.isfinite(bounds).all() and (bounds[0] <= bounds[1]).all()
    return xr.DataArray(bounds, dims=("bound", *vector.dims[1:]),
                        coords={"bound": ["lower", "upper"],
                                **{k: vector[k] for k in vector.dims[1:]}}).to_dataset(dim="term")


def load(get_path, source, composite):
    with xr.open_dataset(get_path(source)) as src, xr.open_dataset(get_path(composite)) as result:
        events = src[TERMS].load()
        means = result.load()
    sample_mean = (events.groupby("group").mean("event", skipna=True) if "group" in events.coords
                   else events.mean("event", skipna=True))
    for term in TERMS:
        xr.testing.assert_allclose(sample_mean[term], means[term], rtol=0, atol=1e-10)
    bands = intervals(events)
    print(source, events.sizes["event"], "events;", ROUNDS, "draws per cohort", flush=True)
    return means, bands, events


def ridge_load(get_path, prefix, suffix=""):
    return load(get_path, f"{prefix}_event_series{suffix}", f"{prefix}_composite{suffix}")


def fractions(panels, dest, **kwargs):
    values = np.concatenate([obj.to_array().values.ravel()
                             for mean, bounds, _ in panels.values() for obj in (mean[TERMS], bounds)])
    low, high = np.nanmin(values), np.nanmax(values)
    pad = .05*(high-low)
    upper = max(float(mean[FRACTION].max())*100 for mean, _, _ in panels.values())
    for anchor, (mean, bounds, _) in panels.items():
        draw_fraction(mean, anchor, (low-pad, high+pad), max(1., 1.32*upper),
                      dest=dest, formats=("png",), intervals=bounds, **kwargs)


def surfaces(events):
    return [(label, int((events.group == label).sum())) for label in GROUPS]


def render(fixed, tian):
    cold_fixed = {anchor: ridge_load(path_for, BASE, f"_{anchor}_heatwave_fraction")
                  for anchor in ("end", "onset")}
    cold_tian = {anchor: ridge_load(tian_path, f"ridge_{anchor}") for anchor in ("end", "onset")}
    fractions(cold_fixed, fixed)
    fractions(cold_tian, tian)
    mean, bands, _ = ridge_load(path_for, BASE)
    draw_budget(mean, dest=fixed, formats=("png",), intervals=bands)
    mean, bands, _ = cold_tian["end"]
    draw_budget(mean, dest=tian, formats=("png",), intervals=bands)
    for anchor in ("end", "onset"):
        surface = ridge_load(path_for, BASE, f"_{anchor}_heatwave_fraction_ocean_land")
        fractions({anchor: surface}, fixed, groups=surfaces(surface[2]), figure_stem=STEM)
    mean, bands, events = ridge_load(tian_path, "ridge_end_ocean_land")
    draw_budget(mean, dest=tian, formats=("png",), intervals=bands, groups=surfaces(events), figure_stem=STEM)
    for partner, label in (("ridge", "ridge"), ("blocking", "blocking")):
        suffix = "_blocking_type1" if partner == "blocking" else ""
        for get_path, product, dest in ((path_for, PREFIX, fixed), (tian_path, f"hw_{label}", tian)):
            mean, bands, events = ridge_load(get_path, product, suffix if dest == fixed else "")
            draw_heatwave(mean, events.sizes["event"], partner, dest=dest, intervals=bands)


def main():
    with TemporaryDirectory(prefix=".budget_uncertainty_", dir=FIGURES) as tmp:
        fixed, tian = Path(tmp)/"fixed", Path(tmp)/"tian"
        fixed.mkdir()
        tian.mkdir()
        render(fixed, tian)
        for stage, target in ((fixed, FIGURES), (tian, TIAN)):
            expected = {f.name for f in target.glob("*.png")} - {REMOVED}
            products = {f.name for f in stage.glob("*.png")}
            assert products == expected, (target, products ^ expected)
        for stage, target in ((fixed, FIGURES), (tian, TIAN)):
            for fig in sorted(stage.glob("*.png")):
                fig.replace(target/fig.name)
                print(target/fig.name, flush=True)
    (FIGURES/REMOVED).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
