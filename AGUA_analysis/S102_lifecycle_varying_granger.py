"""Fit daily lag regressions with coefficients varying across the ridge lifecycle."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from numpy.lib.stride_tricks import sliding_window_view
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
import xarray as xr
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Heatwave.common import cell_areas

VARIABLES = ("LWA_A", "t2m_anomaly")
LABELS = ("LWA$_A$ → T2m anomaly", "T2m anomaly → LWA$_A$")

CONFIG = ROOT / "config/variations/AGUA_analysis_lifecycle_varying_granger_t2m_anomaly_lonpm15_latpm15_onsetm2_endp1.yaml"
COHORTS = {"interior_peak": (-1, 1), "peak_at_onset": (0, 1), "peak_at_termination": (-1, 0)}
DIRECTIONS = ("LWA_A_to_t2m_anomaly", "t2m_anomaly_to_LWA_A")
COLORS = ("#236884", "#b55437")
LAG_SUM_COLOR = "#704b82"
DPI = 180
ORDER2_PARTIAL_R2_PLOT_STEP = 0.10
ORDER2_PARTIAL_R2_FIGSIZE = (5.5, 3.6)
ORDER2_PARTIAL_R2_EVENT_DAYS_FONTSIZE = 11


def source_config(name):
    return yaml.safe_load((ROOT / "config/variations" / name).read_text())


def sample_box_dates(meta, calendar, dates, cfg, lwa_cfg):
    slots = calendar.get_indexer(dates.ravel()).reshape(dates.shape)
    present = slots >= 0
    requests = defaultdict(list)
    for event, day in np.argwhere(present):
        requests[slots[event, day]].append((event, day))

    lat, lon = np.arange(-90, 90.01, 1.25), np.arange(0, 360, 1.25)
    area = cell_areas(lat, lon, 6371.)
    half = cfg["box_half_width_degrees"]
    boxes = []
    for y, x in zip(meta.peak_core_centroid_lat.values, meta.peak_core_centroid_lon.values):
        iy = np.flatnonzero(abs(lat - y) <= half)
        ix = np.flatnonzero(abs((lon - x + 180) % 360 - 180) <= half)
        cells = (iy[:, None] * len(lon) + ix).ravel()
        weights = area.ravel()[cells]
        boxes.append((cells, weights / weights.sum()))

    values = np.full((*dates.shape, 2), np.nan, dtype="float32")
    temperature_path = source_config(cfg["temperature_source_config"])["input"]["t2m_anomaly"]
    with ExitStack() as stack:
        source = stack.enter_context(xr.open_dataset(temperature_path))
        temp = source[VARIABLES[1]].transpose("time", "lat", "lon").sortby("lat")
        assert temp.attrs["units"] == "K"
        assert int(source.attrs["half_window_days"]) == 7
        assert source.attrs["baseline_start"] == str(calendar[0].date())
        assert source.attrs["baseline_end"] == str(calendar[-1].date())
        np.testing.assert_array_equal(temp.time, calendar)
        np.testing.assert_array_equal(temp.lat, lat)
        np.testing.assert_array_equal(temp.lon, lon)
        waves = []
        for hemisphere in ("SH", "NH"):
            scope = lwa_cfg["input"]["scope"].replace("JRA3Q_", f"JRA3Q_{hemisphere}_", 1)
            path = Path(lwa_cfg["peak_evolution"]["z500_lwa_root"]) / scope / f"LWA_{scope}.nc"
            source_lwa = stack.enter_context(xr.open_dataset(path))
            field = source_lwa[VARIABLES[0]].transpose("time", "lat", "lon").sortby("lat")
            assert field.attrs["units"] == "m2"
            np.testing.assert_array_equal(field.time, calendar)
            np.testing.assert_array_equal(field.lon, lon)
            waves.append(field.isel(lat=slice(None, -1)) if hemisphere == "SH" else field)
        np.testing.assert_array_equal(np.r_[waves[0].lat, waves[1].lat], lat)
        print(f"Reading {len(requests)} distinct box-sampling days", flush=True)
        chunks = source[VARIABLES[1]].encoding.get("preferred_chunks", {})
        chunk_days = chunks.get("time", 366)
        by_chunk = defaultdict(list)
        for index in sorted(requests):
            by_chunk[index // chunk_days].append(index)
        for needed in by_chunk.values():
            first = needed[0]
            time = slice(first, needed[-1] + 1)
            wave_block = np.concatenate([field.isel(time=time).values for field in waves], axis=1)
            temp_block = temp.isel(time=time).values
            for index in needed:
                field = np.stack([wave_block[index - first], temp_block[index - first]]).reshape(2, -1)
                for event, day in requests[index]:
                    cells, weights = boxes[event]
                    values[event, day] = field[:, cells] @ weights
            print(f"Read through {calendar[needed[-1]].date()}", flush=True)
    invalid = np.count_nonzero(~np.isfinite(values[present]))
    if invalid:
        raise ValueError(f"{invalid} nonfinite input values within archive")
    return values, present, temperature_path


def lifecycle_dates(events, days_before_onset, days_after_termination=None):
    if days_after_termination is None:
        days_after_termination = days_before_onset
    before = ((events.peak_date.values - events.start.values) / np.timedelta64(1, "D")).astype(int)
    after = ((events.end.values - events.peak_date.values) / np.timedelta64(1, "D")).astype(int)
    assert (before >= 0).all() and (after >= 0).all() and ((before + after) > 0).all()
    step = np.arange(-days_before_onset, (before + after).max() + days_after_termination + 1)
    wanted = step <= (before + after)[:, None] + days_after_termination
    dates = events.start.values[:, None] + step * np.timedelta64(1, "D")
    dates = np.where(wanted, dates, np.datetime64("NaT"))
    rel = step - before[:, None]
    # At a boundary peak, use the valid side's slope for the exterior day.
    left = np.where(before > 0, before, after)[:, None]
    right = np.where(after > 0, after, before)[:, None]
    u = np.where(wanted, rel / np.where(rel < 0, left, right), np.nan)
    for lag in (0, 1):
        ix = days_before_onset + (before + after) * lag
        valid = before > 0 if lag == 0 else after > 0
        np.testing.assert_array_equal(u[np.arange(len(before))[valid], ix[valid]], 2 * lag - 1)
    np.testing.assert_array_equal(u[np.arange(len(before)), before + days_before_onset], 0)
    return dates, u, before, after


def groups_stats(x, y, w, groups):
    """Per-year weighted cross-products for refitting and evaluating both directions."""
    size = x.shape[1]
    gram = np.zeros((len(groups), size, size))
    xy = np.zeros((len(groups), size, 2))
    moments = np.zeros((len(groups), 5))
    for i, rows in enumerate(groups):
        xx, yy, ww = x[rows], y[rows], w[rows]
        xw = xx * ww[:, None]
        gram[i] = xw.T @ xx
        xy[i] = xw.T @ yy
        moments[i] = np.r_[ww.sum(), ww @ yy, ww @ (yy**2)]
    return gram, xy, moments


def combine(stats, weights):
    return tuple((weights @ a.reshape(len(a), -1)).reshape(len(weights), *a.shape[1:])
                 for a in stats)


def fit_draws(gram, xy, blocks, order, base, *, rank_safe=False):
    def solve(matrix, rhs):
        if not rank_safe:
            return np.linalg.solve(matrix, rhs)
        full_rank = np.linalg.matrix_rank(matrix, hermitian=True) == matrix.shape[-1]
        if not full_rank[0]:
            raise ValueError("The original Granger sample is rank deficient")
        result = np.empty_like(rhs)
        result[full_rank] = np.linalg.solve(matrix[full_rank], rhs[full_rank])
        if not full_rank.all():
            print(f"Minimum-norm Granger fits for {(~full_rank).sum()} rank-deficient bootstrap draws", flush=True)
            result[~full_rank] = np.linalg.pinv(matrix[~full_rank], hermitian=True) @ rhs[~full_rank]
        return result

    full = solve(gram, xy)
    restricted = np.zeros_like(full)
    for target in (0, 1):
        keep = np.r_[np.arange(base), blocks[target].ravel()]
        assert len(keep) == base + order * blocks.shape[-1]
        restricted[:, keep, target] = solve(
            gram[:, keep[:, None], keep], xy[:, keep, target, None])[..., 0]
    return full, restricted


def scores(gram, xy, moments, full, restricted):
    def error(beta):
        return (moments[:, 3:] - 2 * np.sum(beta * xy, axis=1)
                + np.sum(beta * (gram @ beta), axis=1))

    sse_full = error(full)
    sse_restricted = error(restricted)
    tss = moments[:, 3:] - moments[:, 1:3]**2 / moments[:, :1]
    assert (tss > 0).all() and (sse_restricted > 0).all() and (sse_full >= 0).all()
    gain = (sse_restricted - sse_full)[:, ::-1]
    return np.stack((gain / tss[:, ::-1], gain / sse_restricted[:, ::-1]), axis=-1)


def bands(draws):
    low, high = np.quantile(draws[1:], [.025, .975], axis=0)
    return draws[0], low, high


def analyze(events, values, u, present, cfg, cohort, order, keep, *, evaluation_bounds=None, evaluation_grid=None,
            rank_safe=False):
    onset_column = cfg.get("days_before_onset", cfg.get("extension_days", 1))
    common = cfg.get("common_targets_from_onset", False)
    support_lag = max(cfg["lag_orders"]) if common else order
    use = np.pad(sliding_window_view(present, support_lag + 1, axis=1).all(axis=-1),
                 ((0, 0), (support_lag, 0)))
    if common:
        use[:, :onset_column] = False
    use &= keep[:, None]
    event, day = np.where(use)
    counts = use.sum(axis=1)
    assert (counts[keep] > 0).all()
    w = 1 / counts[event]
    np.testing.assert_allclose(np.bincount(event, weights=w, minlength=len(keep))[keep], 1.)
    coordinate = u[event, day]
    y = values[event, day].astype("float64")
    lagged = np.stack([values[event, day - lag] for lag in range(1, order + 1)], axis=1).astype("float64")
    assert np.isfinite(y).all() and np.isfinite(lagged).all()
    anchor = pd.DatetimeIndex(events.peak_date.values)
    month = pd.get_dummies(anchor.month.values[event], drop_first=True, dtype=float).to_numpy()
    year = pd.DatetimeIndex(events.start.values).year.to_numpy()[event]
    years = np.unique(year)
    groups = [np.flatnonzero(year == label) for label in years]
    random = np.random.default_rng(cfg["bootstrap_seed"])
    weights = np.vstack([np.ones(len(years)), random.multinomial(
        len(years), np.full(len(years), 1 / len(years)), size=cfg["bootstrap_replicates"])])

    degree = cfg["spline_degree"]
    knots = np.r_[np.repeat(coordinate.min(), degree + 1), cfg["spline_interior_knots"][cohort],
                  np.repeat(coordinate.max(), degree + 1)]
    basis = BSpline.design_matrix(coordinate, knots, degree).toarray()
    n_basis = basis.shape[1]
    control = np.column_stack([basis, month])
    base = control.shape[1]
    lag_columns = (lagged.transpose(0, 2, 1)[..., None] * basis[:, None, None, :]).reshape(len(y), -1)
    x = np.column_stack([control, lag_columns])
    # Scale design columns only as a numerical preconditioner. Report native-unit
    # coefficients and evaluate predictions and R² with the original observations.
    scale = np.sqrt(np.average(x**2, axis=0, weights=w))
    x /= scale
    blocks = np.arange(base, x.shape[1]).reshape(2, order, n_basis)
    gram, xy, moments = combine(groups_stats(x, y, w, groups), weights)
    full, restricted = fit_draws(gram, xy, blocks, order, base, rank_safe=rank_safe)
    assert (scores(gram[:1], xy[:1], moments[:1], full[:1], restricted[:1]) >= -1e-10).all()

    lower, upper = COHORTS[cohort] if evaluation_bounds is None else evaluation_bounds
    evaluate = evaluation_grid
    if evaluate is None:
        evaluate = np.linspace(lower, upper, round((upper - lower) / cfg["evaluation_step"]) + 1)
    evaluation_basis = BSpline.design_matrix(evaluate, knots, degree, extrapolate=True).toarray()
    native = full / scale[None, :, None]
    coeff = np.empty((len(weights), len(evaluate), 2, 2, order))
    for direction in range(2):
        for role, variable in enumerate((direction, 1 - direction)):
            coeff[:, :, direction, role] = np.einsum(
                "dk,rlk->rdl", evaluation_basis, native[:, blocks[variable], 1 - direction])
    coeff[:, (evaluate < coordinate.min()) | (evaluate > coordinate.max())] = np.nan

    local = np.empty((len(weights), len(evaluate), 2, 2))
    support = []
    for i, point in enumerate(evaluate):
        distance = (coordinate - point) / cfg["local_bandwidth"]
        kernel = np.maximum(1 - distance**2, 0)
        rows = kernel > 0
        assert rows.any()
        local_stats = groups_stats(x, y, w * kernel, [ix[rows[ix]] for ix in groups])
        local[:, i] = scores(*combine(local_stats, weights), full, restricted)
        support.append((rows.sum(), np.unique(event[rows]).size, np.unique(year[rows]).size))
    print(f"{cohort}, lag {order}: {keep.sum()} events, {len(event)} target rows, {len(years)} years", flush=True)

    out = xr.Dataset(coords=dict(normalized_day=evaluate, direction=list(DIRECTIONS), role=["cross", "own"],
                                 lag=np.arange(1, order + 1), metric=["incremental", "partial"]))
    panels = [
        ("coefficient", coeff, ("normalized_day", "direction", "role", "lag")),
        ("r2", local, ("normalized_day", "direction", "metric")),
        ("direction_difference", local[:, :, 0] - local[:, :, 1], ("normalized_day", "metric")),
    ]
    if order == 2:
        # Pair the two lags within each bootstrap refit before taking quantiles.
        panels.append(("cross_lag_sum", coeff[:, :, :, 0].sum(axis=-1),
                       ("normalized_day", "direction")))
    if cohort == "interior_peak":
        positive = np.flatnonzero(evaluate > 0)
        negative = len(evaluate) - 1 - positive
        np.testing.assert_allclose(evaluate[positive], -evaluate[negative])
        directional = local[:, :, 0] - local[:, :, 1]
        out = out.assign_coords(phase_distance=evaluate[positive])
        panels.append(("direction_change_across_peak", directional[:, positive] - directional[:, negative],
                       ("phase_distance", "metric")))
    for name, draws, dims in panels:
        for suffix, val in zip(("", "_ci95_low", "_ci95_high"), bands(draws)):
            out[name + suffix] = (dims, val)
    for name, val in zip(("local_rows", "local_events", "local_years"), np.array(support).T):
        out[name] = ("normalized_day", val.astype(int))
    out.attrs.update(cohort=cohort, lag_order=order, events=int(keep.sum()), rows=len(event), clusters=len(years),
                     from_archive_excluded_days=int((~present[keep] & np.isfinite(u[keep])).sum()),
                     target_coordinate_min=float(coordinate.min()), target_coordinate_max=float(coordinate.max()),
                     onset_target_rows=int(use[:, onset_column].sum()),
                     initial_target_offset_from_onset=max(onset_column, support_lag) - onset_column if common
                     else support_lag - onset_column)
    return out


def plot_pair(ax, source, key, x, color, label=None, factor=1):
    ax.fill_between(x, factor * source[key + "_ci95_low"], factor * source[key + "_ci95_high"],
                    color=color, alpha=.17, linewidth=0)
    ax.plot(x, factor * source[key], color=color, linewidth=1.45, label=label)


def format_axis(ax, bounds, cohort, endpoint_labels=None):
    ax.axhline(0, color=".62", linewidth=.65)
    if cohort != "all_events":
        ax.axvline(0, color=".55", linewidth=.65, linestyle=":")
    ax.set_xlim(*bounds)
    ticks = [-1, 0, 1] if cohort == "interior_peak" else list(bounds)
    tick_names = {"interior_peak": ["Onset", "Peak", "Termination"],
                  "peak_at_onset": ["Onset / peak", "Termination"],
                  "peak_at_termination": ["Onset", "Peak / termination"],
                  "all_events": ["Onset", "Termination"]}
    ax.set_xticks(ticks, tick_names[cohort] if endpoint_labels is None else endpoint_labels)


def draw_event_days(ax, model, *, mirrored=False, label_fontsize=8):
    count_axis = ax.twinx()
    count_axis.set_zorder(ax.get_zorder() - 1)
    ax.patch.set_visible(False)
    width = 0.80 * float(np.diff(model.normalized_day.values).min())
    if mirrored:
        x = model.phase_distance.values
        before = model.local_rows.sel(normalized_day=-x, method="nearest")
        after = model.local_rows.sel(normalized_day=x, method="nearest")
        handles = [
            count_axis.bar(x - width / 4, before, width / 2, color=".88", linewidth=0, label="Before peak"),
            count_axis.bar(x + width / 4, after, width / 2, color=".75", linewidth=0, label="After peak"),
        ]
    else:
        count_axis.bar(model.normalized_day, model.local_rows, width, color=".85", linewidth=0)
        handles = []
    count_axis.set_ylim(0, 1.08 * float(model.local_rows.max()))
    count_axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    count_axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    count_axis.set_ylabel("Event-days", color=".45", fontsize=label_fontsize)
    count_axis.tick_params(axis="y", colors=".45", labelsize=8)
    count_axis.spines["right"].set_color(".65")
    return handles


def draw_predictive_gain_panel(ax, model, metric, cohort, bounds, *, difference=False,
                               show_event_days=False, event_days_fontsize=8, endpoint_labels=None):
    source = model.sel(metric=metric)
    if difference:
        plot_pair(ax, source, "direction_difference", model.normalized_day, COLORS[0], factor=100)
    else:
        for d, color in enumerate(COLORS):
            plot_pair(ax, source.isel(direction=d), "r2", model.normalized_day, color, LABELS[d], 100)
        ax.legend(frameon=False, fontsize=8)
    ax.set(title=f"{metric.capitalize()} R² · order {model.attrs['lag_order']}",
           ylabel="Direction difference (pp)" if difference else "Local R² (%)")
    if show_event_days:
        draw_event_days(ax, model, label_fontsize=event_days_fontsize)
    format_axis(ax, bounds, cohort, endpoint_labels)


def draw_predictive_gain(cohort, fitted, output, prefix="", *, difference=False, show_event_days=False,
                         event_days_fontsize=8, evaluation_bounds=None, endpoint_labels=None):
    bounds = COHORTS[cohort] if evaluation_bounds is None else evaluation_bounds
    title = cohort.replace("_", " ").capitalize()
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6), sharex=True, layout="constrained")
    for row, model in enumerate(fitted):
        for j, metric in enumerate(("incremental", "partial")):
            ax = axes[row, j]
            draw_predictive_gain_panel(ax, model, metric, cohort, bounds, difference=difference,
                                       show_event_days=show_event_days, event_days_fontsize=event_days_fontsize,
                                       endpoint_labels=endpoint_labels)
    subtitle = "LWA → T2m minus T2m → LWA" if difference else "Local predictive gain"
    fig.suptitle(f"{title} · {subtitle} · 95% intervals")
    fig.savefig(output / (f"{prefix}direction_difference.png" if difference else f"{prefix}local_r2.png"), dpi=DPI)
    plt.close(fig)


def draw_order2_partial_r2(model, cohort, output, *, show_event_days=True):
    grid = model.normalized_day.values
    stride = round(ORDER2_PARTIAL_R2_PLOT_STEP / (grid[1] - grid[0]))
    model = model.isel(normalized_day=slice(None, None, stride))
    np.testing.assert_allclose(model.normalized_day.values[[0, -1]], grid[[0, -1]])
    np.testing.assert_allclose(np.diff(model.normalized_day), ORDER2_PARTIAL_R2_PLOT_STEP)

    fig, ax = plt.subplots(figsize=ORDER2_PARTIAL_R2_FIGSIZE, layout="constrained")
    draw_predictive_gain_panel(ax, model, "partial", cohort, COHORTS[cohort],
                               show_event_days=show_event_days,
                               event_days_fontsize=ORDER2_PARTIAL_R2_EVENT_DAYS_FONTSIZE)
    ax.set_ylabel("Local partial R² (%)")
    fig.savefig(output, dpi=DPI)
    plt.close(fig)


def draw(cohort, fitted, output, prefix="", *, show_event_days=False, evaluation_bounds=None,
         endpoint_labels=None, local_r2_event_days_fontsize=8, local_r2_order2_only=False):
    bounds = COHORTS[cohort] if evaluation_bounds is None else evaluation_bounds
    title = cohort.replace("_", " ").capitalize()
    for role in ("cross", "own"):
        fig, axes = plt.subplots(2, 2, figsize=(9.5, 6), sharex=True, layout="constrained")
        for row, model in enumerate(fitted):
            for d, ax in enumerate(axes[row]):
                source = model.isel(direction=d).sel(role=role)
                for k, color in zip(model.lag.values, COLORS):
                    plot_pair(ax, source.sel(lag=k), "coefficient", model.normalized_day, color, f"Lag {k}")
                if role == "cross" and "cross_lag_sum" in model:
                    plot_pair(ax, source, "cross_lag_sum", model.normalized_day, LAG_SUM_COLOR, "Lag 1 + Lag 2")
                ax.set_title(f"{LABELS[d]} · order {model.attrs['lag_order']}")
                ax.set_ylabel(("K per m²", "m² per K")[d] if role == "cross" else "Own-lag coefficient")
                if role == "cross":
                    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
                if show_event_days:
                    draw_event_days(ax, model)
                format_axis(ax, bounds, cohort, endpoint_labels)
                ax.legend(frameon=False, fontsize=8)
        fig.suptitle(f"{title} · {role.capitalize()} lag coefficients · 95% intervals")
        fig.savefig(output / f"{prefix}{role}_lag_coefficients.png", dpi=DPI)
        plt.close(fig)

    if local_r2_order2_only:
        order2, = (model for model in fitted if model.attrs["lag_order"] == 2)
        draw_order2_partial_r2(order2, cohort, output / f"Fig3_{prefix}local_r2.png",
                               show_event_days=show_event_days)
    else:
        draw_predictive_gain(cohort, fitted, output, prefix, show_event_days=show_event_days,
                             evaluation_bounds=evaluation_bounds, endpoint_labels=endpoint_labels,
                             event_days_fontsize=local_r2_event_days_fontsize)
    draw_predictive_gain(cohort, fitted, output, prefix, difference=True, show_event_days=show_event_days,
                         evaluation_bounds=evaluation_bounds, endpoint_labels=endpoint_labels)

    if cohort == "interior_peak":
        fig, axes = plt.subplots(2, 2, figsize=(9.5, 6), sharex=True, layout="constrained")
        for row, model in enumerate(fitted):
            for j, metric in enumerate(("incremental", "partial")):
                ax = axes[row, j]
                plot_pair(ax, model.sel(metric=metric), "direction_change_across_peak",
                          model.phase_distance, COLORS[1], factor=100)
                ax.axhline(0, color=".62", linewidth=.65)
                ax.set(title=f"{metric.capitalize()} R² · order {model.attrs['lag_order']}",
                       ylabel="Change in direction difference (pp)")
                if show_event_days:
                    handles = draw_event_days(ax, model, mirrored=True)
                    if row == 0 and j == 0:
                        ax.legend(handles=handles, frameon=False, fontsize=8)
        fig.supxlabel("Equal normalized distance before and after the peak")
        fig.suptitle("Change in relative predictive strength across the peak · 95% intervals")
        fig.savefig(output / f"{prefix}direction_change_across_peak.png", dpi=DPI)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    ridge = source_config(cfg["ridge_source_config"])
    lwa = source_config(cfg["lwa_source_config"])
    scope = ridge["output"]["directory"].replace("JRA3Q_", "JRA3Q_NH_", 1)
    figures = ROOT / "figs/AGUA_analysis" / scope / cfg["output_directory"]
    numeric = Path(lwa["input"]["scratch_root"]) / "AGUA_analysis" / scope / cfg["output_directory"]
    cohort_file = numeric / cfg["cohort_catalogue"]
    with xr.open_dataset(cohort_file) as ds:
        events = ds.load()
    assert ((events.start < events.peak_date) & (events.peak_date < events.end)).all()

    before_onset = cfg["days_before_onset"]
    dates, u, _, _ = lifecycle_dates(events, before_onset, cfg["days_after_termination"])
    np.testing.assert_array_equal(dates[:, before_onset], events.start.values)
    calendar = pd.date_range(ridge["time"]["start"], ridge["time"]["end"])
    values, present, source = sample_box_dates(events, calendar, dates, cfg, lwa)
    np.testing.assert_array_equal(present, np.isfinite(u) & (dates >= calendar[0]) & (dates <= calendar[-1]))
    print("Archive-excluded event-days:", int(((~present) & np.isfinite(u)).sum()), flush=True)

    figures.mkdir(parents=True, exist_ok=True)
    keep = np.ones(events.sizes["event_id"], dtype=bool)
    cohort = "interior_peak"
    prefix = f"{cfg['flat_output_prefix']}{cohort}_"
    with TemporaryDirectory(dir=figures) as figure_stage, TemporaryDirectory(dir=numeric) as data_stage:
        plotted = Path(figure_stage)
        fitted = []
        for order in cfg["lag_orders"]:
            out = analyze(events, values, u, present, cfg, cohort, order, keep)
            out.attrs.update({key: str(value) for key, value in cfg.items() if key not in out.attrs})
            out.attrs.update(temperature_source=source, cohort_source=str(cohort_file))
            out.to_netcdf(Path(data_stage) / f"{prefix}order{order}.nc")
            fitted.append(out)
        draw(cohort, fitted, plotted, prefix, show_event_days=True, local_r2_order2_only=True)
        for staged, destination in ((Path(data_stage), numeric), (plotted, figures)):
            for path in staged.iterdir():
                path.replace(destination / path.name)
    print(figures, flush=True)
    print(numeric, flush=True)


if __name__ == "__main__":
    main()
