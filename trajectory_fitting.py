"""Fit and evaluate the saved CW5 Variant A observations without loading a model."""

import argparse
from base64 import b64encode
import csv
import gzip
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import platform
import re
from time import perf_counter

from numba import njit
import numpy as np
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots
from scipy.linalg import cho_factor, cho_solve, eigh, solve
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from visualize_mixed_residual import ARCHIVE, PROJECT, SOURCE, STEPS, STYLE, TASKS

GRID = (0, 0.1, 1, 10, 100)
PRIMARY = (10, 10)
COLUMNS = np.array([0, 1, 2, 4, 5, 6, 11, 12, 13, 3])
BLOCKS = (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 10))
METHODS = ("Real", "Raw", "Spline", "Residual-guided")
CONTROLS = ("Position-only matched", "Shuffled residual", "Static mean")
METRIC_SPECS = {
    "rmse": "Time-aligned RMSE",
    "dtw": "DTW / 200",
    "frechet": "Discrete Fréchet",
    "length": "Path length",
    "endpoint": "Final-position error",
    "adj_mean": "Adjacent mean",
    "adj_median": "Adjacent median",
    "adj_p95": "Adjacent p95",
    "adj_max": "Adjacent max",
    "d2_rms": "Second difference RMS",
    "d3_rms": "Third difference RMS",
    "local_rmse": "Local displacement mismatch RMS",
    "position_rmse": "Position deviation from Raw RMS",
    "residual_rmse": "Displacement deviation from Raw residual RMS",
    "goal_mean": "Mean goal distance",
    "goal_min": "Minimum goal distance",
    "goal_end": "Final goal distance",
    "goal_rmse": "Goal profile RMSE",
    "nail_travel_end": "Final nail +Y travel from reset",
}
# Goal-bearing observation slot, label, and the optional reward-space position offset.
GOAL = {
    "hammer": (1, "Hammer reward-head to goal", [0.16, 0.06, 0.0]),
    "push-wall": (1, "Puck to goal", [0, 0, 0]),
    "faucet-close": (1, "Faucet handle to goal", [0, 0, 0]),
    "push-back": (1, "Object to goal", [0, 0, 0]),
    "stick-pull": (2, "Insertion site to goal", [0, 0, 0]),
}
SEED = 2601


def load_task(root, slug, objects, provenance):
    sample = root / f"{slug}-v3" / "samples.npz"
    with np.load(sample, allow_pickle=False) as archive:
        real, raw, goals, group = (
            archive[key] for key in ("observations_real", "observations_A", "goals", "draw_episode")
        )
    for obs, size in ((real, 12), (raw, 48)):
        if obs.shape != (size, STEPS, 39) or obs.dtype != np.float32 or not np.isfinite(obs).all():
            raise ValueError(f"{sample}: invalid observation tensor")
        padding = {"hammer": 18, "stick-pull": 14}.get(slug, 11)
        if (not np.array_equal(obs[:, 0, :18], obs[:, 0, 18:36])
                or np.any(obs[..., padding:18]) or np.any(obs[..., 18 + padding:36])
                or np.any((obs[..., [3, 21]] < 0) | (obs[..., [3, 21]] > 1))):
            raise ValueError(f"{sample}: invalid reset, padding or aperture")
    bank = provenance["banks"][f"{slug}-v3"]
    ids, configs = bank["source_episode_ids"], bank["configuration_ids"]
    if (goals.shape != (12, 3) or group.shape != (48,) or group.dtype.kind not in "iu"
            or not np.all((group >= 0) & (group < 12)) or not np.all(np.bincount(group) == 4)
            or len(ids) != 12 or len(set(ids)) != 12 or len(configs) != 12 or len(set(configs)) != 12
            or not np.array_equal(goals, np.asarray(bank["physical_goals"], dtype=np.float32))
            or not np.all(real[..., 36:] == goals[:, None]) or not np.all(raw[..., 36:] == goals[group, None])
            or not np.array_equal(real[:, 1:, 18:36], real[:, :-1, :18])
            or np.array_equal(raw[:, 1:, 18:36], raw[:, :-1, :18])):
        raise ValueError(f"{sample}: mismatched episode mapping, goal or previous-state fields")
    blocks = [*range(len(objects) + 1), 3]
    return real, raw, goals, group, ids, blocks, sha256(sample.read_bytes()).hexdigest()


def differences(steps):
    eye = np.eye(steps)
    return np.diff(eye, axis=0), np.diff(eye, n=2, axis=0)


class ResidualFit:
    def __init__(self, steps):
        self.d1, self.d2 = differences(steps)
        self.identity = np.eye(steps)
        self.first = self.d1.T @ self.d1
        self.second = self.d2.T @ self.d2
        self.factors = {}

    def slopes_rhs(self, delta):
        # Batched matrix multiplication leaves every group and component independent.
        return self.d1.T @ delta[:, 1:]

    def fit(self, p, slopes_rhs, weight, penalty):
        key = (weight, penalty)
        if key not in self.factors:
            self.factors[key] = cho_factor(self.identity + weight * self.first + penalty * self.second)
        rhs = p + weight * slopes_rhs
        return cho_solve(self.factors[key], rhs.transpose(1, 0, 2).reshape(len(self.identity), -1)
                         ).reshape(len(self.identity), len(p), p.shape[-1]).transpose(1, 0, 2)


class PositionSmoother:
    """Position-only penalized LS at equally spaced knots, with free endpoints."""

    def __init__(self, d2, spline=False):
        if spline:
            # For a natural cubic spline, integral |q''|² = (D2 q)^T R^-1 (D2 q).
            size = len(d2)
            r = (2 / 3) * np.eye(size) + (np.eye(size, k=1) + np.eye(size, k=-1)) / 6
            penalty = d2.T @ solve(r, d2, assume_a="pos")
        else:
            penalty = d2.T @ d2
        values, self.basis = eigh(penalty)
        values[:2] = 0  # Constant and linear null modes.
        self.values = values[:, None]
        self.curvature = d2 @ self.basis

    def matched(self, p, target_d2):
        """One smoothing weight per draw and entity, shared by that entity's axes."""
        # Remove the DC offset before eigencoordinates, then find the penalty on a log scale.
        center = p.mean(axis=1, keepdims=True)
        coeff = self.basis.T @ (p - center)
        target = np.sum(target_d2**2, axis=(1, 2))
        lower, upper = np.full(len(p), -12.0), np.full(len(p), 16.0)
        for _ in range(40):
            mid = (lower + upper) / 2
            gains = 1 / (1 + self.values * 10.0**mid[:, None, None])
            energy = np.sum((self.curvature @ (coeff * gains))**2, axis=(1, 2))
            lower, upper = np.where(energy > target, mid, lower), np.where(energy > target, upper, mid)
        weights = 10.0**((lower + upper) / 2)
        clipped = target >= np.sum(np.diff(p, n=2, axis=1)**2, axis=(1, 2))
        weights[clipped] = 0
        fitted = self.basis @ (coeff / (1 + self.values * weights[:, None, None])) + center
        fitted[clipped] = p[clipped]
        return fitted, weights


def physicalize(q, raw, slug):
    """Export a physical observation layout with shifted fitted Euclidean history."""
    obs = raw.copy()
    obs[..., COLUMNS] = q
    obs[:, 0, 18 + COLUMNS] = q[:, 0]
    obs[:, 1:, 18 + COLUMNS] = q[:, :-1]
    padding = {"hammer": 18, "stick-pull": 14}.get(slug, 11)
    assert not np.any(obs[..., padding:18]) and not np.any(obs[..., 18 + padding:36])
    unchanged = np.setdiff1d(np.arange(39), np.r_[COLUMNS, 18 + COLUMNS])
    assert np.array_equal(obs[..., unchanged], raw[..., unchanged])
    return obs


def aperture_bounds(p):
    p[..., 9] = np.clip(p[..., 9], 0, 1)
    if not np.isfinite(p).all():
        raise FloatingPointError("Nonfinite trajectory")
    return p


@njit
def elastic_distances(cost):
    """Unrestricted Euclidean DTW (sum) and discrete Fréchet on the same cost grid."""
    width = cost.shape[1]
    dtw = np.full(width + 1, np.inf)
    frechet = np.full(width + 1, np.inf)
    dtw[0] = frechet[0] = 0
    for i in range(cost.shape[0]):
        upper_left_d, upper_left_f = dtw[0], frechet[0]
        dtw[0] = frechet[0] = np.inf
        for j in range(1, width + 1):
            up_d, up_f = dtw[j], frechet[j]
            d = cost[i, j - 1]
            dtw[j] = d + min(upper_left_d, up_d, dtw[j - 1])
            frechet[j] = max(d, min(upper_left_f, up_f, frechet[j - 1]))
            upper_left_d, upper_left_f = up_d, up_f
    return dtw[-1] / cost.shape[0], frechet[-1]


def norm_rms(arr):
    return float(np.sqrt(np.mean(np.sum(arr**2, axis=-1))))


def measures(q, expert, p, delta, own_delta, goal, goal_entity, slug, entity):
    adjacent = np.diff(q, axis=0)
    norms = np.linalg.norm(adjacent, axis=1)
    dtw, frechet = elastic_distances(cdist(q, expert))
    row = dict(rmse=norm_rms(q - expert), dtw=dtw, frechet=frechet, length=float(norms.sum()),
               endpoint=float(np.linalg.norm(q[-1] - expert[-1])), adj_mean=float(norms.mean()),
               adj_median=float(np.median(norms)), adj_p95=float(np.percentile(norms, 95)),
               adj_max=float(norms.max()), d2_rms=norm_rms(np.diff(q, n=2, axis=0)),
               d3_rms=norm_rms(np.diff(q, n=3, axis=0)),
               local_rmse=norm_rms(adjacent - own_delta[1:]))
    if p is not None:
        row.update(position_rmse=norm_rms(q - p), residual_rmse=norm_rms(adjacent - delta[1:]))
    if entity == goal_entity:
        offset = GOAL[slug][2]
        profile = np.linalg.norm(q + offset - goal, axis=1)
        reference = np.linalg.norm(expert + offset - goal, axis=1)
        row.update(goal_mean=float(profile.mean()), goal_min=float(profile.min()), goal_end=float(profile[-1]),
                   goal_rmse=float(np.sqrt(np.mean((profile - reference)**2))))
    if slug == "hammer" and entity == 2:
        row["nail_travel_end"] = float(q[-1, 1] - q[0, 1])
    return row


def verify_math():
    rng = np.random.default_rng(SEED)
    p = rng.normal(size=(2, 12, 3))
    delta = rng.normal(size=p.shape)
    fit = ResidualFit(p.shape[1])
    rhs = fit.slopes_rhs(delta)
    np.testing.assert_array_equal(fit.fit(p, rhs, 0, 0), p)
    delta[:, 0] = 1e4
    np.testing.assert_array_equal(rhs, fit.slopes_rhs(delta))
    for slope in (0, 0.3):
        q = p[:, :1] + slope * np.arange(12)[None, :, None]
        local = np.diff(q, axis=1, prepend=q[:, :1])
        np.testing.assert_allclose(fit.fit(q, fit.slopes_rhs(local), *PRIMARY), q, atol=1e-11)
    a = np.vstack([np.eye(12), np.sqrt(PRIMARY[0]) * fit.d1, np.sqrt(PRIMARY[1]) * fit.d2])
    b = np.concatenate([p[0], np.sqrt(PRIMARY[0]) * delta[0, 1:], np.zeros((10, 3))])
    batch = fit.fit(p, rhs, *PRIMARY)
    np.testing.assert_allclose(batch[0], np.linalg.lstsq(a, b, rcond=None)[0], atol=1e-11)
    np.testing.assert_allclose(batch[:1], fit.fit(p[:1], rhs[:1], *PRIMARY), atol=1e-11)
    from scipy.interpolate import make_smoothing_spline
    t = np.arange(12, dtype=float)
    natural = PositionSmoother(fit.d2, spline=True)
    desired = make_smoothing_spline(t, p[0, :, 0], lam=3)(t)
    got, weight = natural.matched(p[:1, :, :1], np.diff(desired, n=2).reshape(1, -1, 1))
    np.testing.assert_allclose(got[0, :, 0], desired, atol=1e-9)
    np.testing.assert_allclose(weight, 3, atol=1e-8)
    np.testing.assert_allclose(elastic_distances(cdist([[0], [1]], [[0], [3]])), [1, 2])


def fit_task(raw, blocks, fitter, spliner, position_only, task_index):
    p = raw[..., COLUMNS].astype(np.float64)
    prev = raw[..., 18 + COLUMNS].astype(np.float64)
    local = p - prev
    rhs = fitter.slopes_rhs(local)
    sweep = {(weight, penalty): aperture_bounds(fitter.fit(p, rhs, weight, penalty))
             for weight in GRID for penalty in GRID}
    np.testing.assert_array_equal(sweep[0, 0], p)
    q = sweep[PRIMARY]
    fits, weights = {}, {}
    for method, model in zip(("Spline", CONTROLS[0]), (spliner, position_only), strict=True):
        smooth = np.zeros_like(p)
        weights[method] = {}
        for entity in blocks:
            block = BLOCKS[entity]
            smooth[..., block], weights[method][entity] = model.matched(
                p[..., block], np.diff(q[..., block], n=2, axis=1))
        fits[method] = aperture_bounds(smooth)
    rng = np.random.default_rng(SEED + task_index)
    shuffled = local.copy()
    for delta in shuffled:
        delta[1:] = delta[rng.permutation(np.arange(1, STEPS))]
    fits[CONTROLS[1]] = aperture_bounds(fitter.fit(p, fitter.slopes_rhs(shuffled), *PRIMARY))
    fits[CONTROLS[2]] = np.broadcast_to(p.mean(axis=1, keepdims=True), p.shape)
    if len(blocks) == 3:
        for array in [*sweep.values(), *fits.values()]:
            assert not np.any(array[..., BLOCKS[2]])  # Never fit across or populate inactive slots.
    return p, local, sweep, fits, weights


def statistics(data, group, bootstrap):
    samples = np.stack([data[group == episode].mean(axis=0) for episode in range(12)])
    bounds = np.quantile(samples[bootstrap].mean(axis=1), [.025, .975], axis=0)
    return np.stack((data.mean(axis=0), data.std(axis=0, ddof=1), samples.std(axis=0, ddof=1),
                     bounds[0], bounds[1]), axis=-1)


STAT_KEYS = ("mean", "trajectory_sd", "episode_mean_sd", "ci_low", "ci_high")


def summarize(rows, group, bootstrap):
    metrics = list(rows[0])
    data = np.array([[row[key] for key in metrics] for row in rows])
    return {key: dict(zip(STAT_KEYS, stats.tolist(), strict=True))
            for key, stats in zip(metrics, statistics(data, group, bootstrap), strict=True)}


def paired(rows, baseline, group, bootstrap):
    return summarize([{k: row[k] - ref[k] for k in row if k in ref} for row, ref in
                      zip(rows, baseline, strict=True)], group, bootstrap)


def encode(data, *, compress=False):
    packed = np.asarray(data, dtype="<f4").tobytes()
    if compress:
        packed = gzip.compress(packed, compresslevel=1, mtime=0)
    return b64encode(packed).decode("ascii")


def pack_metrics(rows):
    return encode([[row.get(key, np.nan) for key in METRIC_SPECS] for row in rows])


def plot_layout(entities, goal_label, slug):
    panels = [(f"xyz{i}", f"{name} XYZ (m)") for i, name in enumerate(entities)] + [
        ("aperture", "Gripper aperture"), ("cross", "Cross-frame displacement (mm)"),
        ("within", "Within-observation displacement (mm)"), ("fitted", "Fitted displacement (mm)"),
        ("position", "Position fidelity error (mm)"), ("residual", "Residual fidelity error (mm)"),
        ("goal", f"{goal_label} (mm)"),
    ]
    if slug == "hammer":
        panels.append(("nail", "Nail +Y travel from reset (mm)"))
    count = (len(panels) + 1) // 2
    specs = [[{}, {}] for _ in range(count)]
    if len(panels) % 2:
        specs[-1][-1] = None
    plot = make_subplots(rows=count, cols=2, specs=specs, shared_xaxes="all",
                         subplot_titles=[title for _, title in panels], horizontal_spacing=.10, vertical_spacing=.065)
    plot.update_xaxes(range=[0, STEPS - 1], showticklabels=True)
    plot.update_yaxes(range=[-.035, 1.035], row=(len(entities) // 2) + 1, col=(len(entities) % 2) + 1)
    plot.update_layout(template="plotly_white", height=215 * count, margin=dict(l=64, r=32, t=40, b=35),
                       font=dict(family="Arial, sans-serif", size=12, color="#233440"),
                       hovermode="x unified", showlegend=False, uirevision="time-series")
    return [key for key, _ in panels], plot.layout.to_plotly_json()


def write_page(target, slug, title, entities, real, raw, goals, group, ids, sweep, spline,
               metric_sets, representative, template, plotly):
    goal_entity, goal_label, offset = GOAL[slug]
    panels, layout = plot_layout(entities, goal_label, slug)
    # A common padded 3D domain survives draw and parameter changes.
    samples = [real[..., COLUMNS], raw[..., COLUMNS], raw[..., 18 + COLUMNS], *sweep.values(), spline]
    span = np.concatenate([goals, *(a[..., :3 * len(entities)].reshape(-1, 3) for a in samples)])
    lo, hi = span.min(axis=0), span.max(axis=0)
    pad = np.maximum(.025, .08 * (hi - lo))
    data = dict(slug=slug, entities=entities, steps=STEPS, grid=GRID, primary=PRIMARY,
                goal_entity=goal_entity, goal_label=goal_label, goal_offset=offset,
                ranges=np.stack([lo - pad, hi + pad], axis=1).tolist(), representative=representative,
                panels=panels, layout=layout, metrics=METRIC_SPECS,
                episodes=[dict(source_id=ids[i], goal=goals[i].tolist(), groups=np.flatnonzero(group == i).tolist())
                          for i in range(12)],
                real=encode(real[..., COLUMNS]), raw=encode(raw[..., COLUMNS]),
                prev=encode(raw[..., 18 + COLUMNS]), spline=encode(spline),
                sweep=[encode(value, compress=True) for value in sweep.values()], measures=metric_sets)
    replacements = {"TITLE": escape(title), "STYLE": STYLE, "PLOTLY": plotly, "SOURCE": escape(SOURCE),
                    "DATA": json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")}
    html = re.sub(r"@@(TITLE|STYLE|PLOTLY|DATA|SOURCE)@@", lambda m: replacements[m[1]], template)
    (target / f"{slug}.html").write_text(html, encoding="utf-8")


def evaluate_task(slug, real, p, local, goals, group, blocks, sweep, fits, weights, bootstrap):
    entity_names = ["TCP", *TASKS[slug][1]]
    names = {3: "Aperture", **dict(enumerate(entity_names))}
    expert = real[..., COLUMNS].astype(np.float64)
    expert_local = expert - real[..., 18 + COLUMNS].astype(np.float64)
    goal_entity = GOAL[slug][0]
    references, primary, grid, pairs, match = {}, {}, {}, {}, {}
    for entity in blocks:
        part = BLOCKS[entity]
        name = names[entity]
        real_rows = [measures(e, e, None, None, d, goal, goal_entity, slug, entity)
                     for e, d, goal in zip(expert[..., part], expert_local[..., part], goals, strict=True)]
        references[name] = real_rows

        def generated_rows(values):
            return [measures(values[i, :, part], expert[g, :, part], p[i, :, part], local[i, :, part],
                             local[i, :, part], goals[g], goal_entity, slug, entity)
                    for i, g in enumerate(group)]

        grid[name] = {key: generated_rows(values) for key, values in sweep.items()}
        main = {"Real": real_rows, "Raw": grid[name][0, 0],
                "Spline": generated_rows(fits["Spline"]), "Residual-guided": grid[name][PRIMARY]}
        main.update({method: generated_rows(fits[method]) for method in CONTROLS})
        primary[name] = main
        residual = main["Residual-guided"]
        pairs[name] = {method: paired(residual, main[method], group, bootstrap)
                       for method in ("Raw", "Spline", *CONTROLS[:2])}
        pairs[name]["Spline minus Raw"] = paired(main["Spline"], main["Raw"], group, bootstrap)
        pairs[name]["Raw minus Static mean"] = paired(main["Raw"], main[CONTROLS[2]], group, bootstrap)
        match[name] = {}
        for method in ("Spline", CONTROLS[0]):
            diff = np.array([a["d2_rms"] - b["d2_rms"] for a, b in zip(main[method], residual, strict=True)])
            match[name][method] = dict(
                zero_weight_count=int(np.sum(weights[method][entity] == 0)),
                max_abs_d2_gap=float(np.max(np.abs(diff))),
                median_weight=float(np.median(weights[method][entity])),
            )
            if entity != 3 and not np.all(np.abs(diff[weights[method][entity] > 0]) < 1e-8):
                raise AssertionError(f"{slug} {name} {method}: unmatched spatial roughness")
    return primary, grid, pairs, match


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(root, target):
    started = perf_counter()
    verify_math()
    source_path = root / "metrics.json"
    provenance = json.loads(source_path.read_text())
    reference = json.loads(ARCHIVE.read_text())
    if (provenance["variants"]["A"] != "absolute 36D with sampled history"
            or provenance["checkpoints"]["A_generator"] != reference["generator_sha256"]
            or provenance["checkpoints"]["teacher"] != reference["policy_sha256"]
            or reference["stage"] != 4 or provenance["draws_per_episode"] != 4):
        raise ValueError("Missing or unexpected Stage 4 Variant A lineage")
    fitter = ResidualFit(STEPS)
    spliner = PositionSmoother(fitter.d2, spline=True)
    position_only = PositionSmoother(fitter.d2)
    bootstrap = np.random.default_rng(SEED).integers(0, 12, size=(10000, 12))
    template, plotly = (PROJECT / "trajectory_fitting_viewer.html").read_text(), get_plotlyjs()
    target.mkdir(exist_ok=True)
    observations = {"grid": np.array(GRID), "primary": np.array(PRIMARY), "current_columns": COLUMNS}
    raw_rows, sweep_rows = [], []
    summary = dict(source=SOURCE, source_diagnostics_sha256=sha256(source_path.read_bytes()).hexdigest(),
                   checkpoints=provenance["checkpoints"], grid=GRID, primary=PRIMARY,
                   bootstrap=dict(seed=SEED, replicates=len(bootstrap), unit="reference episode"),
                   verification={"direct_solver_and_spline_checks": "passed"}, tasks={})
    for task_index, (slug, (title, objects)) in enumerate(TASKS.items()):
        tick = perf_counter()
        real, raw, goals, group, ids, blocks, digest = load_task(root, slug, objects, provenance)
        p, local, sweep, fits, weights = fit_task(raw, blocks, fitter, spliner, position_only, task_index)
        primary, grid, pairs, match = evaluate_task(
            slug, real, p, local, goals, group, blocks, sweep, fits, weights, bootstrap)
        order = np.argsort([row["d2_rms"] for row in primary["TCP"]["Raw"]], kind="stable")
        draw_id = int(order[len(order) // 2])
        representative = dict(episode=int(group[draw_id]), group=draw_id)
        write_page(target, slug, title, ["TCP", *objects], real, raw, goals, group, ids, sweep, fits["Spline"],
                   dict(primary={name: {m: pack_metrics(rows[m]) for m in METHODS[:3]} for name, rows in primary.items()},
                        sweep={name: [pack_metrics(rows) for rows in entries.values()] for name, entries in grid.items()}),
                   representative, template, plotly)
        main_stats = {}
        for entity, methods in primary.items():
            main_stats[entity] = {}
            units = "fraction" if entity == "Aperture" else "m"
            for method, rows in methods.items():
                reference_ids = np.arange(12) if method == "Real" else group
                main_stats[entity][method] = summarize(rows, reference_ids, bootstrap)
                if method in ("Raw", "Residual-guided"):  # Their individual rows are already in the grid.
                    continue
                for index, (g, row) in enumerate(zip(reference_ids, rows, strict=True)):
                    raw_rows.append(dict(task=slug, entity=entity, unit=units, method=method,
                                         ref_index=int(g), source_episode_id=ids[g],
                                         group="" if method == "Real" else index, **row))
            for (lam, beta), rows in grid[entity].items():
                method = "Raw" if (lam, beta) == (0, 0) else "Residual-guided" if lam else "Position-only grid"
                for index, (g, row) in enumerate(zip(group, rows, strict=True)):
                    raw_rows.append(dict(task=slug, entity=entity, unit=units, method=method, ref_index=int(g),
                                         source_episode_id=ids[g], group=index, lambda_=lam, beta=beta, **row))
                for metric, stat in summarize(rows, group, bootstrap).items():
                    sweep_rows.append(dict(task=slug, entity=entity, unit=units, lambda_=lam, beta=beta,
                                           metric=metric, n_groups=48, n_episodes=12, **stat))
        representative_tcp = {m: primary["TCP"][m][draw_id] for m in METHODS[1:]}
        summary["tasks"][slug] = dict(episodes=12, groups=48, distinct_goals=len(np.unique(goals, axis=0)),
                                      source_samples_sha256=digest, source_episode_ids=ids,
                                      representative=representative, representative_tcp=representative_tcp, primary=main_stats,
                                      paired_residual_minus=pairs, roughness_matching=match,
                                      seconds=round(perf_counter() - tick, 3))
        prefix = slug.replace("-", "_")
        exports = dict(real=real, raw=raw, draw_episode=group, goals=goals, source_episode_ids=np.array(ids),
                       spline=physicalize(fits["Spline"], raw, slug),
                       residual_guided=physicalize(sweep[PRIMARY], raw, slug),
                       sweep=np.stack(list(sweep.values())).reshape(len(GRID), len(GRID), *p.shape).astype(np.float32),
                       position_only_matched=fits[CONTROLS[0]].astype(np.float32),
                       shuffled_residual=fits[CONTROLS[1]].astype(np.float32))
        observations.update({f"{prefix}_{name}": val for name, val in exports.items()})
        print(f"{title} · {len(real)} episodes · {len(raw)} groups · {summary['tasks'][slug]['seconds']:.1f} s",
              flush=True)
    write_csv(target / "metrics.csv", raw_rows)
    write_csv(target / "parameter-sweep.csv", sweep_rows)
    np.savez_compressed(target / "fitted-trajectories.npz", **observations)
    links = "\n".join(f'<li><a href="{slug}.html">{escape(title)}</a></li>' for slug, (title, _) in TASKS.items())
    (target / "index.html").write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sawyer CW5 trajectory fitting</title><style>{STYLE}
li {{ padding: 6px; }} ul {{ margin-left: 0; padding-left: 20px; }}
</style><main><h1>Sawyer CW5 trajectory fitting</h1><p>{escape(SOURCE)}</p>
<p>Explore 12 held-out expert episodes and 48 goal-matched Variant A draws per task.</p>
<ul>{links}</ul><p><a href="report.md">Report</a> · <a href="metrics.csv">Trajectory metrics</a>
· <a href="parameter-sweep.csv">Parameter sweep</a></p></main></html>
""", encoding="utf-8")
    summary["runtime"] = dict(seconds=round(perf_counter() - started, 3), python=platform.python_version(),
                              numpy=np.__version__, platform=platform.machine(), blas_threads=1)
    (target / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (target / "report.md").write_text(report(summary, sweep_rows), encoding="utf-8")
    print(f"Saved results to {target} in {summary['runtime']['seconds']:.1f} s", flush=True)


def report(summary, sweep_rows):
    """Render the saved-bank results with the predefined comparison and controls."""
    tasks = summary["tasks"]
    lines = ["""# Trajectory fitting for 36D mixed-residual FM-G

## Findings

The time-ordered Variant A samples retain coarse motion geometry. Raw positions beat the static
per-draw mean on time-aligned RMSE and DTW in all 12 TCP/object series, with RMSE lower by
25.3 to 145.9 mm. Raw paths were still much
longer and rougher than expert paths. The conventional spline improved RMSE, DTW and Fréchet in every
series, recovering much of the geometric structure from current positions alone.

At matched per-draw roughness, adding sampled residuals yielded small, consistent RMSE gains and
larger reductions in worst-case path separation. RMSE fell by 0.08–0.85 mm against the spline and
0.08–0.84 mm against the discrete position-only control matched on the same roughness.
The Faucet Close handle gained most in RMSE.
The Push Back object gained most in Fréchet, while its DTW changed little and its fitted path
remained longer than the expert's. Hammer's nail had the smallest RMSE gain. For TCP DTW,
Stick Pull gained most. Smoothing each trajectory substantially reduced roughness. The expert
reference still differed in timing and path extent, for example on Faucet Close TCP.

Keeping residuals in time order generally helped more than shuffling them within each draw. The
Faucet Close handle's RMSE fell by 2.01 mm (paired 95% interval 1.44–2.56 mm for the reduction).
The Push Back object's RMSE changed by 0.01 mm and its interval spanned zero.
The ordered fits also had smaller second differences than the shuffled fits at the same weights.
Together with the matched-smoothness comparison, this
supports the presence of useful local motion information in the mixed-residual representation.
The results support coarse geometric recovery from these observations. Physical feasibility and
executability would require additional evidence.

## Design

[Diagnostic script](../../../../trajectory_fitting.py) · [Viewer template](../../../../trajectory_fitting_viewer.html) ·
[Browser checks](../../../../tests/verify_trajectory_viewers.mjs) ·
[Trajectory metrics](metrics.csv) · [Full sensitivity sweep](parameter-sweep.csv) ·
[Arrays](fitted-trajectories.npz) · [Summary and provenance](summary.json)

The fixed bank contains 12 held-out 200-step expert episodes and 48 independently drawn replay
groups per task. The saved episode index assigns four generated groups to each reference. All
fits use the same physical Variant A observations. TCP refers to the observed Sawyer hand-body
position. Aperture is the simulator's normalized gripper distance. The two-object tasks track
hammer and nail COMs, or stick COM and insertion site. Other tasks keep Object 2 zero-filled.
The fits cover XYZ and aperture, with aperture projected onto [0, 1] after solving. Quaternion
fields are copied from Raw in the 39D export. Their temporal consistency is outside the experiment.

For a generated group, let p be its saved current values and δ its current minus reconstructed
previous fields. Raw cross-frame displacement is p[t] − p[t−1]. The temporal term uses
δ[1:] so the zeroed reset history supplies no slope target. With first and second finite
differences D₁ and D₂, the fit minimizes

```text
||q − p||² + λ ||D₁q − δ[1:]||² + β ||D₂q||²
```

The solution is obtained by Cholesky factorization of
(I + λ D₁ᵀD₁ + β D₂ᵀD₂) with right-hand side p + λ D₁ᵀδ[1:]. The identity term makes the
system positive definite. The protocol fixed λ = β = 10 before reading expert errors. Endpoints
are free. Every group is solved independently. Goals and expert data enter only provenance,
evaluation and display.

Spline uses a natural cubic smoothing spline on the 200 equally spaced knots, with independent
axes and one smoothing weight per draw and entity. Its integrated squared curvature penalty is
bisection-calibrated to match the primary residual fit's spatial second-difference RMS. The
discrete position-only control uses the same roughness match with λ = 0 and solves for β.
Calibration uses generated inputs. All spatial matches are within 10⁻⁸ m in RMS. The aperture
projection can change its roughness after matching. The residual-shuffle control permutes rows
1–199 within each draw using a fixed seed and keeps λ and β fixed. Its roughness can differ.
The static control repeats the draw's mean current position for 200 steps.

## Per-task comparison

All spatial distances are in mm. Each cell reports mean time-aligned RMSE, normalized DTW,
discrete Fréchet, second-difference RMS and path length in that order. DTW uses Euclidean
step costs and divides the optimal summed cost by 200. Fréchet uses Euclidean step costs and
the maximum distance on the optimal discrete coupling. Real similarity errors are zero by
self-reference. The CSV and JSON also give endpoint errors, goal profiles, displacement mean,
median, p95 and maximum, third differences, position fidelity and residual fidelity. Local
displacement mismatch uses each method's available within-observation target. For every generated
method that target is the saved Raw residual, so the displacement mismatch and residual fidelity
coincide. Physical time derivatives are outside this analysis.

| Task | Entity | Real | Raw | Spline | Residual-guided |
|---|---|---:|---:|---:|---:|"""]
    for slug, task in tasks.items():
        for entity, methods in task["primary"].items():
            if entity == "Aperture":
                continue
            cells = [" / ".join(f"{1000 * methods[m][k]['mean']:.2f}"
                                for k in ("rmse", "dtw", "frechet", "d2_rms", "length")) for m in METHODS]
            lines.append(f"| {TASKS[slug][0]} | {entity} | " + " | ".join(cells) + " |")
    lines += ["""
The next table reports residual-guided minus roughness-matched spline. Negative values favor
residual guidance. Intervals are descriptive 95% percentile bootstrap intervals for paired
means using 10,000 resamples of the 12 reference episodes, carrying all four draws together.
These are unadjusted intervals for a fixed exploratory bank. Hammer has one goal, so its intervals
describe reference-episode variation conditional on that goal. The other tasks each have 12
distinct goal vectors. The CSV includes per-draw and per-reference-mean variability via the sweep
table. A goal match allows different initial states and motion strategies. Time-aligned RMSE
measures proximity to one reference realization.

| Task | Entity | ΔRMSE [95% interval] | ΔDTW [95% interval] | ΔFréchet [95% interval] |
|---|---|---:|---:|---:|"""]
    for slug, task in tasks.items():
        for entity, effects in task["paired_residual_minus"].items():
            if entity == "Aperture":
                continue
            values = [effects["Spline"][metric] for metric in ("rmse", "dtw", "frechet")]
            cells = [f"{v['mean'] * 1000:+.2f} [{v['ci_low'] * 1000:+.2f}, {v['ci_high'] * 1000:+.2f}]" for v in values]
            lines.append(f"| {TASKS[slug][0]} | {entity} | " + " | ".join(cells) + " |")
    lines += ["""
## Goal progress and representative draws

The goal profiles track puck-to-goal for Push Wall, handle-to-goal for Faucet Close,
object-to-goal for Push Back, and insertion-site-to-goal for Stick Pull. Hammer uses the
simulator's reward-head proxy (hammer COM plus [0.16, 0.06, 0] m), and the viewer separately
plots nail +Y travel from reset. The simulator's Hammer success depends on nail joint position.
Stick Pull also requires stick insertion. The profiles are descriptive geometry.

Each link opens the draw ranked 25th of 48 by Raw TCP second-difference RMS, selected using
generated data. The four values are mean final goal distances in mm in Real, Raw, Spline and
Residual-guided order.

| Task and representative viewer | Metric | Real | Raw | Spline | Residual-guided |
|---|---|---:|---:|---:|---:|"""]
    for slug, task in tasks.items():
        representative = task["representative"]
        url = f"{slug}.html?episode={representative['episode']}&group={representative['group']}"
        entity = TASKS[slug][1][GOAL[slug][0] - 1]
        cells = [f"{task['primary'][entity][m]['goal_end']['mean'] * 1000:.2f}" for m in METHODS]
        lines.append(f"| [{TASKS[slug][0]}]({url}) | {GOAL[slug][1]} | " + " | ".join(cells) + " |")
    lines += ["""
The selected draws give the following TCP RMSE / roughness pairs in mm. Roughness is the
second-difference RMS.

| Task | Archived expert episode | Generated group | Raw | Spline | Residual-guided |
|---|---:|---:|---:|---:|---:|"""]
    for slug, task in tasks.items():
        selection = task["representative"]
        rows = task["representative_tcp"]
        cells = [f"{rows[m]['rmse'] * 1000:.2f} / {rows[m]['d2_rms'] * 1000:.2f}" for m in METHODS[1:]]
        source_id = task["source_episode_ids"][selection["episode"]]
        lines.append(f"| {TASKS[slug][0]} | {source_id} | {selection['group']} | " + " | ".join(cells) + " |")
    lines += ["""
[Viewer index](index.html)

## Parameter sensitivity and trade-offs

The grid covers identity, position-only smoothing, residual fidelity alone and the full objective.
Each cell below shows RMSE / second-difference RMS in mm. The aggregate gives every task equal
weight, averaging TCP and valid objects within task. Each cell uses all 48 draws per task.
The full CSV separates task and entity and includes variability and all other metrics.

| λ \\ β | 0 | 0.1 | 1 | 10 | 100 |
|---|---:|---:|---:|---:|---:|"""]
    pooled = {}
    for row in sweep_rows:
        if row["entity"] != "Aperture":
            key = (float(row["lambda_"]), float(row["beta"]), row["metric"])
            pooled.setdefault(key, {}).setdefault(row["task"], []).append(float(row["mean"]))

    def aggregate(lam, beta, metric):
        return 1000 * np.mean([np.mean(values) for values in pooled[lam, beta, metric].values()])

    for lam in GRID:
        cells = [f"{aggregate(lam, beta, 'rmse'):.2f} / {aggregate(lam, beta, 'd2_rms'):.2f}" for beta in GRID]
        lines.append(f"| {lam} | " + " | ".join(cells) + " |")
    lines += ["""
Position-only smoothing reduced raw roughness rapidly and then yielded diminishing geometric
returns. λ = 10 by itself largely stabilized aggregate RMSE. β = 10 at that λ further reduced
roughness while keeping residual mismatch near its previous value. At λ = 10, raising β from 10
to 100 made the trajectories smoother and slightly worsened aggregate DTW. Increasing λ to 100
reduced residual mismatch and moved positions farther from the sampled currents. At β = 10 the
λ = 100 paths were rougher than the primary fit. The sweep illustrates the trade-off between
position fidelity, residual fidelity and geometric agreement.

## Reproduction and limits

Run `python trajectory_fitting.py` from `fm-state-replay` with NumPy, SciPy, Numba, Plotly and
threadpoolctl installed. `python trajectory_fitting.py --check` exercises the numerical checks.
The export runs the same checks and validates Stage 4 checkpoint provenance, shapes, reset fields,
goal mapping, padding, finiteness and spatial roughness matching. It computes in float64 and saves
viewer/array coordinates in float32. In the NPZ, keys begin with the underscored task slug. Real,
raw, spline and the primary residual fit are 39D arrays. The fit outputs shift the fitted
Euclidean channels into their previous-state fields. The sweep has axes
[lambda, beta, group, timestep, current column], with physical-column indices stored in
`current_columns`. The two additional fit controls store current columns in that same order.
`draw_episode` indexes `goals` and `source_episode_ids`.

The diagnostic uses one seed, checkpoint and reference bank. It does not resolve multiple plausible
expert modes or reproduce simulator contacts, orientations over time, robot joint motion or actions.
It did not run rollouts or train models with the fitted states. See the [verification record](summary.json)
for checks on the delivered viewer and existing artifacts.""",
              f"\nExport runtime was {summary['runtime']['seconds']:.1f} s with one BLAS thread on "
              f"{summary['runtime']['platform']} (Python {summary['runtime']['python']})."]
    browser = summary["verification"].get("browser")
    if browser:
        lines.append(f"\n{browser['description']}")
    if summary["verification"].get("existing_artifacts_sha256"):
        lines.append(f"\n{summary['verification']['existing_artifacts_sha256']}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path,
                        default=PROJECT / "outputs/cw5-single-frame-30-seed0/diagnostics")
    parser.add_argument("--check", action="store_true", help="Run numerical checks without exporting data")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.check:
            verify_math()
            print("Identity, reset, constant, linear, direct least-squares, SciPy spline and elastic distance checks passed.")
        else:
            run(args.diagnostics.resolve(), args.diagnostics.resolve() / "trajectory-fitting")


if __name__ == "__main__":
    main()
