"""Summaries and figures for the Hammer relational skill study."""

import json

import numpy as np
from scipy.stats import wasserstein_distance

from phase_forgetting import OUTCOMES, failure_categories
from relational_skill import KNOTS, METHODS, PHASES, STATIC, UNKNOWN, align, classify, deviation, scale_from_reference
from weighted_bc import write_csv

METHOD_LABELS = ("No replay", "Uniform", "APE", "Phase-shuffled APE", "Matched FM policy")
PHASE_LABELS = ("Approach", "Lift proxy", "Tool use", "Maintenance")
SCALES = np.array([1000] * 8 + [1, 1000, 1000])
FEATURE_LABELS = ("EE→hammer X", "EE→hammer Y", "EE→hammer Z", "Head→nail X", "Head→nail Y", "Head→nail Z",
                  "Hammer height", "Nail progress", "Opening", "EE/hammer speed", "Head/nail speed")


def load_arrays(path):
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def finite_mean(values):
    values = np.asarray(values)
    return float(values[np.isfinite(values)].mean()) if np.isfinite(values).any() else None


def bounds(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return [None] * 3
    return np.quantile(finite, [0.05, 0.5, 0.95]).tolist()


def finite_sd(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return float(finite.std(ddof=1)) if len(finite) > 1 else None


def expert_reports(output, expert, features):
    mean, sd, train, held = (expert[k] for k in ("mean", "sd", "train_ids", "validation_ids"))
    d, _, band = deviation(expert["curves"], mean, sd)
    phase_rows, feature_rows, validation_rows = [], [], []
    for i, phase in enumerate(PHASES):
        valid = train[expert["valid"][train, i]]
        duration = expert["duration"][valid, i]
        val_duration = expert["duration"][held[expert["valid"][held, i]], i]
        lo, md, hi = bounds(d[held, i])
        phase_rows.append(dict(phase=phase, fit_completed=len(valid), fit_total=len(train),
            held_out_completed=int(np.isfinite(d[held, i]).sum()), held_out_total=len(held),
            fit_duration_mean=finite_mean(duration), fit_duration_sd=finite_sd(duration),
            fit_duration_min=int(duration.min()), fit_duration_max=int(duration.max()),
            held_out_duration_mean=finite_mean(val_duration), held_out_duration_sd=finite_sd(val_duration),
            held_out_D_p05=lo, held_out_D_median=md, held_out_D_p95=hi,
            held_out_point_band_coverage=finite_mean(band[held, i])))
        for j, feature in enumerate(features):
            v = expert["curves"][valid, i, :, j].mean(axis=-1)
            feature_rows.append(dict(phase=phase, feature=feature, mean=float(v.mean()),
                                     episode_mean_sd=finite_sd(v), mean_knot_sd=float(sd[i, :, j].mean())))
        for episode in (*train.tolist(), *held.tolist()):
            validation_rows.append(dict(trajectory_id=episode, split="fit" if episode in train else "held-out",
                  phase=phase, status=expert["status"][episode, i], duration=int(expert["duration"][episode, i]),
                  D=finite_mean(d[episode, i]), point_band_coverage=finite_mean(band[episode, i])))
    write_csv(output / "reference-phases.csv", phase_rows)
    write_csv(output / "reference-skill-matrix.csv", feature_rows)
    write_csv(output / "expert-reference-validation.csv", validation_rows)
    if not np.isfinite(d[held]).any(axis=0).all():
        raise ValueError("Every phase needs held-out completed trajectories for empirical reference coverage")
    return phase_rows, np.nanmax(d[held], axis=0)


def policy_reports(output, policy, expert, held_max, features):
    cells = {}
    for idx, (method, seed, stage) in enumerate(zip(policy["method"], policy["seed"], policy["stage"], strict=True)):
        windows = {k: policy[k][idx] for k in ("start", "stop", "valid")}
        curves = align(policy["features"][idx], windows)
        d, per_feature, _ = deviation(curves, expert["mean"], expert["sd"])
        shift = (curves - expert["mean"]).mean(axis=2)
        cells[str(method), int(seed), int(stage)] = dict(index=idx, d=d, per_feature=per_feature, shift=shift)
    rows, relations, episodes, failures = [], [], [], []
    for method in (*METHODS, "fm-policy"):
        seeds = sorted({seed for m, seed, _ in cells if m == method})
        baseline = "fm-policy" if method == "fm-policy" else "shared"
        for stage in range(5):
            later = [cells[method if stage else baseline, seed, stage] for seed in seeds]
            earlier = [cells[baseline, seed, 0] for seed in seeds]
            ai, bi = [c["index"] for c in later], [c["index"] for c in earlier]
            np.testing.assert_array_equal(policy["configuration_sha256"][ai], policy["configuration_sha256"][bi])
            outcomes = failure_categories(policy["first_event_state"][ai].reshape(-1, 4))
            failures.append(dict(method=method, stage=stage, episodes=len(outcomes),
                                 **dict(zip(OUTCOMES, np.bincount(outcomes, minlength=len(OUTCOMES)).tolist())),
                                 maintenance_interrupted=int((policy["success"][ai] & ~policy["complete"][ai, :, 3]).sum())))
            for i, phase in enumerate(PHASES):
                da = np.stack([c["d"][:, i] for c in later])
                db = np.stack([c["d"][:, i] for c in earlier])
                completed = policy["complete"][ai, :, i]
                ordered, eligible = (policy[k][ai, :, i] for k in ("ordered", "at_risk"))
                duration = np.where(policy["valid"][ai, :, i], policy["duration"][ai, :, i], np.nan)
                prior_duration = np.where(policy["valid"][bi, :, i], policy["duration"][bi, :, i], np.nan)
                paired = da - db
                success = policy["success"][ai]
                valid = np.isfinite(da)
                rows.append(dict(method=method, stage=stage, phase=phase,
                    completed=int(completed.sum()), episodes=completed.size, completion=float(completed.mean()),
                    completion_seed_sd=finite_sd(completed.mean(axis=1)),
                    completion_drop=float(policy["complete"][bi, :, i].mean() - completed.mean()),
                    ordered_completed=int(ordered.sum()), eligible=int(eligible.sum()),
                    conditional=float(ordered.sum()/eligible.sum()) if eligible.any() else None,
                    aligned=int(valid.sum()), phase_coverage=float(valid.mean()),
                    missing_or_unordered=int((policy["status"][ai, :, i] == "out_of_order").sum()
                                             + (policy["status"][ai, :, i] == "missing_or_unordered_start").sum()),
                    duration_median=bounds(duration)[1], duration_p05=bounds(duration)[0], duration_p95=bounds(duration)[2],
                    paired_duration_change=finite_mean(duration - prior_duration), D_mean=finite_mean(da),
                    D_median=bounds(da)[1], held_out_envelope_coverage=finite_mean(da[valid] <= held_max[i]),
                    paired_count=int(np.isfinite(paired).sum()), paired_D_change=finite_mean(paired),
                    paired_D_median_change=bounds(paired)[1],
                    successful_D=finite_mean(da[success]), failed_D=finite_mean(da[~success]),
                    task_success=float(success.mean())))
                for j, feature in enumerate(features):
                    a = np.stack([c["per_feature"][:, i, j] for c in later])
                    b = np.stack([c["per_feature"][:, i, j] for c in earlier])
                    relations.append(dict(method=method, stage=stage, phase=phase, feature=feature,
                        D_mean=finite_mean(a), paired_D_change=finite_mean(a - b),
                        mean_shift_native=finite_mean([c["shift"][:, i, j] for c in later])))
                for k, seed in enumerate(seeds):
                    for j, config in enumerate(policy["configuration_sha256"][ai[k]]):
                        episodes.append(dict(method=method, stage=stage, seed=seed, configuration_sha256=config,
                            phase=phase, status=policy["status"][ai[k], j, i], D=finite_mean(da[k, j]),
                            paired_D_change=finite_mean(paired[k, j]), final_success=bool(policy["final_success"][ai[k], j])))
    write_csv(output / "policy-phase-degradation.csv", rows)
    write_csv(output / "policy-feature-degradation.csv", relations)
    write_csv(output / "policy-episode-phase.csv", episodes)
    write_csv(output / "policy-failure-modes.csv", failures)
    return rows


def static_reports(output, expert, policy_rows, features):
    mean, sd, limits, held = (expert[k] for k in ("mean", "sd", "limits", "validation_ids"))
    native = expert["features"][held, :-1, :STATIC]
    truth = np.full(native.shape[:2], UNKNOWN, dtype=int)
    for r, idx in enumerate(held):
        for phase in np.flatnonzero(expert["valid"][idx]):
            start, stop = expert["start"][idx, phase], expert["stop"][idx, phase]
            truth[r, start:stop] = phase
    rows = native.reshape(-1, STATIC)
    labels, d, feature_residual = classify(rows, mean, sd, limits)
    cross = []
    for i, phase in enumerate((*PHASES, "unknown")):
        target = truth.ravel() == i
        predicted = labels == i
        cross.append(dict(actual_phase=phase, actual=int(target.sum()), predicted_as_phase=int(predicted.sum()),
                          **{k: int((target & (labels == j)).sum()) for j, k in enumerate((*PHASES, "unknown"))},
                          precision=finite_mean(target[predicted]), recall=finite_mean(predicted[target])))
    write_csv(output / "snapshot-classifier-held-out.csv", cross)
    cases = [("held_out", -1, rows, labels, d, feature_residual)]
    for stage in range(5):
        batches = load_arrays(output / f"generated-states-{stage}.npz")
        sample = batches["features"]
        pred, d, residual = classify(sample, mean, sd, limits)
        cases.append(("generated", stage, sample, pred, d, residual))
    np.savez_compressed(output / "generated-classification.npz", phase_names=(*PHASES, "unknown"),
                        phase=np.stack([case[3] for case in cases[1:]]), D=np.stack([case[4] for case in cases[1:]]))
    dispersion = scale_from_reference(sd)
    counts, details = [], []
    for cohort, stage, sample, pred, d, residual in cases:
        for i, phase in enumerate((*PHASES, "unknown")):
            selected = pred == i
            data, error = sample[selected], d[selected]
            reference = rows[labels == i]
            limit = bounds(cases[0][4][labels == i])[2]
            wd = [wasserstein_distance(data[:, j], reference[:, j]) / dispersion[j] if len(data) and len(reference) else None
                  for j in range(STATIC)] if i < UNKNOWN else [None] * STATIC
            counts.append(dict(cohort=cohort, stage=stage, phase=phase, count=int(selected.sum()), rows=len(pred),
                share=float(selected.mean()), median_D=bounds(error)[1], p95_D=bounds(error)[2],
                held_out_p95_D_coverage=finite_mean(error <= limit) if limit is not None else None,
                mean_scaled_wasserstein=float(np.mean(wd)) if all(x is not None for x in wd) else None))
            if i < UNKNOWN:
                for j, feature in enumerate(features[:STATIC]):
                    lo, md, hi = bounds(data[:, j])
                    details.append(dict(cohort=cohort, stage=stage, phase=phase, feature=feature,
                        mean=finite_mean(data[:, j]), p05=lo, median=md, p95=hi, D_mean=finite_mean(residual[selected, j]),
                        scaled_wasserstein=wd[j]))
    write_csv(output / "generated-phase-distribution.csv", counts)
    write_csv(output / "generated-feature-distribution.csv", details)
    lookup = {(r["method"], r["stage"], r["phase"]): r for r in policy_rows}
    base = {r["phase"]: r for r in counts if r["stage"] == 0}
    matched = []
    for r in counts:
        if r["cohort"] != "generated" or r["phase"] == "unknown":
            continue
        policy = lookup["fm-policy", r["stage"], r["phase"]]
        before, now = base[r["phase"]]["median_D"], r["median_D"]
        matched.append(dict(stage=r["stage"], phase=r["phase"], generated_share=r["share"], generated_D=now,
                            generated_D_change=now - before if now is not None and before is not None else None,
                            policy_completion=policy["completion"], policy_completion_drop=policy["completion_drop"],
                            policy_paired_D_change=policy["paired_D_change"], policy_success=policy["task_success"]))
    write_csv(output / "matched-fm-degradation.csv", matched)
    return counts, cross


def plots(output, expert, phase_rows, policy, summaries, generated, source):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mean, sd, curves, train, held = (expert[k] for k in ("mean", "sd", "curves", "train_ids", "validation_ids"))
    values = mean.mean(axis=1)
    phase_scale = np.sqrt(np.square(sd).mean(axis=(0, 1)) + np.square(values.std(axis=0))).clip(1e-6)
    scaled = (values - values.mean(axis=0)) / phase_scale
    fig, ax = plt.subplots(figsize=(11, 3.4), layout="constrained")
    hm = ax.imshow(scaled, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    for (i, j), v in np.ndenumerate(values * SCALES):
        ax.text(j, i, f"{v:.2f}" if j == 8 else f"{v:.1f}", va="center", ha="center", fontsize=8,
                color="white" if abs(scaled[i, j]) > 1.15 else "#172b39")
    ax.set_xticks(np.arange(len(FEATURE_LABELS)), FEATURE_LABELS, rotation=34, ha="right", fontsize=8)
    ax.set_yticks(np.arange(4), PHASE_LABELS)
    ax.set_title("Relational skill matrix | values in mm, mm/step, or opening fraction", loc="left")
    fig.colorbar(hm, ax=ax, label="Centered / scaled within feature")
    fig.savefig(output / "relational-skill-matrix.png", dpi=160)
    plt.close(fig)

    chosen = (2, 4, 7, 8)
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.5), sharex=True, layout="constrained")
    for ax, j in zip(axes.flat, chosen, strict=True):
        for i in range(len(PHASES)):
            x = np.arange(KNOTS) + i * KNOTS
            for index in train:
                ax.plot(x, SCALES[j] * curves[index, i, :, j], color="#8a98a6", lw=0.55, alpha=0.24)
            for index in held:
                ax.plot(x, SCALES[j] * curves[index, i, :, j], color="#a75b29", lw=0.75, alpha=0.5)
            y, s = mean[i, :, j] * SCALES[j], sd[i, :, j] * SCALES[j]
            ax.fill_between(x, y - s, y + s, alpha=0.16, color="#2166a5")
            ax.plot(x, y, color="#2166a5", lw=1.6)
        ax.set_title(FEATURE_LABELS[j] + (" (fraction)" if j == 8 else " (mm)"), loc="left", fontsize=10)
        ax.grid(axis="y", alpha=0.2)
    axes[-1, -1].set_xticks(np.arange(len(PHASES)) * KNOTS + (KNOTS - 1) / 2,
                            [f"{n}\n{r['fit_duration_mean']:.0f} steps" for n, r in zip(PHASE_LABELS, phase_rows, strict=True)])
    fig.suptitle("Aligned expert reference | blue mean ± SD, gray fitting, amber held-out")
    fig.savefig(output / "representative-relational-trajectory.png", dpi=160)
    plt.close(fig)

    labels = [f"{method} · {phase}" for method in METHOD_LABELS for phase in PHASE_LABELS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 8.3), sharey=True, layout="constrained")
    for ax, metric, scale, name in zip(axes, ("completion_drop", "paired_D_change"), (100, 1),
                    ("Completion drop (pp)", "Mean paired relational deviation change (ΔD)"), strict=True):
        v = np.array([r[metric] for r in summaries], dtype=float).reshape(len(METHOD_LABELS), 5, 4).transpose(0, 2, 1).reshape(-1, 5)
        v *= scale
        lim = max(0.1, np.nanmax(abs(v)))
        cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#e7e9ed")
        im = ax.imshow(v, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        for (i, j), value in np.ndenumerate(v):
            ax.text(j, i, f"{value:.1f}" if np.isfinite(value) else "·", ha="center", va="center", fontsize=7,
                    color="white" if abs(value) > lim * 0.6 else "#172b39")
        for i in range(1, len(METHOD_LABELS)):
            ax.axhline(i * 4 - 0.5, color="white", lw=2)
        ax.set_title(name, fontsize=11)
        ax.set_xticks(range(5), [f"S{i}" for i in range(5)])
        fig.colorbar(im, ax=ax, shrink=0.7)
    axes[0].set_yticks(np.arange(len(labels)), labels, fontsize=8)
    fig.savefig(output / "relational-phase-forgetting.png", dpi=160)
    plt.close(fig)

    palette = ("#295b95", "#765496", "#15917c", "#ae5c32", "#a3abb3")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    names = ["Expert"] + [f"FM S{i}" for i in range(5)]
    x = np.arange(len(names))
    shares = 100 * np.array([r["share"] for r in generated]).reshape(6, 5)
    for i, label in enumerate((*PHASE_LABELS, "Unknown")):
        a.bar(x, shares[:, i], bottom=shares[:, :i].sum(axis=1), color=palette[i], label=label)
    a.set_xticks(x, names, fontsize=8)
    a.set_ylabel("Independent snapshot share (%)")
    a.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.01, 1.2), ncols=3, fontsize=7)
    d = np.array([r["median_D"] for r in generated], dtype=float).reshape(6, 5)[:, :4].T
    im = b.imshow(d, cmap="YlOrBr", aspect="auto", vmin=0)
    for (i, j), value in np.ndenumerate(d):
        b.text(j, i, f"{value:.2f}" if np.isfinite(value) else "·", ha="center", va="center", fontsize=8)
    b.set_xticks(x, names, fontsize=8)
    b.set_yticks(np.arange(4), PHASE_LABELS, fontsize=8)
    b.set_title("Median snapshot deviation D", loc="left", fontsize=10)
    fig.colorbar(im, ax=b, shrink=0.75)
    fig.savefig(output / "generated-vs-expert-distribution.png", dpi=160)
    plt.close(fig)

    selection = json.loads((source / "examples.json").read_text())
    seed, index = selection["seed"], selection["configuration_index"]
    cases = [("shared", 0, "Shared stage 0"), (selection["success_method"], 4, "Final success"),
             (selection["failure_method"], 4, "Final failure")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.5), sharex=True, layout="constrained")
    for (method, stage, label), color in zip(cases, palette[:len(cases)], strict=True):
        i = np.flatnonzero((policy["method"] == method) & (policy["seed"] == seed) & (policy["stage"] == stage)).item()
        f = policy["features"][i, index]
        for ax, y in zip(axes.flat, (np.linalg.norm(f[:, :3], axis=-1), f[:, 4], f[:, 6], f[:, 7]), strict=True):
            ax.plot(y * 1000, color=color, lw=1.25, label=label)
            ax.grid(axis="y", alpha=0.2)
    for ax, name in zip(axes.flat, ("EE–hammer distance", "Head→nail Y", "Hammer height", "Nail progress"), strict=True):
        ax.set_ylabel("mm")
        ax.set_title(name, loc="left", fontsize=10)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.supxlabel("Original state timestep")
    fig.suptitle(f"Matched benchmark configuration {index}, seed {seed} | {selection['success_method']} vs {selection['failure_method']}",
                 fontsize=10)
    fig.savefig(output / "paired-relational-example.png", dpi=160)
    plt.close(fig)


def report(output, source, phases, features):
    if tuple(phases) != PHASES:
        raise ValueError("Unexpected Hammer phase set")
    expert = load_arrays(output / "expert-reference.npz")
    policy = load_arrays(output / "policy-relations.npz")
    phases, held_max = expert_reports(output, expert, features)
    rows = policy_reports(output, policy, expert, held_max, features)
    generated, _ = static_reports(output, expert, rows, features)
    plots(output, expert, phases, policy, rows, generated, source)
