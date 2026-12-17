"""Compare phase-specific and largest-difference labels under fixed-final Stage 4 consolidation."""

import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
import shutil
from time import perf_counter

import numpy as np

from action_label_drift import action_errors, load_arrays, verify_runs
from artifacts import file_hash, run_path, write_json
from data import HORIZON
from frozen_teacher import BASELINE, HAMMER, prepare_frozen_teacher, score_expert_checkpoints
from phase_repair import (CLASSES, EVENTS, FROZEN_TEACHER, REPAIR_RUN, SEEDS, evaluate_one, load_json,
                          paired_jobs, save_npz)
from relational_skill import PHASES
from weighted_bc import write_csv

GLOBAL_RUN = "hammer-frozen-teacher"
LOCAL = ("random-relabel", "high-drift-relabel", "relational-phase-relabel")
ARMS = (BASELINE, FROZEN_TEACHER, *LOCAL)
LABELS = ("Moving", "Global", "Random", "High-drift", "Relational")
COLORS = ("#566478", "#419ab2", "#71834d", "#ac6a35", "#76549b")
EARLY = (PHASES.index("approach"), PHASES.index("lift_proxy"))
RANDOM_SEED_BASE = 50000


def selection_indices(labels, squared_difference, seed):
    early = np.flatnonzero(np.isin(labels, EARLY))
    budget = len(early)
    if not 0 < budget < len(labels) or not np.isfinite(squared_difference).all():
        raise ValueError("Phase relabeling requires a nontrivial verified budget and finite action differences")
    random = np.sort(np.random.default_rng(RANDOM_SEED_BASE + seed).choice(len(labels), budget, replace=False))
    # Stable descending sort breaks tied differences using the original training row order.
    high = np.sort(np.argsort(-squared_difference, kind="stable")[:budget])
    return dict(zip(LOCAL, (random, high, early), strict=True))


def patch_actions(train, teacher_rows, frozen_labels, selection):
    rows = teacher_rows[selection]
    actions = train[1].copy()
    actions[rows] = frozen_labels[selection]
    return train[0], actions, train[2]


def comparison_roots(output):
    moving = run_path(REPAIR_RUN)
    global_run = run_path(GLOBAL_RUN)
    fixed = dict.fromkeys(ARMS, output / "fixed-final")
    selected = {BASELINE: moving, FROZEN_TEACHER: global_run, **dict.fromkeys(LOCAL, output / "validation-selected")}
    return fixed, selected


def fit_phase_frozen(output, source, provenance, train, validation, entries, job, workers):
    global_data = prepare_frozen_teacher(output, source, provenance, train, validation, entries)
    fixed_roots, selected_roots = comparison_roots(output)
    fixed, selected = fixed_roots[BASELINE], selected_roots[LOCAL[0]]
    for root in (fixed, selected):
        root.mkdir()
    previous = run_path(GLOBAL_RUN)
    prior_protocol = load_json(previous / "protocol.json")
    if prior_protocol != load_json(output / "protocol.json"):
        raise ValueError("The archived Global Frozen Teacher protocol differs from the original baseline inputs")
    labels = load_arrays(output / "teacher-labels.npz")
    previous_labels = load_arrays(previous / "teacher-labels.npz")
    if labels.keys() != previous_labels.keys() or any(
        not np.array_equal(array, previous_labels[key], equal_nan=True) for key, array in labels.items()
    ):
        raise ValueError("Regenerated teacher labels or snapshot classes disagree with the previous experiment")
    teacher_rows, phases, frozen, moving = (labels[key] for key in ("training_row", "phase", "frozen", "moving"))
    started = perf_counter()
    difference = np.square(np.subtract(frozen, moving, dtype=np.float64)).sum(axis=1)
    scoring_seconds = perf_counter() - started
    stats, counts, overlaps, selections = [], [], [], {}
    datasets, costs = {}, []
    for seed in SEEDS:
        started = perf_counter()
        plan = selection_indices(phases, difference, seed)
        costs.append(dict(seed=seed, step="all_selection_rules", seconds=perf_counter() - started))
        high, relational = (set(plan[method]) for method in LOCAL[1:])
        overlaps.append(dict(seed=seed, intersection=len(high & relational), union=len(high | relational),
                             jaccard=len(high & relational) / len(high | relational)))
        for method, chosen in plan.items():
            started = perf_counter()
            repaired = patch_actions(train, teacher_rows, frozen, chosen)
            costs.append(dict(seed=seed, step=method + "_patch", seconds=perf_counter() - started))
            selected_rows = teacher_rows[chosen]
            training_changed = np.flatnonzero(np.any(repaired[1] != train[1], axis=1))
            if (not np.array_equal(training_changed, selected_rows) or repaired[0] is not train[0]
                    or repaired[2] is not train[2] or not np.array_equal(repaired[1][selected_rows], frozen[chosen])):
                raise ValueError("A local repair changed observations, task IDs, or action rows outside its selection")
            datasets[method, seed] = repaired
            selections[f"{method}_{seed}"] = selected_rows
            stats.append(dict(method=method, seed=seed, relabeled=len(chosen),
                              difference_coverage=float(difference[chosen].sum() / difference.sum()),
                              **action_errors(frozen[chosen], moving[chosen])))
            for index, phase in enumerate(CLASSES):
                n = int((phases[chosen] == index).sum())
                population = int((phases == index).sum())
                counts.append(dict(method=method, seed=seed, phase=phase, relabeled=n, population=population,
                                   share=n / len(chosen), fraction_of_phase=n / population if population else None))
    save_npz(output / "selected-training-rows.npz", **selections)
    write_csv(output / "selection-by-seed.csv", stats)
    write_csv(output / "selection-phases-by-seed.csv", counts)
    write_csv(output / "selection-overlap.csv", overlaps)
    write_csv(output / "selection-timing.csv", costs)
    budget = len(relational)
    audit = load_json(output / "frozen-teacher-audit.json")
    reused = []
    pending = []
    for method, seed in paired_jobs(ARMS):
        batch, reference = (train if method == BASELINE else global_data), None
        if method in LOCAL:
            batch = datasets[method, seed]
        else:
            reference = selected_roots[method] / method / str(seed)
            chosen = load_json(reference / "fit.json")
            evaluated = load_json(reference / "evaluation.json")
            if file_hash(reference / "policy.pt") != chosen["policy_sha256"] or chosen["policy_sha256"] != evaluated["policy_sha256"]:
                raise ValueError(f"{reference}: existing checkpoint and evaluation do not match")
            if chosen["best_epoch"] == provenance["bc"]["epochs"]:
                target = fixed / method / str(seed)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(reference, target_is_directory=True)
                reused.append(dict(method=method, seed=seed, source=str(reference), fit_seconds=chosen["seconds"]))
                continue
        pending.append((method, seed, batch, reference))

    reference = run_path(REPAIR_RUN) / "hammer-reference.npz"
    with np.load(reference) as model:
        classifier_bytes = sum(model[key].nbytes for key in ("mean", "sd", "limits", "scale_floor"))
    write_json(output / "phase-relabel-protocol.json", dict(
        seeds=SEEDS, relabeled_per_arm=dict(zip(ARMS, (0, len(teacher_rows), budget, budget, budget))),
        phase_counts=dict(zip(CLASSES, np.bincount(phases, minlength=len(CLASSES)).tolist())),
        frozen_checkpoint_bytes=audit["teacher_checkpoint_bytes"], classifier_array_bytes=classifier_bytes,
        reference_archive_bytes=reference.stat().st_size, random_seed={str(seed): RANDOM_SEED_BASE + seed for seed in SEEDS},
        original_moving_verification_batches=len(provenance["historical_allocation"]),
        original_moving_verification_rows=sum(provenance["historical_allocation"].values()) * HORIZON,
        frozen_label_batches=1, frozen_label_rows=len(teacher_rows), possible_phase_only_frozen_label_rows=budget,
        frozen_label_seconds=audit["frozen_label_seconds"],
        snapshot_classification_seconds=audit["snapshot_classification_seconds"], high_drift_scoring_seconds=scoring_seconds,
        reused_fixed_final=reused, new_fits=len(pending)))
    print(f"Verified the common {budget}-row budget. Running {len(pending)} BC fits and reusing {len(reused)} archived final checkpoints.",
          flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for result in [pool.submit(job, batch, validation, method, seed, fixed_output=fixed, selected_reference=reference)
                       for method, seed, batch, reference in pending]:
            result.result()
    score_expert_checkpoints(fixed, fixed_roots)
    score_expert_checkpoints(selected, selected_roots)


def evaluate_phase_frozen(output, protocol, original, workers):
    fixed_roots, selected_roots = comparison_roots(output)
    fixed, selected = fixed_roots[BASELINE], selected_roots[LOCAL[0]]
    reference = output / "hammer-reference.npz"
    jobs = [(fixed, method, seed) for method, seed in paired_jobs(ARMS)
            if not (fixed / method / str(seed) / "evaluation.json").exists()]
    shared = []
    for method, seed in paired_jobs(LOCAL):
        target = selected / method / str(seed)
        final = fixed / method / str(seed)
        selected_fit, final_fit = (load_json(path / "fit.json") for path in (target, final))
        if selected_fit["policy_sha256"] == final_fit["policy_sha256"]:
            shared.append((final, target))
        else:
            jobs.append((selected, method, seed))
    evaluate = partial(evaluate_one, protocol=protocol, original=original, reference_path=reference)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for result in [pool.submit(evaluate, root, method=method, seed=seed) for root, method, seed in jobs]:
            result.result()
    for final, target in shared:
        for filename in ("evaluation.json", "hammer-rollouts.npz"):
            shutil.copyfile(final / filename, target / filename)
    verify_runs(fixed_roots, protocol, original)
    verify_runs(selected_roots, protocol, original)
    phase_frozen_report(output, fixed_roots, selected_roots, protocol["tasks"], len(jobs))


def recovery_rows(overall, hammer=HAMMER):
    rates = {(r["method"], r["seed"]): r[hammer] for r in overall}
    rows = []
    for method, seed in paired_jobs(LOCAL):
        baseline = rates[BASELINE, seed]
        gain = rates[FROZEN_TEACHER, seed] - baseline
        local = rates[method, seed] - baseline
        rows.append(dict(method=method, seed=seed, local_gain=local, global_gain=gain,
                         recovery_ratio=local / gain if gain > 0 else None,
                         status="defined" if gain > 0 else "global_gain_nonpositive"))
    return rows


def read_rows(path, numeric=()):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row.update({name: float(row[name]) for name in numeric})
    return rows


def write_expert_summary(root):
    from phase_repair_report import paired_rows, tidy_stats

    expert = read_rows(root / "expert-action-error-by-seed.csv")
    metrics = [k for k in expert[0] if k.startswith(("error_", "growth_"))]
    for row in expert:
        row.update({key: float(row[key]) for key in metrics})
    pairs = paired_rows(expert, metrics, by=("phase",), references=ARMS[:-1], methods=ARMS[1:])
    write_csv(root / "expert-action-error-summary.csv", tidy_stats(expert, metrics, by=("method", "phase")))
    write_csv(root / "expert-action-error-paired-deltas.csv", pairs)
    write_csv(root / "expert-action-error-paired-summary.csv", tidy_stats(pairs, metrics, by=("method", "reference", "phase")))
    return expert


def phase_and_error_plot(output, phases, expert):
    from phase_repair_report import EVENT_LABELS, finish_figure, plt
    from replay_results import mean_sd

    fig, axes = plt.subplots(2, 1, figsize=(9.4, 6), layout="constrained")
    width = .15
    expert_labels = (*EVENT_LABELS[:2], *EVENT_LABELS[3:])
    for i, method in enumerate(ARMS):
        completion = [mean_sd([100 * r["completion_rate"] for r in phases if r["method"] == method and r["phase"] == p])
                      for p in EVENTS]
        error = [mean_sd([r["error_l2"] for r in expert if r["method"] == method and r["phase"] == p])
                 for p in PHASES]
        for ax, stats in zip(axes, (completion, error), strict=True):
            ax.bar(np.arange(len(stats)) + (i - 2) * width, [r["mean"] for r in stats], width,
                   yerr=[r["std"] for r in stats], capsize=2, color=COLORS[i], label=LABELS[i])
    axes[0].set(xticks=range(len(EVENTS)), xticklabels=EVENT_LABELS, ylabel="Completion (%)", ylim=(0, 108))
    axes[1].set(xticks=range(len(PHASES)), xticklabels=expert_labels, ylabel="Expert action error\n(mean squared L2)")
    for ax in axes:
        ax.grid(axis="y", alpha=.18)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=5, frameon=False)
    finish_figure(fig, output, "hammer-phases-and-error.png")


def selection_plot(output, selection, counts, overlap):
    from phase_repair_report import finish_figure, plt
    from replay_results import mean_sd

    fig, (mix, coverage, common) = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    bottom = np.zeros(len(LOCAL))
    for i, name in enumerate(CLASSES):
        share = np.array([100 * np.mean([r["share"] for r in counts if r["phase"] == name and r["method"] == m])
                          for m in LOCAL])
        mix.bar(np.arange(len(LOCAL)), share, bottom=bottom, color=COLORS[i], label=name.replace("_", " ").capitalize())
        bottom += share
    mix.set(ylabel="Share of selected rows (%)", title="Phase composition", xticks=range(3), xticklabels=LABELS[2:])
    for i, method in enumerate(LOCAL):
        stats = mean_sd([100 * r["difference_coverage"] for r in selection if r["method"] == method])
        coverage.bar(i, stats["mean"], yerr=stats["std"], color=COLORS[i + 2], capsize=3)
    coverage.set(ylabel="Total squared difference covered (%)", title="Teacher difference coverage",
                 xticks=range(3), xticklabels=LABELS[2:], ylim=(0, 100))
    both = int(overlap[0]["intersection"])
    exclusive = (int(overlap[0]["union"]) - both) // 2
    common.barh(("Relational only", "Both", "High-drift only"), (exclusive, both, exclusive),
                color=(COLORS[-1], COLORS[0], COLORS[-2]))
    common.set(title=f"Selection overlap\nJaccard {overlap[0]['jaccard']:.3f}", xlabel="Rows")
    fig.legend(*mix.get_legend_handles_labels(), loc="outside upper center", ncol=5, frameon=False)
    finish_figure(fig, output, "relabeling-analysis.png")


def phase_frozen_report(output, fixed_roots, selected_roots, tasks, evaluation_jobs):
    from phase_repair_report import collect_results, overall_plot, tidy_stats, write_comparison

    for roots in (fixed_roots, selected_roots):
        fixed = roots is fixed_roots
        root = roots[LOCAL[0]]
        overall, phases, _ = collect_results(roots, tasks)
        if fixed:
            for method, seed in paired_jobs(ARMS):
                fit = load_json(roots[method] / method / str(seed) / "fit.json")
                if fit.get("checkpoint_epoch", fit["best_epoch"]) != 100:
                    raise ValueError(f"{method} seed {seed}: primary comparison requires the epoch-100 checkpoint")
        write_comparison(root, overall, phases, references=ARMS[:-1])
        expert = write_expert_summary(root)
        if fixed:
            recovery = recovery_rows(overall)
            write_csv(root / "hammer-recovery-by-seed.csv", recovery)
            write_csv(root / "hammer-recovery-summary.csv", tidy_stats(
                recovery, ("local_gain", "global_gain", "recovery_ratio"), by=("method",)))
            overall_plot(output, overall, tasks[0], current=tasks[-1],
                         arms=tuple(zip(ARMS, LABELS, COLORS, strict=True)), filename="overall-performance.png")
            phase_and_error_plot(output, phases, expert)
    metrics = ("l2", "x", "y", "z", "gripper", "difference_coverage")
    selection = read_rows(output / "selection-by-seed.csv", metrics)
    counts = read_rows(output / "selection-phases-by-seed.csv", ("relabeled", "share", "fraction_of_phase"))
    overlap = read_rows(output / "selection-overlap.csv", ("intersection", "union", "jaccard"))
    write_csv(output / "selection-summary.csv", tidy_stats(selection, metrics, by=("method",)))
    write_csv(output / "selection-phases-summary.csv", tidy_stats(
        counts, ("relabeled", "share", "fraction_of_phase"), by=("method", "phase")))
    selection_plot(output, selection, counts, overlap)
    write_json(output / "evaluation-work.json", dict(new_policy_evaluations=evaluation_jobs,
                                                     new_environment_episodes=evaluation_jobs * len(tasks) * 50,
                                                     primary_checkpoints=len(ARMS) * len(SEEDS),
                                                     auxiliary_checkpoints=len(ARMS) * len(SEEDS)))
