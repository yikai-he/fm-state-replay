"""Compare acquisition and moving action teachers on unchanged Hammer replay states."""

import csv
from hashlib import sha256
from io import BytesIO
import json
from time import perf_counter

import numpy as np
import torch

from action_label_drift import PHASE_RUN, action_errors, cartesian_cosines, load_arrays, verify_runs
from artifacts import file_hash, read_verified, run_path, write_json
from data import CONTRACT, HORIZON
from phase_repair import (CLASSES, FROZEN_TEACHER, REPAIR_RUN, SEEDS, STAGE, STATE_ONLY, load_json,
                          save_npz)
from policy import GeneralPolicy, relabel_actions
from relational_skill import PHASES, classify, relational_features
from weighted_bc import write_csv

HAMMER = "hammer-v3"
DRIFT_RUN = "hammer-action-label-drift"
BASELINE = "fm-baseline"
CONTROLS = (BASELINE, "random", STATE_ONLY, "tool-use")


def control_locations():
    return {method: run_path(DRIFT_RUN if method == STATE_ONLY else REPAIR_RUN) for method in CONTROLS}


def hammer_actions(teacher, observations):
    task_ids = torch.full((len(observations),), teacher.task_order.index(HAMMER), dtype=torch.long)
    return relabel_actions(teacher, torch.from_numpy(observations), task_ids).numpy()


def relabel_hammer_training(train, teacher, hammer_id):
    """Keep inputs and row order unchanged and copy only the training action array."""
    observations, moving_labels, task_ids = train
    rows = np.flatnonzero(task_ids == hammer_id)
    actions = moving_labels.copy()
    actions[rows] = hammer_actions(teacher, observations[rows])
    return (observations, actions, task_ids), rows


def teacher_differences(frozen, moving, labels, deviation):
    rows = []
    for phase, name in enumerate(CLASSES):
        mask = labels == phase
        cosine = cartesian_cosines(frozen[mask], moving[mask])
        selected_d = deviation[mask & np.isfinite(deviation)]
        components = action_errors(frozen[mask], moving[mask]) if mask.any() else dict.fromkeys(
            ("l2", "x", "y", "z", "gripper"))
        rows.append(dict(phase=name, count=int(mask.sum()), **components, xyz_cosine_valid=len(cosine),
                         xyz_cosine_mean=float(cosine.mean()) if len(cosine) else None,
                         median_state_d=float(np.median(selected_d)) if len(selected_d) else None))
    return rows


def prepare_frozen_teacher(output, source, provenance, train, validation, entries):
    controls = control_locations()
    prior = controls[BASELINE]
    drift = controls[STATE_ONLY]
    recorded = json.loads(json.dumps(provenance))
    if (load_json(prior / "protocol.json") != recorded
            or load_json(drift / "protocol.json") != dict(**recorded, repair_run=REPAIR_RUN)
            or any(provenance["teacher_label_max_error"].values())):
        raise ValueError("Archived comparisons or moving labels do not match the original training inputs exactly")
    protocol = json.loads(read_verified(source / "protocol.json", recorded["evaluation_protocol_sha256"]))
    original = [load_json(source / "evaluation" / f"stage-{k}.json") for k in range(STAGE + 1)]
    verify_runs(controls, protocol, original)
    baseline_parity = load_json(prior / "baseline-fit-parity.json")
    if not baseline_parity["bitwise_equal"]:
        raise ValueError("The archived seed-4 baseline must reproduce the original checkpoint")

    acquisition = source / f"stage_0_{HAMMER}"
    report0 = load_json(acquisition / "report.json")
    path = acquisition / "policy.pt"
    digest = file_hash(path)
    lineage = load_json(drift / "action-drift-provenance.json")
    if (digest != report0["policy_sha256"] or digest != original[0]["policy_sha256"]
            or digest != lineage["lineage"][0]["policy_sha256"]
            or provenance["teacher_sha256"] != lineage["lineage"][3]["policy_sha256"]
            or report0["current_archive_sha256"] != entries[HAMMER]["sha256"] or report0["task"] != HAMMER):
        raise ValueError("Stage 0 policy is not the verified Hammer acquisition checkpoint")
    teacher, metadata = GeneralPolicy.load(path, expected_policy_type="deterministic")
    if (metadata["stage"] != 0 or metadata["data_contract"] != CONTRACT
            or metadata["training_datasets"] != {HAMMER: entries[HAMMER]["sha256"]}):
        raise ValueError("Stage 0 teacher metadata does not match the Hammer acquisition data")
    teacher.requires_grad_(False)
    started = perf_counter()
    repaired, rows = relabel_hammer_training(train, teacher, provenance["tasks"].index(HAMMER))
    frozen_label_seconds = perf_counter() - started
    outside = np.ones(len(train[0]), dtype=bool)
    outside[rows] = False
    if (len(rows) != 1200 or repaired[0] is not train[0] or repaired[2] is not train[2]
            or not np.array_equal(repaired[1][outside], train[1][outside])
            or not np.isfinite(repaired[1][rows]).all() or np.any(np.abs(repaired[1][rows]) > 1)):
        raise ValueError("Frozen Teacher may only change bounded action labels on the 1,200 Hammer training rows")
    archive_rows = (np.array(provenance["splits"][HAMMER]["train_ids"])[:, None] * HORIZON + np.arange(HORIZON)).ravel()
    fixed = load_arrays(drift / "fixed-input-actions.npz")
    if (lineage["generated_archive_sha256"] != provenance["replay"][HAMMER]["archive_sha256"]
            or not np.array_equal(train[1][rows], fixed["generated_original_actions"][archive_rows])
            or not np.array_equal(train[1][rows], fixed["generated_prediction"][3, archive_rows])):
        raise ValueError("Moving labels or their Stage 4 archive row mapping changed")
    reference_path = prior / "hammer-reference.npz"
    reference = load_arrays(reference_path)
    started = perf_counter()
    classes, distances, _ = classify(relational_features(train[0][rows]),
                                     reference["mean"], reference["sd"], reference["limits"])
    snapshot_classification_seconds = perf_counter() - started
    if not np.array_equal(classes, fixed["generated_phase"][archive_rows]):
        raise ValueError("Hammer snapshot classes differ from the prior classifier on the same states")
    differences = teacher_differences(repaired[1][rows], train[1][rows], classes, distances)
    with (prior / "replay-quality.csv").open(newline="") as stream:
        quality = {r["phase"]: r for r in csv.DictReader(stream) if r["method"] == BASELINE}
    for row in differences:
        previous = quality[row["phase"]]
        old_d = float(previous["median_d"]) if previous["median_d"] else None
        if row["count"] != int(previous["count"]) or row["median_state_d"] != old_d:
            raise ValueError("Hammer replay phases or relational deviation differ from the prior baseline")
    output.mkdir()
    write_json(output / "protocol.json", dict(**provenance, repair_run=REPAIR_RUN, action_drift_run=DRIFT_RUN,
                                              frozen_policy_sha256=digest, frozen_teacher_stage=0))
    (output / "hammer-reference.npz").write_bytes(reference_path.read_bytes())
    write_csv(output / "teacher-action-difference.csv", differences)
    save_npz(output / "teacher-labels.npz", training_row=rows, generated_archive_row=archive_rows,
             moving=train[1][rows], frozen=repaired[1][rows], phase=classes, snapshot_d=distances)
    def array_digests(batch):
        return {key: sha256(value.tobytes()).hexdigest()
                for key, value in zip(("observations", "actions", "task_ids"), batch, strict=True)}

    write_json(output / "frozen-teacher-audit.json", dict(
        teacher_parameter_count=sum(p.numel() for p in teacher.parameters()), teacher_checkpoint_bytes=path.stat().st_size,
        teacher_checkpoint_sha256=digest, teacher_task_order=teacher.task_order, teacher_hidden_dim=teacher.hidden_dim,
        hammer_training_rows=len(rows), hammer_validation_rows=int((validation[2] == provenance["tasks"].index(HAMMER)).sum()),
        changed_action_rows=int(np.any(repaired[1][rows] != train[1][rows], axis=1).sum()),
        frozen_action_min=float(repaired[1][rows].min()), frozen_action_max=float(repaired[1][rows].max()),
        max_original_moving_label_error=max(provenance["teacher_label_max_error"].values()),
        frozen_label_seconds=frozen_label_seconds, snapshot_classification_seconds=snapshot_classification_seconds,
        baseline_training=array_digests(train), frozen_training=array_digests(repaired),
        shared_validation=array_digests(validation), shared_phase_counts_and_d=True,
        source_kind="retrospective_controlled_diagnostic"))
    print(f"Verified the moving labels and unchanged state arrays for {len(rows)} Hammer rows.", flush=True)
    return repaired


def score_expert_checkpoints(output, locations=None):
    """Evaluate the selected policies on the same six archived expert trajectories."""
    if locations is None:
        locations = {BASELINE: control_locations()[BASELINE], FROZEN_TEACHER: output}
    drift = run_path(DRIFT_RUN)
    lineage = load_json(drift / "action-drift-provenance.json")
    trace_path = run_path(PHASE_RUN) / "held-out-expert.npz"
    with np.load(BytesIO(read_verified(trace_path, lineage["held_out_trace_sha256"]))) as trace:
        obs, actions, held = (trace[key] for key in ("archived_observations", "actions", "trajectory_id"))
    fixed = load_arrays(drift / "fixed-input-actions.npz")
    if (not np.array_equal(held, fixed["expert_trajectory_id"])
            or not np.array_equal(held, lineage["held_out_episode_ids"]) or len(held) != 6
            or not np.array_equal(actions, fixed["expert_action"])):
        raise ValueError("Expert diagnostic inputs differ from the prior held-out study")
    labels = fixed["expert_phase"]
    scores, predictions = [], []
    rows = [("stage-0", None, fixed["expert_prediction"][0]),
            ("stage-3", None, fixed["expert_prediction"][3])]
    states = obs.reshape(-1, obs.shape[-1])
    for method, root in locations.items():
        for seed in SEEDS:
            checkpoint = root / method / str(seed) / "policy.pt"
            if file_hash(checkpoint) != load_json(checkpoint.with_name("fit.json"))["policy_sha256"]:
                raise ValueError(f"{checkpoint}: checkpoint changed before expert-state evaluation")
            model, metadata = GeneralPolicy.load(checkpoint, expected_policy_type="deterministic")
            if (metadata["stage"], metadata["seed"], metadata["method"]) != (STAGE, seed, method):
                raise ValueError(f"{checkpoint}: wrong diagnostic checkpoint")
            rows.append((method, seed, hammer_actions(model.requires_grad_(False), states).reshape(actions.shape)))
    masks = [labels == p for p in range(len(PHASES))]
    start = [action_errors(rows[0][2][mask], actions[mask]) for mask in masks]
    for method, seed, predicted in rows:
        predictions.append(predicted)
        for i, (phase, mask) in enumerate(zip(PHASES, masks, strict=True)):
            errors = action_errors(predicted[mask], actions[mask])
            scores.append(dict(method=method, seed=seed, phase=phase, samples=int(mask.sum()),
                               **{f"error_{key}": val for key, val in errors.items()},
                               **{f"growth_{key}": val - start[i][key] for key, val in errors.items()}))
    save_npz(output / "expert-action-predictions.npz", method=np.array([r[0] for r in rows]),
             seed=np.array([-1 if r[1] is None else r[1] for r in rows]), expert_trajectory_id=held,
             expert_timestep=np.arange(HORIZON), phase=labels, expert_action=actions, predicted=np.stack(predictions))
    write_csv(output / "expert-action-error-by-seed.csv", scores)


def plot_action_errors(output, expert, teacher):
    from phase_repair_report import COLORS, EVENT_LABELS, finish_figure, plt
    from replay_results import mean_sd

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    labels = (*EVENT_LABELS[:2], *EVENT_LABELS[3:])
    methods = (("stage-0", "Stage 0"), ("stage-3", "Stage 3"),
               (BASELINE, "Moving Teacher"), (FROZEN_TEACHER, "Frozen Teacher"))
    offsets = np.arange(len(PHASES))
    for i, (method, label) in enumerate(methods):
        selected = {phase: mean_sd([r["error_l2"] for r in expert if r["phase"] == phase and r["method"] == method])
                    for phase in PHASES}
        axes[0].errorbar(offsets + (i - 1.5) * .17, [selected[p]["mean"] for p in PHASES],
                         yerr=[selected[p]["std"] or 0 for p in PHASES], fmt="o", capsize=3,
                         label=label, color=COLORS[i])
    axes[0].set(title="Held-out expert action error", ylabel="Mean squared L2", xticks=offsets,
                xticklabels=labels, ylim=(0, None))
    axes[0].legend(frameon=False, loc="upper right", fontsize=9)
    axes[1].bar(np.arange(len(CLASSES)), [float(r["l2"]) for r in teacher], color=COLORS[0])
    axes[1].set(title="Stage 0 vs Stage 3 on fixed replay states", ylabel="Mean squared L2",
                xticks=range(len(CLASSES)), xticklabels=(*labels, "Unknown"))
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=15)
        ax.grid(axis="y", alpha=.2)
    finish_figure(fig, output, "phase-action-error.png")


def report_frozen_teacher(output, provenance, protocol, original):
    from phase_repair_report import collect_results, overall_plot, paired_rows, phase_plot, tidy_stats, write_comparison

    if (provenance["repair_run"], provenance["action_drift_run"]) != (REPAIR_RUN, DRIFT_RUN):
        raise ValueError("Frozen Teacher comparison references changed")
    locations = {**control_locations(), FROZEN_TEACHER: output}
    verify_runs({FROZEN_TEACHER: output}, protocol, original)
    tasks = protocol["tasks"]
    overall, phases, _ = collect_results(locations, tasks)
    write_comparison(output, overall, phases, references=CONTROLS, methods=(FROZEN_TEACHER,))

    with (output / "expert-action-error-by-seed.csv").open(newline="") as stream:
        expert = list(csv.DictReader(stream))
    metrics = [k for k in expert[0] if k.startswith(("error_", "growth_"))]
    for row in expert:
        row.update({key: float(row[key]) for key in metrics})
    pairs = paired_rows(expert, metrics, by=("phase",), references=(BASELINE,), methods=(FROZEN_TEACHER,))
    write_csv(output / "expert-action-error-summary.csv", tidy_stats(expert, metrics, by=("method", "phase")))
    write_csv(output / "expert-action-error-paired-deltas.csv", pairs)
    write_csv(output / "expert-action-error-paired-summary.csv", tidy_stats(pairs, metrics, by=("method", "reference", "phase")))
    with (output / "teacher-action-difference.csv").open(newline="") as stream:
        teacher = list(csv.DictReader(stream))
    arms = ((BASELINE, "Moving Teacher", "#566478"), (FROZEN_TEACHER, "Frozen Teacher", "#419ab2"))
    overall_plot(output, overall, tasks[0], current=tasks[-1], filename="frozen-vs-moving.png",
                 arms=(*arms, ("random", "Random Repair", "#6e8d55")))
    phase_plot(output, phases, arms=arms)
    plot_action_errors(output, expert, teacher)
