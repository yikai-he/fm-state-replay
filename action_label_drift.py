"""Diagnose Hammer action-label drift on fixed inputs and report the State-only Repair arm."""

import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

from artifacts import file_hash, read_verified, run_path, write_json
from data import CONTRACT, HORIZON, read_current_task
from evaluate import success_matrix
from phase_forgetting import event_times
from phase_repair import (BUDGET, REFERENCE, REPAIR_RUN, SEEDS, STAGE, STATE_ONLY,
                          load_json, replace_pairs, save_npz)
from policy import GeneralPolicy, relabel_actions
from relational_skill import PHASES, UNKNOWN, classify, phase_windows, relational_features
from weighted_bc import write_csv

COMPONENTS = ("x", "y", "z", "gripper")
CONTROLS = ("fm-baseline", "tool-use", "random")
ARMS = (CONTROLS[0], STATE_ONLY, *CONTROLS[1:])
PHASE_RUN = "hammer-phase-forgetting"


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def action_errors(prediction, target):
    """Return mean squared L2 and its component means in native action units."""
    mse = np.square(np.subtract(prediction, target, dtype=np.float64)).mean(axis=0)
    return dict(l2=float(mse.sum()), **dict(zip(COMPONENTS, mse.tolist(), strict=True)))


def relabel_repair(train, slots, anchors, teacher):
    labels = relabel_actions(teacher, torch.from_numpy(anchors["observations"]),
                             torch.from_numpy(train[2][slots])).numpy()
    state_action = replace_pairs(train, slots, anchors)
    state_only = replace_pairs(train, slots, {**anchors, "actions": labels})
    outside = np.ones(len(train[0]), dtype=bool)
    outside[slots] = False
    if (not np.array_equal(state_action[0], state_only[0])
            or not np.array_equal(state_action[2], state_only[2])
            or not all(np.array_equal(a[outside], b[outside]) for a, b in zip(train, state_only, strict=True))
            or not np.array_equal(state_only[1][slots], labels)):
        raise ValueError("The paired repair must change only the archived Hammer label rows at fixed real states")
    return state_only, state_action, labels


def cartesian_cosines(left, right):
    a, b = left[:, :3].astype(np.float64), right[:, :3].astype(np.float64)
    an, bn = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    valid = (an > 1e-8) & (bn > 1e-8)
    return np.einsum("ij,ij->i", a[valid], b[valid]) / (an[valid] * bn[valid])


def direction_statistics(teacher, expert):
    difference = teacher.astype(np.float64) - expert
    mse = action_errors(teacher, expert)
    rows = [dict(component=name, mse=mse[name], teacher_mean=float(teacher[:, i].mean(dtype=np.float64)),
                 expert_mean=float(expert[:, i].mean(dtype=np.float64)), bias=float(difference[:, i].mean()),
                 opposite_sign=int((teacher[:, i] * expert[:, i] < 0).sum()), rows=len(expert))
            for i, name in enumerate(COMPONENTS)]
    cosine = cartesian_cosines(teacher, expert)
    return rows, dict(rows=len(expert), action_mse=mse["l2"] / len(COMPONENTS), squared_l2=mse["l2"],
                      cartesian_nonzero_pairs=len(cosine), cartesian_negative_cosine=int((cosine < 0).sum()),
                      cartesian_median_cosine=float(np.median(cosine)) if len(cosine) else None)


def verify_runs(locations, protocol, original):
    """Check fit seeds and identical reset banks before using archived results as controls."""
    tasks = protocol["tasks"]
    keys = ("configuration_index", "configuration_sha256", "reset_seed", "episode_length")
    for method, root in locations.items():
        for seed in SEEDS:
            target = root / method / str(seed)
            trained, evaluated = (load_json(target / name) for name in ("fit.json", "evaluation.json"))
            digest = file_hash(target / "policy.pt")
            if (digest != trained["policy_sha256"] or digest != evaluated["policy_sha256"]
                    or trained["actual_gradient_updates"] != 3800 or trained["total_sample_visits"] != 960000
                    or len(trained["history"]) != 100
                    or trained["best_epoch"] != min(trained["history"], key=lambda r: r["validation_loss"])["epoch"]
                    or (trained["method"], trained["seed"]) != (method, seed)):
                raise ValueError(f"{target}: fit does not match the paired repair protocol")
            for task in tasks:
                expected = original[STAGE]["results"][task]
                actual = evaluated["results"][task]
                signature = lambda result: [tuple(row[k] for k in keys) for row in result["per_episode"]]
                if (len(actual["per_episode"]) != 50 or signature(actual) != signature(expected)
                        or actual["ordered_task_hashes"] != protocol["environments"][task]["ordered_task_hashes"]):
                    raise ValueError(f"{target}: {task} does not match the original evaluation bank")
            if evaluated["matrix"] != success_matrix(tasks, [*original[:STAGE], evaluated], STAGE + 1):
                raise ValueError(f"{target}: inconsistent acquisition and final success rates")


def prepare_state_only(output, source, cfg, provenance, train, validation, teacher_path, entries):
    output_parent = run_path(REPAIR_RUN)
    past = load_json(output_parent / "protocol.json")
    if past != json.loads(json.dumps(provenance)) or any(provenance["teacher_label_max_error"].values()):
        raise ValueError("The archived controls or original replay labels do not match these exact inputs")
    protocol = json.loads(read_verified(source / "protocol.json", provenance["evaluation_protocol_sha256"]))
    original = [load_json(source / "evaluation" / f"stage-{k}.json") for k in range(STAGE + 1)]
    verify_runs(dict.fromkeys(CONTROLS, output_parent), protocol, original)
    past_audit = load_json(output_parent / "repair-audit.json")
    slots = np.array(past_audit["methods"]["tool-use"]["training_row"], dtype=np.intp)
    anchors = load_arrays(output_parent / "anchors-tool-use.npz")
    hammer = cfg["tasks"][0]
    entry = entries[hammer]
    obs, actions, split, _ = read_current_task(Path(cfg["data_root"]), hammer, entry)
    episodes, steps, phase = (anchors[key] for key in ("episode_id", "timestep", "phase"))
    ref_path = run_path(REFERENCE) / "expert-reference.npz"
    reference = load_arrays(ref_path)
    tool = PHASES.index("tool_use")
    source_rows = np.array(provenance["splits"][hammer]["train_ids"])[:, None] * HORIZON + np.arange(HORIZON)
    if (past_audit["budget"] != BUDGET or past_audit["hammer_training_rows"] != 1200
            or past_audit["archive_sha256"] != entry["sha256"]
            or past_audit["reference_sha256"] != file_hash(ref_path)
            or past_audit["teacher_sha256"] != provenance["teacher_sha256"]
            or past_audit["generator_sha256"] != provenance["generator_sha256"]
            or len(slots) != BUDGET or len(set(zip(episodes, steps))) != BUDGET
            or not np.all((slots >= 0) & (slots < 1200))
            or not np.array_equal(source_rows.ravel()[slots], past_audit["methods"]["tool-use"]["generated_archive_row"])
            or not set(episodes).issubset(split[0]) or set(episodes).intersection(split[1])
            or not np.all(phase == tool) or not np.all(reference["valid"][episodes, tool])
            or not np.all((steps >= reference["start"][episodes, tool]) & (steps < reference["stop"][episodes, tool]))
            or not np.array_equal(obs.numpy()[episodes, steps], anchors["observations"])
            or not np.array_equal(actions.numpy()[episodes, steps], anchors["actions"])):
        raise ValueError("The saved Tool-use repair rows do not match the original training archive and windows")
    teacher, _ = GeneralPolicy.load(teacher_path, expected_policy_type="deterministic")
    teacher.requires_grad_(False)
    state_only, state_action, labels = relabel_repair(train, slots, anchors, teacher)
    stats_model = {key: reference[key] for key in ("mean", "sd", "limits")}
    outcomes = [classify(relational_features(batch[0][:1200]), **stats_model)
                for batch in (train, state_only, state_action)]
    if (not np.array_equal(outcomes[0][0], outcomes[1][0]) or not np.all(outcomes[1][0][slots] == tool)
            or not all(np.array_equal(a, b, equal_nan=True) for a, b in zip(*outcomes[1:], strict=True))):
        raise ValueError("Repaired states changed phases or disagree in state-only relational statistics")
    medians = [float(np.median(score[class_id == tool])) for class_id, score, _ in outcomes]
    with (output_parent / "replay-quality.csv").open(newline="") as stream:
        old_medians = {r["method"]: float(r["median_d"]) for r in csv.DictReader(stream) if r["phase"] == "tool_use"}
    if medians != [old_medians[CONTROLS[0]], old_medians["tool-use"], old_medians["tool-use"]]:
        raise ValueError("Reconstructed reparations do not match the prior replay quality")

    output.mkdir()
    write_json(output / "protocol.json", dict(**provenance, repair_run=REPAIR_RUN))
    (output / "hammer-reference.npz").write_bytes((output_parent / "hammer-reference.npz").read_bytes())
    save_npz(output / "repaired-actions.npz", observations=anchors["observations"], expert_actions=anchors["actions"],
             teacher_actions=labels, episode_id=episodes, timestep=steps, phase=phase, training_row=slots,
             generated_archive_row=source_rows.ravel()[slots])
    rows, direction = direction_statistics(labels, anchors["actions"])
    write_csv(output / "repaired-action-components.csv", rows)
    digest = lambda arrays: [sha256(a.tobytes()).hexdigest() for a in arrays]
    write_json(output / "state-only-audit.json", dict(
        source_kind="retrospective_oracle", source_anchors_sha256=file_hash(output_parent / "anchors-tool-use.npz"),
        source_audit_sha256=file_hash(output_parent / "repair-audit.json"),
        state_only_train_sha256=digest(state_only), state_action_train_sha256=digest(state_action),
        baseline_train_sha256=digest(train), validation_sha256=digest(validation),
        changed_action_rows_vs_state_action=int(np.any(labels != anchors["actions"], axis=1).sum()),
        tool_use_median_d=dict(zip((CONTROLS[0], STATE_ONLY, CONTROLS[1]), medians)), **direction))
    print(f"Verified resets, slots, labeler, and relational D for all {len(slots)} fixed repair rows.", flush=True)
    return state_only


def action_phases(windows, horizon):
    labels = np.full((len(windows["start"]), horizon), UNKNOWN, dtype=np.int8)
    steps = np.arange(horizon)
    for phase in range(len(PHASES)):
        mask = (windows["valid"][:, phase, None] & (steps >= windows["start"][:, phase, None])
                & (steps < windows["stop"][:, phase, None]))
        if np.any(labels[mask] != UNKNOWN):
            raise ValueError("Overlapping expert phase windows")
        labels[mask] = phase
    return labels


def drift_table(expert, expert_pred, expert_phase, generated_pred, generated_phase):
    anchor_error = {phase: action_errors(expert_pred[0][expert_phase == i], expert[expert_phase == i])
                    for i, phase in enumerate(PHASES)}
    rows = []
    for stage, (ep, gen) in enumerate(zip(expert_pred, generated_pred, strict=True)):
        for i, phase in enumerate(PHASES):
            e, g = expert_phase == i, generated_phase == i
            error = action_errors(ep[e], expert[e])
            growth = {key: value - anchor_error[phase][key] for key, value in error.items()}
            drift = action_errors(ep[e], expert_pred[0][e])
            label_drift = action_errors(gen[g], generated_pred[0][g])
            rows.append(dict(stage=stage, phase=phase, expert_rows=int(e.sum()), fixed_generated_rows=int(g.sum()),
                             **{f"{prefix}_{name}": val for prefix, values in (
                                 ("expert_error", error), ("expert_growth", growth),
                                 ("policy_drift", drift), ("generated_label_drift", label_drift))
                                for name, val in values.items()}))
    return rows


def analyze_actions(output, source, cfg, reference_run):
    """Re-score verified expert states and one archived replay packet on all five checkpoints."""
    torch.set_num_threads(1)
    manifest = json.loads(read_verified(cfg["dataset_manifest"], cfg["dataset_manifest_sha256"]))["tasks"]
    hammer = cfg["tasks"][0]
    entry = manifest[hammer]
    reference_provenance = load_json(reference_run / "provenance.json")
    phase_run = run_path(PHASE_RUN)
    phase_provenance = load_json(phase_run / "protocol.json")["expert"]
    expert = load_arrays(phase_run / "held-out-expert.npz")
    reference = load_arrays(reference_run / "expert-reference.npz")
    obs, actions, split, _ = read_current_task(Path(cfg["data_root"]), hammer, entry)
    held = expert["trajectory_id"]
    times = event_times(expert)
    windows = phase_windows(times, expert["success_flags"])
    labels = action_phases(windows, HORIZON)
    if (str(source) != reference_provenance["fm_run"]
            or entry["sha256"] != reference_provenance["expert"]["archive_sha256"]
            or entry["sha256"] != phase_provenance["archive_sha256"]
            or not np.array_equal(held, split[1]) or not np.array_equal(held, reference["validation_ids"])
            or not np.array_equal(expert["archived_observations"], obs.numpy()[held])
            or not np.array_equal(expert["actions"], actions.numpy()[held])
            or not np.array_equal(times, reference["times"][held])
            or not np.array_equal(times, phase_provenance["first_event_state"])
            or np.any(labels == UNKNOWN)):
        raise ValueError("Held-out expert states or physical phase windows changed")
    dirs = [source / f"stage_{k}_{task}" for k, task in enumerate(cfg["tasks"])]
    reports = [load_json(path / "report.json") for path in dirs]
    acquisition_split = reports[0]["splits"][hammer]
    if (entry["sha256"] != reports[0]["current_archive_sha256"]
            or acquisition_split != dict(train_ids=split[0], validation_ids=split[1])):
        raise ValueError("The fixed expert observations overlap the original acquisition training split")
    replay_info = reports[-1]["replay"][hammer]
    with np.load(BytesIO(read_verified(dirs[-1] / "replay_0.npz", replay_info["archive_sha256"]))) as saved:
        generated = dict(saved)
    generated_labels, _, _ = classify(relational_features(generated["observations"]),
                                      reference["mean"], reference["sd"], reference["limits"])
    if (not np.all(generated["task_ids"] == 0) or not np.all(np.bincount(generated_labels, minlength=5)[:UNKNOWN])
            or not np.all(np.bincount(labels.ravel(), minlength=4))):
        raise ValueError("The fixed diagnostic inputs are missing a Hammer phase")
    shape = expert["actions"].shape
    expert_obs = torch.from_numpy(expert["archived_observations"]).flatten(0, 1)
    generated_obs = torch.from_numpy(generated["observations"])
    expert_ids, generated_ids = torch.zeros(len(expert_obs), dtype=torch.long), torch.from_numpy(generated["task_ids"])
    expert_pred, generated_pred, lineage = [], [], []
    for stage, (path, report) in enumerate(zip(dirs, reports, strict=True)):
        checkpoint = path / "policy.pt"
        digest = file_hash(checkpoint)
        if (digest != report["policy_sha256"]
                or load_json(reference_run / f"fm-stage-{stage}.json")["policy_sha256"] != digest):
            raise ValueError(f"{path}: policy does not match the relational analysis")
        policy, metadata = GeneralPolicy.load(checkpoint, expected_policy_type="deterministic")
        if (metadata["stage"] != stage or policy.task_order != tuple(cfg["tasks"])
                or metadata["data_contract"] != CONTRACT):
            raise ValueError(f"{path}: unexpected General Policy input or task order")
        next_stage = stage + 1 if stage < STAGE else None
        if next_stage is not None:
            for record in reports[next_stage]["replay"].values():
                if (record["teacher_checkpoint_sha256"] != digest
                        or record["generator_checkpoint_sha256"] != report["generator_sha256"]):
                    raise ValueError(f"Stage {next_stage} replay does not trace to Stage {stage}")
        policy.requires_grad_(False)
        domain_pred = relabel_actions(policy, expert_obs, expert_ids)
        expert_pred.append(domain_pred.numpy().reshape(shape))
        generated_pred.append(relabel_actions(policy, generated_obs, generated_ids).numpy())
        lineage.append(dict(model_stage=stage, teacher_for_replay_stage=next_stage, policy_sha256=digest,
                            generator_sha256=report["generator_sha256"]))
    if not np.array_equal(generated_pred[STAGE - 1], generated["actions"]):
        raise ValueError("The corresponding teacher could not reproduce the archived Hammer labels exactly")
    expert_pred, generated_pred = np.stack(expert_pred), np.stack(generated_pred)
    save_npz(output / "fixed-input-actions.npz", stage=np.arange(STAGE + 1), expert_trajectory_id=held,
             expert_timestep=np.arange(HORIZON), expert_phase=labels, expert_action=expert["actions"],
             expert_prediction=expert_pred, generated_archive_row=np.arange(len(generated_labels)),
             generated_phase=generated_labels, generated_group=generated["group_ids"],
             generated_timestep=generated["timesteps"], generated_prediction=generated_pred,
             generated_original_actions=generated["actions"])
    rows = drift_table(expert["actions"], expert_pred, labels, generated_pred, generated_labels)
    write_csv(output / "phase-action-drift.csv", rows)
    with (reference_run / "matched-fm-degradation.csv").open(newline="") as stream:
        state = {(int(r["stage"]), r["phase"]): r for r in csv.DictReader(stream)}
    by_stage = {(r["stage"], r["phase"]): r for r in rows}
    for row in rows:
        stage, phase = row["stage"], row["phase"]
        current = state[stage, phase]
        previous = state[stage - 1, phase] if stage else None
        row.update(generator_stage=stage, replay_stage_using_generator=lineage[stage]["teacher_for_replay_stage"],
                   generated_d=float(current["generated_D"]), generated_d_change=float(current["generated_D_change"]),
                   generated_share=float(current["generated_share"]), completion=float(current["policy_completion"]),
                   completion_drop=float(current["policy_completion_drop"]), replay_input_model_stage=stage - 1 if stage else None,
                   previous_generator_d=float(previous["generated_D"]) if previous else None,
                   previous_teacher_label_drift=by_stage[stage - 1, phase]["generated_label_drift_l2"] if stage else None)
    write_csv(output / "matched-state-action-behavior.csv", rows)
    write_json(output / "action-drift-provenance.json", dict(
        expert_archive_sha256=entry["sha256"], held_out_episode_ids=held.tolist(),
        held_out_trace_sha256=file_hash(phase_run / "held-out-expert.npz"), expert_rows=expert_obs.shape[0],
        generated_archive_sha256=replay_info["archive_sha256"], generated_rows=len(generated_labels),
        generated_unknown_rows=int((generated_labels == UNKNOWN).sum()), lineage=lineage,
        archived_stage_4_hammer_label_max_error=0.0,
        phase_names=PHASES, action_components=COMPONENTS,
        generated_d_source="Archived matched FM checkpoint probes. These are separate from the fixed Stage 4 replay packet."))
    return rows


def plot(output, rows, overall, tasks):
    from phase_repair_report import COLORS, EVENT_LABELS, finish_figure, plt
    from replay_results import mean_sd

    labels = (*EVENT_LABELS[:2], *EVENT_LABELS[3:])
    styles = dict(expert_error_l2=("Expert error", "#566478"), policy_drift_l2=("Policy drift", "#cc7449"),
                  generated_label_drift_l2=("Fixed replay label drift", "#419ab2"),
                  expert_growth_l2=("Expert error growth", "#566478"))
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(8, 5.4), layout="constrained")
    for ax, phase, label in zip(axes.flat, PHASES, labels, strict=True):
        samples = [r for r in rows if r["phase"] == phase]
        for metric in ("expert_error_l2", "policy_drift_l2", "generated_label_drift_l2"):
            name, color = styles[metric]
            ax.plot(range(STAGE + 1), [float(r[metric]) for r in samples], "o-", color=color, label=name)
        ax.set(title=label, xticks=range(STAGE + 1))
        ax.grid(alpha=.22)
    fig.supxlabel("General Policy checkpoint stage")
    fig.supylabel("Mean squared L2 in native action units")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False)
    finish_figure(fig, output, "phase-action-drift.png")

    fig, axes = plt.subplots(3, 4, sharex=True, sharey="row", figsize=(10, 5.8), layout="constrained")
    for col, phase in enumerate(PHASES):
        samples = [r for r in rows if r["phase"] == phase]
        x = range(STAGE + 1)
        axes[0, col].set_title(labels[col])
        axes[0, col].plot(x, [float(r["generated_d_change"]) for r in samples], "o-", color=COLORS[3])
        for metric in ("expert_growth_l2", "policy_drift_l2"):
            name, color = styles[metric]
            axes[1, col].plot(x, [float(r[metric]) for r in samples], "o-", color=color, label=name)
        axes[2, col].plot(x, [100 * float(r["completion_drop"]) for r in samples], "o-", color="#735592")
        for ax in axes[:, col]:
            ax.axhline(0, color="0.75", linewidth=.7, zorder=0)
            ax.set(xticks=x)
            ax.grid(alpha=.18)
    for ax, label in zip(axes[:, 0], ("Generated ΔD", "Action change\n(squared L2)", "Completion\ndrop (pp)"), strict=True):
        ax.set_ylabel(label)
    fig.supxlabel("Same-stage generator and policy checkpoints")
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    finish_figure(fig, output, "state-action-behavior.png")

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6), layout="constrained")
    headings = ("Final average performance", "Average forgetting", "Hammer success", "Stick Pull success")
    for ax, metric, title in zip(axes.flat, ("average_performance", "forgetting", tasks[0], tasks[-1]),
                                 headings, strict=True):
        for i, method in enumerate(ARMS):
            scores = [100 * row[metric] for row in overall if row["method"] == method]
            stats = mean_sd(scores)
            ax.bar(i, stats["mean"], yerr=stats["std"], color=COLORS[i], capsize=3, alpha=.85)
            ax.scatter(i + np.linspace(-.11, .11, len(scores)), scores, color="#24262b", s=13, zorder=3)
        ax.set(title=title, ylabel="Percentage points" if metric == "forgetting" else "Percent", xticks=range(4),
               xticklabels=("FM Baseline", "State-only", "State-action", "Random"))
        ax.grid(axis="y", alpha=.2)
    finish_figure(fig, output, "repair-comparison.png")


def repair_report(output, old, evaluation_protocol, original):
    from phase_repair_report import collect_results, write_comparison

    locations = {method: output if method == STATE_ONLY else old for method in ARMS}
    verify_runs({STATE_ONLY: output}, evaluation_protocol, original)
    tasks = evaluation_protocol["tasks"]
    overall, phases, _ = collect_results(locations, tasks)
    write_comparison(output, overall, phases, references=(CONTROLS[0], STATE_ONLY))
    with (output / "matched-state-action-behavior.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    plot(output, rows, overall, tasks)
