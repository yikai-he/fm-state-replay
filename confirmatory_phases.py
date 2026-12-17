"""Physical phase references fitted only on Sawyer CW5 training demonstrations."""

import json
from pathlib import Path

import numpy as np

from action_label_drift import load_arrays
from artifacts import file_hash, read_verified, run_path, write_json
from data import HORIZON, read_current_task
from phase_forgetting import event_times, ordered_events
from phase_repair import REFERENCE, save_npz
from relational_skill import (PHASES, SCALE_FLOOR, UNKNOWN, align, class_limits, classify, fit_reference,
                              phase_windows, relational_features)
from weighted_bc import write_csv

HAMMER, PUSH, FAUCET = "hammer-v3", "push-wall-v3", "faucet-close-v3"
PHASE_NAMES = {HAMMER: PHASES, PUSH: ("pre_transport", "transport", "maintenance"),
               FAUCET: ("pre_rotation", "rotation", "maintenance")}
DISPLACEMENT_M = .02
SUCCESS_M = .07
SNAPSHOT = ("ee_to_object_xyz", "object_to_goal_xyz", "ee_distance", "goal_distance", "opening")


def features(task, observations, *, temporal=False):
    if task == HAMMER:
        return relational_features(observations, temporal=temporal)
    obs = np.asarray(observations, dtype=np.float64)
    ee, obj, goal = obs[..., :3], obs[..., 4:7], obs[..., -3:]
    a, b = obj - ee, goal - obj
    fields = [a, b, np.linalg.norm(a, axis=-1, keepdims=True), np.linalg.norm(b, axis=-1, keepdims=True), obs[..., 3:4]]
    if temporal:
        fields.extend(np.linalg.norm(np.diff(v, axis=-2, prepend=v[..., :1, :]), axis=-1, keepdims=True) for v in (a, b))
    return np.concatenate(fields, axis=-1)


def object_windows(observations, success):
    """Split at first planar object/handle displacement, then first environment success."""
    obj = observations[..., 4:6]
    moved = np.linalg.norm(obj - obj[:, :1], axis=-1) >= DISPLACEMENT_M
    achieved = np.pad(success, ((0, 0), (1, 0)))  # first recorded flag is the successor of action zero.
    masks = np.stack((moved, achieved), axis=-1)
    times = np.where(masks.any(axis=1), masks.argmax(axis=1), -1)
    observed, prefix, _ = ordered_events(times)
    horizon = success.shape[1]
    maintained = observed[:, 1] & np.all(success | (np.arange(horizon) < times[:, 1:2] - 1), axis=1)
    start = np.column_stack((np.zeros(len(obj), dtype=int), times[:, 0], times[:, 1]))
    stop = np.column_stack((times, np.full(len(obj), horizon)))
    complete = np.column_stack((observed, maintained))
    ordered = np.column_stack((prefix, prefix[:, 1] & maintained))
    at_risk = np.column_stack((np.ones(len(obj), dtype=bool), ordered[:, :-1]))
    return dict(start=start, stop=stop, valid=ordered & (stop > start), complete=complete, ordered=ordered,
                at_risk=at_risk)


def windows_for(task, trace):
    if task == HAMMER:
        return phase_windows(event_times(trace), trace["success_flags"])
    return object_windows(trace["observations"], trace["success_flags"])


def action_labels(windows, horizon):
    steps = np.arange(horizon)
    labels = np.full((len(windows["start"]), horizon), UNKNOWN, dtype=np.int8)
    for phase in range(windows["start"].shape[1]):
        mask = (windows["valid"][:, phase, None] & (steps >= windows["start"][:, phase, None])
                & (steps < windows["stop"][:, phase, None]))
        if (labels[mask] != UNKNOWN).any():
            raise ValueError("Overlapping expert phase windows")
        labels[mask] = phase
    return labels


def fit_task_references(output, cfg, tasks):
    """Benchmark-independent phase truth from expert states and the v2 success predicates."""
    root = Path(cfg["data_root"])
    entries = json.loads(read_verified(cfg["dataset_manifest"], cfg["dataset_manifest_sha256"]))["tasks"]
    checks, metadata = [], {}
    output.mkdir()
    for task in tasks:
        entry = entries[task]
        obs, actions, (train, held), _ = read_current_task(root, task, entry)
        obs = obs.numpy()
        if task == HAMMER:
            path = run_path(REFERENCE) / "expert-reference.npz"
            source = load_arrays(path)
            provenance = json.loads((path.parent / "provenance.json").read_text())
            if (provenance["expert"]["archive_sha256"] != entry["sha256"]
                    or not np.array_equal(source["train_ids"], train)
                    or not np.array_equal(source["validation_ids"], held)):
                raise ValueError("The archived Hammer reference was fitted on a different expert split")
            model = {k: source[k] for k in ("mean", "sd", "limits")}
            truth = action_labels(source, HORIZON)
            model_source = file_hash(path)
            definition = "Archived Hammer physical event windows and reference."
        else:
            # Only s0..s199 are in the raw archive. No unrecorded final state is imputed.
            success = np.linalg.norm(obs[:, 1:, 4:7].astype(np.float64) - obs[:, 1:, -3:], axis=-1) <= SUCCESS_M
            report = json.loads(read_verified(root / entry["report"], entry["report_sha256"]))["sources"][task]
            if not np.array_equal(success.any(axis=1), report["episode_successes"]):
                raise ValueError(f"{task}: the physical success predicate does not reproduce the archived expert outcomes")
            windows = object_windows(obs, success)
            curves = align(features(task, obs, temporal=True), windows)
            mean, sd = fit_reference(curves[train])
            model = dict(mean=mean, sd=sd, limits=class_limits(curves[train]))
            # The final recorded state can complete a window; its successor is unknown.
            truth = action_labels(windows, HORIZON - 1)
            model_source = None
            definition = "Planar displacement of 20 mm starts transport/rotation. A 70 mm goal radius ends it."
        save_npz(output / f"{task}-model.npz", **model, scale_floor=SCALE_FLOOR)
        diagnostic = obs[held, :truth.shape[1]]
        save_npz(output / f"{task}-diagnostic.npz", observations=diagnostic, actions=actions.numpy()[held, :truth.shape[1]],
                 phase=truth[held], episode_id=np.array(held))
        predicted, _, _ = classify(features(task, diagnostic).reshape(-1, 9), **model)
        actual = truth[held].ravel()
        for i, phase in [*enumerate(PHASE_NAMES[task]), (UNKNOWN, "unknown")]:
            expected, got = actual == i, predicted == i
            correct = int((expected & got).sum())
            checks.append(dict(task=task, phase=phase, true=int(expected.sum()), predicted=int(got.sum()),
                               correct=correct, precision=correct / int(got.sum()) if got.any() else None,
                               recall=correct / int(expected.sum()) if expected.any() else None))
        metadata[task] = dict(archive_sha256=entry["sha256"], train=train, validation=held, definition=definition,
                              snapshot=SNAPSHOT if task != HAMMER else "archived Hammer representation",
                              archived_model_sha256=model_source, model_file_bytes=(output / f"{task}-model.npz").stat().st_size,
                              model_array_bytes=sum(value.nbytes for value in model.values()) + SCALE_FLOOR.nbytes)
    write_csv(output / "held-out-classification.csv", checks)
    write_json(output / "provenance.json", metadata)
