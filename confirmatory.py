"""Fixed-final, one-task-at-a-time relabeling on independent goal-relative CW5 archives."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from importlib.metadata import version
import json
from multiprocessing import get_context
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from action_label_drift import action_errors, load_arrays
from artifacts import file_hash, read_verified, run_path, write_json
from confirmatory_phases import HAMMER, PHASE_NAMES, features, fit_task_references, windows_for
from data import CONTRACT, HORIZON, OBSERVATION_DIM
from evaluate import rollout_task, success_matrix
from frozen_teacher import BASELINE
from phase_forgetting import capture_state, check_parity, complete_trace, event_times, phase_counts, trace_arrays
from phase_frozen_teacher import ARMS, LOCAL, patch_actions
from phase_repair import FROZEN_TEACHER, SEEDS, SOURCE, STAGE, fit_one, load_json, original_inputs, save_npz
from policy import GeneralPolicy, relabel_actions
from relational_skill import UNKNOWN, align, classify, deviation
from weighted_bc import write_csv

SEED0_FIXED = "hammer-phase-frozen-teacher"


def selection_indices(labels, difference, phase_count, seed):
    """Use one non-Unknown candidate pool and one fixed 15% budget."""
    candidates = np.flatnonzero(labels != UNKNOWN)
    budget = len(labels) * 15 // 100
    if len(candidates) < budget or not budget:
        raise ValueError(f"{len(candidates)} known snapshots cannot support a {budget}-row budget")
    if not np.isfinite(difference).all() or len(difference) != len(labels):
        raise ValueError("Invalid teacher action difference")
    groups = [np.flatnonzero(labels == phase) for phase in range(phase_count)]
    means = [float(difference[g].mean()) if len(g) else None for g in groups]
    random = np.random.default_rng(seed).choice(candidates, budget, replace=False)
    high = candidates[np.argsort(-difference[candidates], kind="stable")[:budget]]
    left, chosen = budget, []
    rng = np.random.default_rng(seed + 100_000)
    for phase in sorted((p for p, score in enumerate(means) if score is not None), key=lambda p: (-means[p], p)):
        rows = groups[phase]
        take = min(len(rows), left)
        chosen.extend(rows if take == len(rows) else rng.choice(rows, take, replace=False))
        left -= take
        if not left:
            break
    return dict(zip(LOCAL, map(np.sort, (random, high, np.asarray(chosen, dtype=int))), strict=True)), means


def acquisition_teacher(source, cfg, task_id):
    task = cfg["tasks"][task_id]
    directory = source / f"stage_{task_id}_{task}"
    report, path = load_json(directory / "report.json"), directory / "policy.pt"
    if file_hash(path) != report["policy_sha256"]:
        raise ValueError(f"{task}: acquisition policy hash changed")
    policy, metadata = GeneralPolicy.load(path, expected_policy_type="deterministic")
    if metadata["stage"] != task_id or metadata["data_contract"] != CONTRACT or task not in policy.task_order:
        raise ValueError(f"{task}: wrong acquisition teacher or task head")
    return policy.requires_grad_(False), path


def archived_baseline(seed):
    return run_path(SEED0_FIXED) / "fixed-final" / BASELINE / str(seed)


def jobs_for(tasks):
    return [(None, BASELINE, seed) for seed in SEEDS] + [
        (task, method, seed) for task in tasks for seed in SEEDS for method in ARMS[1:]]


def root_for(source_output, task):
    return source_output / task if task else source_output


def fit_source(output, source, cfg, project_ref, tasks, workers):
    torch.set_num_threads(1)
    train, validation, report, stage3, entries, teacher, errors = original_inputs(
        source, cfg, replay_only=bool(cfg.get("confirmatory_stage4_replay_only")))
    if any(errors.values()):
        raise ValueError("Moving teacher must reproduce all Stage 4 replay actions exactly")
    out = output / source.name
    out.mkdir()
    reference = load_json(project_ref / "provenance.json")
    settings = {k: v for k, v in cfg["bc"].items() if k != "hidden_dim"}
    timing, selected, groups, data = [], [], [], {}
    for task in tasks:
        task_id = cfg["tasks"].index(task)
        if reference[task]["archive_sha256"] != entries[task]["sha256"]:
            raise ValueError(f"{task}: phase reference belongs to different demonstrations")
        t_out = out / task
        t_out.mkdir()
        rows = np.flatnonzero(train[2] == task_id)
        states, moving = train[0][rows], train[1][rows]
        frozen_teacher, checkpoint = acquisition_teacher(source, cfg, task_id)
        started = perf_counter()
        ids = torch.full((len(states),), frozen_teacher.task_order.index(task), dtype=torch.long)
        frozen = relabel_actions(frozen_teacher, torch.from_numpy(states), ids).numpy()
        inference_seconds = perf_counter() - started
        models = load_arrays(project_ref / f"{task}-model.npz")
        started = perf_counter()
        labels, d, _ = classify(features(task, states), models["mean"], models["sd"], models["limits"])
        classification_seconds = perf_counter() - started
        difference = np.square(np.subtract(frozen, moving, dtype=np.float64)).sum(axis=1)
        phase_names = PHASE_NAMES[task]
        timing.append(dict(task=task, checkpoint_bytes=checkpoint.stat().st_size,
                           parameters=sum(p.numel() for p in frozen_teacher.parameters()), teacher_sha256=file_hash(checkpoint),
                           inference_rows=len(states), inference_batches=1, inference_seconds=inference_seconds,
                           classification_seconds=classification_seconds, reference_bytes=reference[task]["model_file_bytes"],
                           candidates=int((labels != UNKNOWN).sum()), budget=len(states) * 15 // 100))
        index = {}
        for seed in SEEDS:
            seed_rule = 100_000 + 1000 * cfg["seed"] + 10 * seed + task_id
            plan, means = selection_indices(labels, difference, len(phase_names), seed_rule)
            high, relational = (set(plan[m]) for m in LOCAL[1:])
            plan[FROZEN_TEACHER] = np.arange(len(rows))
            for method, pick in plan.items():
                corrected = patch_actions(train, rows, frozen, pick)
                keep = np.ones(len(train[0]), dtype=bool)
                keep[rows[pick]] = False
                if (corrected[0] is not train[0] or corrected[2] is not train[2]
                        or not np.array_equal(corrected[1][keep], train[1][keep])
                        or not np.array_equal(corrected[1][rows[pick]], frozen[pick])):
                    raise ValueError("A relabeling arm changed data outside its assigned action rows")
                data[task, method, seed] = corrected
                index[f"{method}_{seed}"] = rows[pick]
                selected.append(dict(task=task, method=method, seed=seed, selection_seed=seed_rule,
                                     relabeled=len(pick), difference_coverage=float(difference[pick].sum() / difference.sum())
                                     if difference.sum() > 0 else None, intersection=len(high & relational),
                                     jaccard=len(high & relational) / len(high | relational),
                                     **action_errors(frozen[pick], moving[pick])))
                for phase, name in [*enumerate(phase_names), (UNKNOWN, "unknown")]:
                    mask = labels == phase
                    groups.append(dict(task=task, method=method, seed=seed, phase=name, count=int(mask.sum()),
                                       share=float(mask.mean()), selected=int((labels[pick] == phase).sum()),
                                       mean_difference=means[phase] if phase != UNKNOWN else
                                       (float(difference[mask].mean()) if mask.any() else None),
                                       median_d=float(np.median(d[mask])) if mask.any() and phase != UNKNOWN else None))
        save_npz(t_out / "replay-labels.npz", rows=rows, frozen=frozen, moving=moving, phase=labels, d=d, **index)
    write_csv(out / "candidate-costs.csv", timing)
    write_csv(out / "selected.csv", selected)
    write_csv(out / "selected-phases.csv", groups)
    negative = cfg["tasks"][3]
    write_json(out / "protocol.json", dict(
        fm_seed=cfg["seed"], exploratory=(cfg["seed"] == 0), tasks=tasks, bc_seeds=SEEDS, moving_verification=errors,
        moving_sha256=stage3["policy_sha256"], generator_sha256=stage3["generator_sha256"], replay=report["replay"],
        fixed_gradient_updates=3800, observation_sha256=sha256(train[0].tobytes()).hexdigest(),
        validation_sha256=[sha256(array.tobytes()).hexdigest() for array in validation],
        push_back_negative_control=dict(same_checkpoint=True, teacher_sha256=stage3["policy_sha256"],
                                       verified_max_action_difference=errors[negative], training_rows=int((train[2] == 3).sum()))))
    datasets = {task: e["sha256"] for task, e in entries.items()}
    pending = jobs_for(tasks)
    if cfg["seed"] == 0:
        pending = [cell for cell in pending if cell[0] is not None]
        old_inputs = load_json(run_path(SEED0_FIXED) / "protocol.json")
        if (old_inputs["source"] != source.name or old_inputs["generator_sha256"] != stage3["generator_sha256"]
                or old_inputs["teacher_sha256"] != stage3["policy_sha256"]
                or old_inputs["splits"] != report["splits"] or old_inputs["bc"] != settings):
            raise ValueError("The fixed-final seed-0 archive used a different consolidation protocol")
        for seed in SEEDS:
            past = archived_baseline(seed)
            past_fit = load_json(past / "fit.json")
            if (file_hash(past / "policy.pt") != past_fit["policy_sha256"] or past_fit["checkpoint_epoch"] != 100
                    or past_fit["actual_gradient_updates"] != 3800):
                raise ValueError("Seed 0 Moving Teacher is not the fixed-final baseline")
    print(f"{source.name}. Starting {len(pending)} fixed-final Stage 4 fits.", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for result in [pool.submit(fit_one, root_for(out, task), teacher, settings, datasets,
                                   train if task is None else data[task, method, seed], validation, method, seed, keep_last=True)
                       for task, method, seed in pending]:
            result.result()
    diagnostics = []
    for task, method, seed in jobs_for(tasks):
        path = model_directory(out, cfg["seed"], task, method, seed) / "policy.pt"
        policy, _ = GeneralPolicy.load(path, expected_policy_type="deterministic")
        for target in tasks if task is None else (task,):
            held = load_arrays(project_ref / f"{target}-diagnostic.npz")
            states = torch.from_numpy(held["observations"].reshape(-1, OBSERVATION_DIM))
            ids = torch.full((len(states),), policy.task_order.index(target), dtype=torch.long)
            prediction = relabel_actions(policy.requires_grad_(False), states, ids).numpy().reshape(held["actions"].shape)
            for phase, name in enumerate(PHASE_NAMES[target]):
                mask = held["phase"] == phase
                errors = action_errors(prediction[mask], held["actions"][mask]) if mask.any() else dict.fromkeys(
                    ("l2", "x", "y", "z", "gripper"))
                diagnostics.append(dict(task=target, method=method, seed=seed, phase=name, rows=int(mask.sum()), **errors))
    write_csv(out / "expert-error.csv", diagnostics)


def model_directory(out, fm_seed, task, method, seed):
    if task is None and fm_seed == 0:
        return archived_baseline(seed)
    return root_for(out, task) / method / str(seed)


def record(trace, episode, state, observation, action, info):
    trace["observations"][episode, state] = observation
    if action is not None:
        trace["success_flags"][episode, state - 1] = bool(info["success"])


def evaluate_cell(out, ref, protocol, acquisition, fm_seed, all_targets, task, method, seed):
    torch.set_num_threads(1)
    path = model_directory(out, fm_seed, task, method, seed)
    fit = load_json(path / "fit.json")
    if (fit["actual_gradient_updates"] != 3800 or fit.get("checkpoint_epoch", fit["best_epoch"]) != 100
            or file_hash(path / "policy.pt") != fit["policy_sha256"]):
        raise ValueError(f"{path}: expected the fixed-final policy")
    target = root_for(out, task) / method / str(seed)
    if (target / "evaluation.json").exists():
        existing = load_json(target / "evaluation.json")
        if existing["policy_sha256"] != fit["policy_sha256"]:
            raise ValueError(f"{target}: existing evaluation belongs to a different checkpoint")
        return
    policy, metadata = GeneralPolicy.load(path / "policy.pt", expected_policy_type="deterministic")
    tasks, test = protocol["tasks"], protocol["evaluation"]
    if policy.task_order != tuple(tasks) or (metadata["stage"], metadata["seed"], metadata["method"]) != (STAGE, seed, method):
        raise ValueError(f"{path}: policy does not match the paired cell")
    targets = all_targets if task is None else (task,)
    old = load_json(path / "evaluation.json") if fm_seed == 0 and task is None else None
    results, phases = {}, {}
    for index, name in enumerate(tasks):
        if old is not None and name not in targets:
            results[name] = old["results"][name]
            continue
        trace = None
        if name in targets:
            n = test["episodes"]
            trace = trace_arrays(n) if name == HAMMER else dict(
                observations=np.empty((n, HORIZON + 1, OBSERVATION_DIM)), success_flags=np.zeros((n, HORIZON), dtype=bool))

            def callback(env, episode, state, obs, action, reward, info):
                if name == HAMMER:
                    capture_state(trace, env, episode, state, obs, action, reward, info)
                else:
                    record(trace, episode, state, obs, action, info)
        result = rollout_task(policy, name, index, protocol["environments"][name], test["seed"], test["episodes"],
                              trace=callback if trace is not None else None)
        if old is not None:
            check_parity(result, old["results"][name])
        results[name] = result
        if trace is not None:
            trace = complete_trace(trace) if name == HAMMER else trace
            windows = windows_for(name, trace)
            reference = load_arrays(ref / f"{name}-model.npz")
            curves = align(features(name, trace["observations"], temporal=True), windows)
            d, _, _ = deviation(curves, reference["mean"], reference["sd"])
            rows = {}
            for i, phase in enumerate(PHASE_NAMES[name]):
                finite = d[np.isfinite(d[:, i]), i]
                completed = int(windows["complete"][:, i].sum())
                rows[phase] = phase_result(n, completed, int(windows["ordered"][:, i].sum()),
                                          int(windows["at_risk"][:, i].sum()), finite)
            if name == HAMMER:
                complete, ordered, at_risk = phase_counts(event_times(trace))
                rows["nail_advancement"] = phase_result(n, int(complete[2]), int(ordered[2]), int(at_risk[2]), [])
            phases[name] = rows
    row = dict(stage=STAGE, results=results)
    matrix = success_matrix(tasks, [*acquisition, row], len(tasks))
    target.mkdir(exist_ok=True, parents=True)
    write_json(target / "evaluation.json", dict(**row, matrix=matrix, phases=phases, policy_sha256=fit["policy_sha256"]))
    print(f"FM {fm_seed} {task or 'shared'} {method} BC {seed}: {matrix['R'][STAGE]}", flush=True)


def phase_result(n, completed, ordered, at_risk, finite):
    return dict(completed=completed, missing=n - completed, episodes=n, completion=completed / n,
                ordered_completed=ordered, at_risk=at_risk, conditional=ordered / at_risk if at_risk else None,
                aligned=len(finite), median_d=float(np.median(finite)) if len(finite) else None)


def evaluate_sources(output, sources, workers):
    ref = output / "references"
    for name in sources:
        source, out = run_path(name), output / name
        cfg = load_json(source / "config.json")
        protocol = json.loads(read_verified(source / "protocol.json", cfg["evaluation_protocol_sha256"]))
        for package, expected in protocol["runtime"].items():
            if version(package) != expected:
                raise ValueError(f"Evaluation requires {package} {expected}")
        acquisition = [load_json(source / "evaluation" / f"stage-{k}.json") for k in range(STAGE)]
        if any(row["protocol_sha256"] != cfg["evaluation_protocol_sha256"] for row in acquisition):
            raise ValueError("Acquisition checkpoints used a different evaluation protocol")
        tasks = load_json(out / "protocol.json")["tasks"]
        go = partial(evaluate_cell, out, ref, protocol, acquisition, cfg["seed"], tasks)
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            for result in [pool.submit(go, *cell) for cell in jobs_for(tasks)]:
                result.result()
    from confirmatory_report import report
    report(output, sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--fm-runs", nargs="+", required=True)
    parser.add_argument("--tasks", choices=tuple(PHASE_NAMES), nargs="+", default=list(PHASE_NAMES))
    parser.add_argument("--eval-python", type=Path)
    parser.add_argument("--train-workers", type=int, default=8)
    parser.add_argument("--eval-workers", type=int, default=10)
    parser.add_argument("--evaluate", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = run_path(args.run)
    if args.evaluate:
        evaluate_sources(output, args.fm_runs, args.eval_workers)
        return
    baseline = load_json(run_path(SOURCE) / "config.json")
    configurations = {name: load_json(run_path(name) / "config.json") for name in args.fm_runs}
    seeds = [cfg["seed"] for cfg in configurations.values()]
    if (len(seeds) != len(set(seeds)) or len(args.tasks) != len(set(args.tasks))
            or (torch.__version__, np.__version__) != (baseline["torch_version"], baseline["numpy_version"])):
        raise ValueError("Expected distinct FM seeds, distinct repair tasks and the original CPU training runtime")
    for cfg in configurations.values():
        if any(cfg[k] != baseline[k] for k in ("state_representation", "replay_budget", "bc", "generator", "tasks",
                                               "dataset_manifest_sha256", "evaluation_protocol_sha256", "device")):
            raise ValueError("Independent runs must use the original goal-relative FM and CW5 data protocol")
    output.mkdir()
    ref = output / "references"
    fit_task_references(ref, baseline, args.tasks)
    for name, cfg in configurations.items():
        fit_source(output, run_path(name), cfg, ref, tuple(args.tasks), args.train_workers)
    eval_python = args.eval_python or Path(baseline["eval_python"])
    subprocess.run([str(eval_python.absolute()), "-B", str(Path(__file__).resolve()), "--run", args.run, "--evaluate",
                    "--eval-workers", str(args.eval_workers), "--fm-runs", *args.fm_runs], check=True)


if __name__ == "__main__":
    main()
