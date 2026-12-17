"""Re-run Sawyer CW5 Stage 4 with phase-matched Hammer replay replacements."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from importlib.metadata import version
from io import BytesIO
import json
from multiprocessing import get_context
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch

from artifacts import file_hash, read_verified, run_path, write_json
from data import ACTION_DIM, CONTRACT, HORIZON, OBSERVATION_DIM, flatten_partition, read_current_task, replay_split
from evaluate import rollout_task, success_matrix
from phase_forgetting import capture_state, check_parity, complete_trace, phase_counts, trace_arrays
from policy import GeneralPolicy, fit_bc, relabel_actions
from relational_skill import PHASES, SCALE_FLOOR, UNKNOWN, align, classify, deviation, relational_features, run_record
from weighted_bc import write_csv

SOURCE = "cw5-relative-30-seed0"
REFERENCE = "hammer-relational-skill"
REPAIR_RUN = "hammer-phase-repair-48"
STATE_ONLY = "tool-use-state-only"
FROZEN_TEACHER = "frozen-teacher"
PHASE_FROZEN_TEACHER = "phase-frozen-teacher"
METHODS = ("fm-baseline", "random", "tool-use", "maintenance")
CLASSES = (*PHASES, "unknown")
EVENTS = ("approach", "lift_proxy", "nail_advancement", "tool_use", "maintenance")
STAGE = 4
SEEDS = (4, 5, 6)
BUDGET = 48
ANCHOR_SEED = 0


def load_json(path):
    return json.loads(path.read_text())


def save_npz(path, **arrays):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def original_inputs(source, cfg, *, replay_only=False):
    tasks = cfg["tasks"]
    prior = source / f"stage_3_{tasks[3]}"
    last = source / f"stage_4_{tasks[4]}"
    previous, report = load_json(prior / "report.json"), load_json(last / "report.json")
    teacher_path = prior / "policy.pt"
    if (file_hash(teacher_path) != previous["policy_sha256"]
            or file_hash(prior / "generator.pt") != previous["generator_sha256"]
            or (not replay_only and file_hash(last / "policy.pt") != report["policy_sha256"])):
        raise ValueError("Archived checkpoints differ from the original reports")
    if replay_only and not (cfg.get("confirmatory_stage4_replay_only") and report.get("replay_only")):
        raise ValueError("A Stage 4 replay-only source requires explicit archive provenance")
    teacher, metadata = GeneralPolicy.load(teacher_path, expected_policy_type="deterministic")
    if (metadata["stage"] != 3 or teacher.task_order != tuple(tasks)
            or teacher.hidden_dim != cfg["bc"]["hidden_dim"] or metadata["data_contract"] != CONTRACT):
        raise ValueError("Stage 3 policy does not match the original curriculum")
    teacher.requires_grad_(False)
    entries = json.loads(read_verified(cfg["dataset_manifest"], cfg["dataset_manifest_sha256"]))["tasks"]
    root = Path(cfg["data_root"])
    groups, label_errors = [], {}
    for task_id, task in enumerate(tasks[:STAGE]):
        info, units = report["replay"][task], report["historical_allocation"][task]
        if (info["teacher_checkpoint_sha256"] != previous["policy_sha256"]
                or info["generator_checkpoint_sha256"] != previous["generator_sha256"]):
            raise ValueError(f"{task}: Stage 4 replay was not produced by the verified Stage 3 inputs")
        n = units * HORIZON
        with np.load(BytesIO(read_verified(last / f"replay_{task_id}.npz", info["archive_sha256"]))) as packet:
            if (not np.array_equal(packet["task_ids"], np.full(n, task_id))
                    or not np.array_equal(packet["timesteps"], np.tile(np.arange(HORIZON), units))
                    or not np.array_equal(packet["group_ids"], np.repeat(np.arange(units), HORIZON))
                    or packet["observations"].shape != (n, OBSERVATION_DIM)
                    or packet["actions"].shape != (n, ACTION_DIM)):
                raise ValueError(f"{task}: invalid archived replay layout")
            obs, actions, ids = (torch.from_numpy(packet[key]) for key in ("observations", "actions", "task_ids"))
        with torch.no_grad():
            label_errors[task] = (relabel_actions(teacher, obs, ids) - actions).abs().max().item()
        if label_errors[task] > 1e-6:
            raise ValueError(f"{task}: archived actions differ from the frozen teacher")
        groups.append((task_id, obs.unflatten(0, (units, HORIZON)), actions.unflatten(0, (units, HORIZON)),
                       replay_split(units, info["split_seed"])))
    current = tasks[STAGE]
    obs, actions, split, _ = read_current_task(root, current, entries[current])
    groups.append((STAGE, obs, actions, split))
    if entries[current]["sha256"] != report["current_archive_sha256"] or any(
        list(split) != [report["splits"][tasks[i]][key] for key in ("train_ids", "validation_ids")]
        for i, _, _, split in groups
    ):
        raise ValueError("The original Stage 4 episode partitions changed")
    train, validation = [tuple(t.numpy() for t in flatten_partition(groups, p)[:3]) for p in (0, 1)]
    if (len(train[0]), len(validation[0])) != (report["training_samples"], report["validation_samples"]):
        raise ValueError("Original Stage 4 sample counts changed")
    return train, validation, report, previous, entries, teacher_path, label_errors


def anchor_pool(expert_obs, expert_actions, split, reference):
    """Keep only training actions whose physical window and accepted snapshot class agree."""
    train_ids = np.asarray(split[0])
    if (not np.array_equal(reference["train_ids"], train_ids)
            or not np.array_equal(reference["validation_ids"], split[1])):
        raise ValueError("Hammer reference and original expert split disagree")
    episodes, steps = np.meshgrid(train_ids, np.arange(HORIZON), indexing="ij")
    true = np.full(episodes.shape, UNKNOWN)
    for phase in range(len(PHASES)):
        valid = (reference["valid"][train_ids, phase, None]
                 & (steps >= reference["start"][train_ids, phase, None])
                 & (steps < reference["stop"][train_ids, phase, None]))
        true[valid] = phase
    obs = expert_obs[train_ids].reshape(-1, OBSERVATION_DIM)
    actions = expert_actions[train_ids].reshape(-1, ACTION_DIM)
    labels, _, _ = classify(relational_features(obs), reference["mean"], reference["sd"], reference["limits"])
    keep = (true.ravel() != UNKNOWN) & (true.ravel() == labels)
    return dict(observations=obs[keep], actions=actions[keep], phase=labels[keep].astype(np.int8),
                episode_id=episodes.ravel()[keep].astype(np.int32), timestep=steps.ravel()[keep].astype(np.int32))


def proportional_counts(counts, n):
    """Largest remainder, with fixed phase order breaking ties."""
    quotas = n * counts / counts.sum()
    counts = np.floor(quotas).astype(int)
    counts[np.argsort(counts - quotas, kind="stable")[:n - counts.sum()]] += 1
    return counts


def repair_plan(labels, pool_labels, maximum, seed):
    counts = np.bincount(labels, minlength=len(CLASSES))[:UNKNOWN]
    capacities = np.minimum(counts, np.bincount(pool_labels, minlength=len(CLASSES))[:UNKNOWN])
    for n in range(min(maximum, *capacities[2:]), 0, -1):
        random = proportional_counts(counts, n)
        if np.all(random <= capacities):
            break
    else:
        raise ValueError("No common positive repair budget satisfies the phase capacities")
    rng = np.random.default_rng(seed)
    generated = [rng.permutation(np.flatnonzero(labels == p)) for p in range(UNKNOWN)]
    anchors = [rng.permutation(np.flatnonzero(pool_labels == p)) for p in range(UNKNOWN)]
    allocations = ((0, 0, 0, 0), random, (0, 0, n, 0), (0, 0, 0, n))
    return {method: tuple(np.concatenate([rows[:k] for rows, k in zip(group, allocation, strict=True)])
                          for group in (generated, anchors))
            for method, allocation in zip(METHODS, allocations, strict=True)}, n, capacities


def replace_pairs(train, slots, anchors):
    if (len(slots) != len(anchors["actions"]) or len(set(slots)) != len(slots)
            or not np.all(train[2][slots] == 0)):
        raise ValueError("Repairs must replace distinct Hammer training pairs one for one")
    obs, actions, ids = train
    obs, actions = obs.copy(), actions.copy()
    obs[slots], actions[slots] = anchors["observations"], anchors["actions"]
    return obs, actions, ids


def repair_inputs(output, source, cfg, train, report, previous, entries):
    reference_dir = run_path(REFERENCE)
    expert = load_json(reference_dir / "provenance.json")
    hammer = cfg["tasks"][0]
    entry = entries[hammer]
    if Path(expert["fm_run"]) != source or expert["expert"]["archive_sha256"] != entry["sha256"]:
        raise ValueError("Hammer reference belongs to a different source run or archive")
    obs, actions, split, _ = read_current_task(Path(cfg["data_root"]), hammer, entry)
    acquisition = load_json(source / f"stage_0_{hammer}" / "report.json")
    if (acquisition["current_archive_sha256"] != entry["sha256"]
            or acquisition["splits"][hammer] != dict(train_ids=split[0], validation_ids=split[1])):
        raise ValueError("Hammer anchors must match the original acquisition training split")
    reference_path = reference_dir / "expert-reference.npz"
    with np.load(reference_path) as saved:
        reference = {key: saved[key] for key in ("mean", "sd", "limits", "train_ids", "validation_ids",
                                                "start", "stop", "valid")}
    pool = anchor_pool(obs.numpy(), actions.numpy(), split, reference)
    with (reference_dir / "generated-phase-distribution.csv").open(newline="") as stream:
        thresholds = {row["phase"]: float(row["p95_D"]) for row in csv.DictReader(stream)
                      if row["cohort"] == "held_out" and row["phase"] in PHASES}
    model = {k: reference[k] for k in ("mean", "sd", "limits")}
    compact = dict(**model, scale_floor=SCALE_FLOOR, outlier_threshold=np.array([thresholds[p] for p in PHASES]))
    save_npz(output / "hammer-reference.npz", **compact)
    hammer_rows = np.flatnonzero(train[2] == 0)
    labels, _, _ = classify(relational_features(train[0][hammer_rows]), **model)
    plan, budget, capacities = repair_plan(labels, pool["phase"], BUDGET, ANCHOR_SEED)
    archive_rows = (np.array(report["splits"][hammer]["train_ids"])[:, None] * HORIZON
                    + np.arange(HORIZON)).ravel()
    datasets, rows, audit = {}, [], {}
    for method, (slots, ids) in plan.items():
        anchors = {key: values[ids] for key, values in pool.items()}
        train_rows = hammer_rows[slots]
        repaired = replace_pairs(train, train_rows, anchors) if len(slots) else train
        datasets[method] = repaired
        new_labels, d, _ = classify(relational_features(repaired[0][hammer_rows]), **model)
        if not np.array_equal(labels, new_labels):
            raise ValueError(f"{method}: one-to-one snapshot phase membership changed")
        if len(slots):
            save_npz(output / f"anchors-{method}.npz", **anchors)
        audit[method] = dict(replaced=len(slots), training_row=train_rows.tolist(),
                             generated_archive_row=archive_rows[slots].tolist(),
                             pairs_bytes=anchors["observations"].nbytes + anchors["actions"].nbytes,
                             phase_bytes=anchors["phase"].nbytes,
                             source_index_bytes=anchors["episode_id"].nbytes + anchors["timestep"].nbytes,
                             anchor_file_bytes=(output / f"anchors-{method}.npz").stat().st_size if len(slots) else 0)
        for phase, name in enumerate(CLASSES):
            mask = labels == phase
            known = phase < UNKNOWN and mask.any()
            rows.append(dict(method=method, phase=name, count=int(mask.sum()), share=float(mask.mean()),
                             replaced=int((labels[slots] == phase).sum()),
                             median_d=float(np.median(d[mask])) if known else None,
                             p90_d=float(np.quantile(d[mask], .9)) if known else None,
                             outlier_threshold=thresholds.get(name),
                             outlier_ratio=float((d[mask] > thresholds[name]).mean()) if known else None))
    write_csv(output / "replay-quality.csv", rows)
    write_json(output / "repair-audit.json", dict(
        source_kind="retrospective_oracle", archive_sha256=entry["sha256"], train_episode_ids=split[0],
        excluded_held_out_episode_ids=split[1], reference_sha256=file_hash(reference_path),
        generator_sha256=previous["generator_sha256"], teacher_sha256=previous["policy_sha256"],
        hammer_training_rows=len(labels), hammer_validation_rows=len(report["splits"][hammer]["validation_ids"]) * HORIZON,
        budget=budget, anchor_seed=ANCHOR_SEED, capacities=dict(zip(PHASES, capacities.tolist())),
        eligible_anchors=dict(zip(PHASES, np.bincount(pool["phase"], minlength=UNKNOWN).tolist())),
        reference_payload_bytes=sum(value.nbytes for value in compact.values()),
        reference_file_bytes=(output / "hammer-reference.npz").stat().st_size, methods=audit))
    return datasets


def fit_one(output, teacher_path, settings, training_datasets, train, validation, method, seed, *,
            fixed_output=None, selected_reference=None, keep_last=False):
    torch.set_num_threads(1)
    target = output / method / str(seed)
    started = perf_counter()
    policy, metadata = GeneralPolicy.load(teacher_path, expected_policy_type="deterministic")
    metadata = {**metadata, "stage": STAGE, "training_datasets": training_datasets, "seed": seed, "method": method}
    tensors = [tuple(torch.from_numpy(a) for a in partition) for partition in (train, validation)]

    def save(model, directory):
        directory.mkdir(parents=True)
        path = directory / "policy.pt"
        model.save(path, metadata)
        return file_hash(path)

    fixed_target = fixed_output / method / str(seed) if fixed_output else None
    final_sha = None

    def save_final(model):
        nonlocal final_sha
        final_sha = save(model, fixed_target)

    fit = fit_bc(policy, *tensors, seed=seed, current_task_id=STAGE, **settings,
                 save_final=save_final if fixed_target else None, keep_last=keep_last)
    record = dict(method=method, seed=seed, seconds=perf_counter() - started, **fit)
    if selected_reference:
        archived, _ = GeneralPolicy.load(selected_reference / "policy.pt", expected_policy_type="deterministic")
        previous = load_json(selected_reference / "fit.json")
        if (fit["best_epoch"] != previous["best_epoch"] or fit["validation_loss"] != previous["validation_loss"]
                or not all(torch.equal(value, archived.state_dict()[key]) for key, value in policy.state_dict().items())):
            raise ValueError(f"{method} seed {seed}: validation-selected checkpoint did not reproduce the archived control")
    else:
        write_json(target / "fit.json", dict(**record, policy_sha256=save(policy, target)))
    if fixed_target:
        write_json(fixed_target / "fit.json", dict(
            **{**record, **{key: fit["history"][-1][key] for key in ("train_loss", "validation_loss")}},
            policy_sha256=final_sha, selection="fixed-final", checkpoint_epoch=settings["epochs"],
            validation_selected_matches_archive=bool(selected_reference)))
    print(f"{method} seed {seed}: selected epoch {fit['best_epoch']}", flush=True)


def evaluate_one(output, protocol, original, method, seed, *, reference_path=None):
    torch.set_num_threads(1)
    started = perf_counter()
    tasks = protocol["tasks"]
    target = output / method / str(seed)
    path = target / "policy.pt"
    fit = load_json(target / "fit.json")
    if file_hash(path) != fit["policy_sha256"]:
        raise ValueError(f"Fitted checkpoint hash mismatch: {path}")
    policy, metadata = GeneralPolicy.load(path, expected_policy_type="deterministic")
    if (metadata["stage"], metadata["method"], metadata["seed"], policy.task_order) != (STAGE, method, seed, tuple(tasks)):
        raise ValueError(f"Unexpected checkpoint protocol: {path}")
    episodes = protocol["evaluation"]["episodes"]
    trace = trace_arrays(episodes)
    results = {task: rollout_task(policy, task, task_id, protocol["environments"][task],
                                  protocol["evaluation"]["seed"], episodes,
                                  trace=partial(capture_state, trace) if task_id == 0 else None)
               for task_id, task in enumerate(tasks)}
    row = dict(stage=STAGE, results=results)
    matrix = success_matrix(tasks, [*original[:STAGE], row], len(tasks))
    parity = None
    if (method, seed) == (METHODS[0], SEEDS[0]) and fit.get("selection") != "fixed-final":
        try:
            parity = {task: check_parity(results[task], original[STAGE]["results"][task]) for task in tasks}
        except ValueError as error:
            parity = {"difference": str(error)}
        print(f"Archived rollout parity: {parity}", flush=True)
    trace = complete_trace(trace)
    hammer = results[tasks[0]]
    record = run_record((method, seed), trace, hammer["ordered_task_hashes"])
    if not np.array_equal(record["success"], [ep["episode_success"] for ep in hammer["per_episode"]]):
        raise ValueError("Captured Hammer successes differ from environment evaluation")
    windows = record["windows"]
    times = record["times"]
    with np.load(reference_path or output / "hammer-reference.npz") as reference:
        d, _, _ = deviation(align(record["features"], windows), reference["mean"], reference["sd"])
    complete, numerator, denominator = phase_counts(times)
    phases = {}
    for i, name in enumerate(EVENTS):
        is_maintenance = name == "maintenance"
        count = int(windows["complete"][:, -1].sum() if is_maintenance else complete[i])
        num = int(windows["ordered"][:, -1].sum() if is_maintenance else numerator[i])
        den = int(windows["at_risk"][:, -1].sum() if is_maintenance else denominator[i])
        distances = d[:, PHASES.index(name)] if name in PHASES else np.full(episodes, np.nan)
        finite = distances[np.isfinite(distances)]
        phases[name] = dict(completed=count, episodes=episodes, missing=episodes - count,
                            completion_rate=count / episodes, ordered_completed=num, at_risk=den,
                            conditional_rate=num / den if den else None, aligned_count=len(finite),
                            median_d=float(np.median(finite)) if len(finite) else None)
    save_npz(target / "hammer-rollouts.npz", **trace, times=times, phase_complete=windows["complete"],
             phase_valid=windows["valid"], d=d, configuration_sha256=record["hashes"],
             reset_seed=np.array([ep["reset_seed"] for ep in hammer["per_episode"]]))
    write_json(target / "evaluation.json", dict(
        **row, policy_sha256=fit["policy_sha256"], matrix=matrix, phases=phases,
        archived_parity=parity, seconds=perf_counter() - started,
        unordered_hammer=int(windows["event_anomaly"].sum()),
        hammer_success_dropout=int((record["success"] & ~windows["complete"][:, -1]).sum())))
    print(f"{method} seed {seed}: CW5 success {matrix['R'][STAGE]}", flush=True)


def paired_jobs(methods=METHODS):
    return [(method, seed) for seed in SEEDS for method in methods]


def evaluate(output, part, workers):
    provenance = load_json(output / "protocol.json")
    source = run_path(provenance["source"])
    protocol = json.loads(read_verified(source / "protocol.json", provenance["evaluation_protocol_sha256"]))
    if (protocol["data_contract"] != CONTRACT or protocol["tasks"] != provenance["tasks"]
            or protocol["evaluation"]["episodes"] != 50):
        raise ValueError("The archived evaluation protocol changed")
    for package, expected in protocol["runtime"].items():
        if version(package) != expected:
            raise ValueError(f"Evaluation requires {package} {expected}, found {version(package)}")
    original = [load_json(source / "evaluation" / f"stage-{stage}.json") for stage in range(STAGE + 1)]
    if any(row["protocol_sha256"] != provenance["evaluation_protocol_sha256"] for row in original):
        raise ValueError("Archived evaluation rows have inconsistent protocols")
    job = partial(evaluate_one, output, protocol, original)
    baseline, *remaining = paired_jobs()
    if part == PHASE_FROZEN_TEACHER:
        from phase_frozen_teacher import evaluate_phase_frozen
        evaluate_phase_frozen(output, protocol, original, workers)
    elif part == "baseline":
        job(*baseline)
    else:
        jobs = paired_jobs((part,)) if part in (STATE_ONLY, FROZEN_TEACHER) else remaining
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            for result in [pool.submit(job, *pair) for pair in jobs]:
                result.result()
        if part == FROZEN_TEACHER:
            from frozen_teacher import report_frozen_teacher
            report_frozen_teacher(output, provenance, protocol, original)
        elif part == STATE_ONLY:
            from action_label_drift import repair_report
            repair_report(output, run_path(provenance["repair_run"]), protocol, original)
        else:
            from phase_repair_report import summarize
            summarize(output, provenance["tasks"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="New run name under outputs/")
    parser.add_argument("--eval-python", type=Path)
    parser.add_argument("--train-workers", type=int, default=4)
    parser.add_argument("--eval-workers", type=int, default=5)
    alternatives = parser.add_mutually_exclusive_group()
    alternatives.add_argument("--state-only", action="store_true", help=f"Add only the state-only arm to {REPAIR_RUN}")
    alternatives.add_argument("--frozen-teacher", action="store_true", help="Relabel Hammer training replay with Stage 0")
    alternatives.add_argument("--phase-frozen-teacher", action="store_true",
                              help="Compare fixed-final global and phase-specific Stage 0 relabeling")
    parser.add_argument("--evaluate", choices=("baseline", "remaining", STATE_ONLY, FROZEN_TEACHER, PHASE_FROZEN_TEACHER),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = run_path(args.run)
    if args.evaluate:
        evaluate(output, args.evaluate, args.eval_workers)
        return
    torch.set_num_threads(1)
    source = run_path(SOURCE)
    cfg = load_json(source / "config.json")
    actual_runtime = (platform.python_version(), torch.__version__, np.__version__)
    if actual_runtime != (cfg["python_version"], cfg["torch_version"], cfg["numpy_version"]):
        raise ValueError(f"Use original Python, PyTorch and NumPy versions; found {actual_runtime}")
    train, validation, report, previous, entries, teacher, label_errors = original_inputs(source, cfg)
    if report["fit_seed"] != SEEDS[0] or cfg["device"] != "cpu" or "policy" in cfg:
        raise ValueError("Expected the original deterministic CPU consolidation")
    settings = {k: v for k, v in cfg["bc"].items() if k != "hidden_dim"}
    provenance = dict(
        source=SOURCE, reference=REFERENCE, tasks=cfg["tasks"], seeds=SEEDS, generator_seed=cfg["seed"],
        generator_sha256=previous["generator_sha256"], teacher_sha256=previous["policy_sha256"],
        archived_policy_sha256=report["policy_sha256"], replay=report["replay"], splits=report["splits"],
        training_samples=report["training_samples"], validation_samples=report["validation_samples"],
        historical_allocation=report["historical_allocation"], teacher_label_max_error=label_errors, bc=settings,
        current_archive_sha256=report["current_archive_sha256"], bc_runtime=actual_runtime,
        evaluation_protocol_sha256=cfg["evaluation_protocol_sha256"])
    fit_output = output / "validation-selected" if args.phase_frozen_teacher else output
    job = partial(fit_one, fit_output, teacher, settings, {task: entries[task]["sha256"] for task in cfg["tasks"]})
    eval_python = args.eval_python or Path(cfg["eval_python"])
    command = [str(eval_python.absolute()), "-B", str(Path(__file__).resolve()), "--run", args.run,
               "--eval-workers", str(args.eval_workers), "--evaluate"]
    if args.phase_frozen_teacher:
        from phase_frozen_teacher import fit_phase_frozen
        fit_phase_frozen(output, source, provenance, train, validation, entries, job, args.train_workers)
        subprocess.run([*command, PHASE_FROZEN_TEACHER], check=True)
        return
    if args.state_only or args.frozen_teacher:
        if args.frozen_teacher:
            from frozen_teacher import prepare_frozen_teacher, score_expert_checkpoints
            repaired = prepare_frozen_teacher(output, source, provenance, train, validation, entries)
            method = FROZEN_TEACHER
        else:
            from action_label_drift import analyze_actions, prepare_state_only
            repaired = prepare_state_only(output, source, cfg, provenance, train, validation, teacher, entries)
            analyze_actions(output, source, cfg, run_path(REFERENCE))
            method = STATE_ONLY
        with ProcessPoolExecutor(max_workers=args.train_workers, mp_context=get_context("spawn")) as pool:
            for result in [pool.submit(job, repaired, validation, *pair) for pair in paired_jobs((method,))]:
                result.result()
        if args.frozen_teacher:
            score_expert_checkpoints(output)
        subprocess.run([*command, method], check=True)
        return
    output.mkdir()
    write_json(output / "protocol.json", provenance)
    baseline, *remaining = paired_jobs()
    job(train, validation, *baseline)
    rebuilt_path = output / baseline[0] / str(baseline[1]) / "policy.pt"
    archived, _ = GeneralPolicy.load(source / f"stage_4_{cfg['tasks'][-1]}" / "policy.pt")
    rebuilt, _ = GeneralPolicy.load(rebuilt_path)
    errors = {key: (value - rebuilt.state_dict()[key]).abs().max().item()
              for key, value in archived.state_dict().items()}
    rebuilt_fit = load_json(rebuilt_path.with_name("fit.json"))
    write_json(output / "baseline-fit-parity.json", dict(
        max_tensor_error=max(errors.values()), bitwise_equal=not any(errors.values()),
        archived={key: report["bc"][key] for key in ("best_epoch", "actual_gradient_updates", "validation_loss")},
        rebuilt={key: rebuilt_fit[key] for key in ("best_epoch", "actual_gradient_updates", "validation_loss")}))
    datasets = repair_inputs(output, source, cfg, train, report, previous, entries)
    subprocess.run([*command, "baseline"], check=True)
    parity = load_json(rebuilt_path.with_name("evaluation.json"))["archived_parity"]
    if "difference" in parity:
        raise ValueError(f"Archived baseline differs. Inspect baseline-fit-parity.json and evaluation.json: {parity}")
    with ProcessPoolExecutor(max_workers=args.train_workers, mp_context=get_context("spawn")) as pool:
        for result in [pool.submit(job, datasets[method], validation, method, seed) for method, seed in remaining]:
            result.result()
    subprocess.run([*command, "remaining"], check=True)


if __name__ == "__main__":
    main()
