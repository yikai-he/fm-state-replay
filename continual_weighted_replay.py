"""Compare historical timestep weighting with fixed-capacity real episodic replay on Sawyer CW5."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
import json
import math
import multiprocessing
from time import perf_counter

import numpy as np
import torch
import yaml

from artifacts import PROJECT, file_hash, read_verified, run_path, write_json
from data import CONTRACT, HORIZON, read_current_task, replay_allocation
from evaluate import rollout_task
from policy import GeneralPolicy, fit_bc
from trajectory_importance import action_difference
from weighted_bc import SEEDS, get_ape, post_success_mask, first_success, training_weights

METHODS = ("no-replay", "uniform", "post-success", "action-difference", "ape", "phase-shuffled-ape")
CAPACITY = 24  # The existing Experience Replay baseline's 24 training trajectories.


def retain(memory, current, stage, seed):
    """Use the reference baseline's seeded whole-episode eviction and balanced quotas."""
    retained = {}
    for task, quota in enumerate(replay_allocation(stage + 1, CAPACITY)):
        packet = current if task == stage else memory[task]
        if len(packet["episode"]) > quota:
            rng = np.random.default_rng(seed + 100000 + (stage + 1) * 1000 + task)
            idx = rng.choice(len(packet["episode"]), quota, replace=False)
            packet = {key: values[idx] for key, values in packet.items()}
        retained[task] = packet
    if sum(len(packet["episode"]) for packet in retained.values()) != CAPACITY:
        raise ValueError("Unexpected episodic memory size")
    return retained


def memory_report(memory, tasks):
    return dict(episodes={tasks[i]: packet["episode"].tolist() for i, packet in memory.items()},
                rows=sum(len(packet["episode"]) * HORIZON for packet in memory.values()),
                array_bytes=sum(v.nbytes for packet in memory.values() for v in packet.values()))


def training_batches(current, memory, stage, seed):
    parts, historical_weights, phase_shares = [], [], {}
    for task, packet in memory.items():
        post = post_success_mask(packet["first_success"], HORIZON)
        weights = training_weights(packet["difference"], packet["ape"], post,
                                   seed + stage * 1000 + task, phase_preserving=True)
        parts.append((packet["obs"], packet["actions"], task))
        historical_weights.append(weights.reshape(len(METHODS) - 1, -1))
        phase_shares[task] = (weights[:, post].sum(axis=1, dtype=np.float64)
                              / weights.sum(axis=(1, 2), dtype=np.float64)).tolist()
    replay = flatten([*parts, (*current, stage)])
    current_rows = len(current[0]) * HORIZON
    if not memory:
        return replay, np.ones((1, current_rows), np.float32), replay, phase_shares
    weights = np.concatenate([*historical_weights, np.ones((len(METHODS) - 1, current_rows), np.float32)], axis=1)
    # Match the replay row count with evenly spaced current episodes.
    extra = sum(len(packet["episode"]) for packet in memory.values())
    rows = np.arange(extra) * len(current[0]) // extra
    no_replay = flatten([(*current, stage), (current[0][rows], current[1][rows], stage)])
    return replay, weights, no_replay, phase_shares


def flatten(parts):
    return (np.concatenate([obs.reshape(-1, obs.shape[-1]) for obs, _, _ in parts]),
            np.concatenate([act.reshape(-1, act.shape[-1]) for _, act, _ in parts]),
            np.concatenate([np.full(len(obs) * HORIZON, task, dtype=np.int64) for obs, _, task in parts]))


def checkpoint(output, method, seed, stage):
    return output / (method if stage else "shared") / f"seed-{seed}" / f"stage-{stage}" / "policy.pt"


def fit_stage(path, previous, tasks, stage, method, seed, train, weights, validation, settings, replay):
    torch.set_num_threads(1)
    if previous is None:
        torch.manual_seed(seed)
        policy = GeneralPolicy(tasks, settings["hidden_dim"])
    else:
        policy, metadata = GeneralPolicy.load(previous, expected_policy_type="deterministic")
        if policy.task_order != tuple(tasks) or metadata["stage"] != stage - 1 or metadata["seed"] != seed:
            raise ValueError("Invalid preceding policy checkpoint")
    started = perf_counter()
    fit = fit_bc(policy, tuple(map(torch.from_numpy, train)), tuple(map(torch.from_numpy, validation)),
                 sample_weights=torch.from_numpy(weights), epochs=settings["epochs"],
                 batch_size=settings["batch_size"], learning_rate=settings["learning_rate"],
                 seed=seed + stage, current_task_id=stage, keep_last=True)
    report = dict(stage=stage, method=method, seed=seed, task=tasks[stage], epochs=fit["best_epoch"],
                  updates=fit["actual_gradient_updates"], bc_seconds=perf_counter() - started,
                  current_rows=len(train[0]) - replay["rows"], replay_rows=replay["rows"],
                  current_sample_visits=(len(train[0]) - replay["rows"]) * settings["epochs"],
                  replay_sample_visits=replay["rows"] * settings["epochs"],
                  unweighted_validation_mse=fit["validation_loss"], memory_used=replay,
                  preceding_policy_sha256=None if previous is None else file_hash(previous))
    path.parent.mkdir(parents=True, exist_ok=True)
    policy.save(path, report)
    write_json(path.with_name("fit.json"), dict(**report, policy_sha256=file_hash(path)))
    return report


def assess(path, tasks, stage, protocol):
    torch.set_num_threads(1)
    fit = json.loads(path.with_name("fit.json").read_text())
    if file_hash(path) != fit["policy_sha256"]:
        raise ValueError("Policy checkpoint differs from the completed fit")
    policy, metadata = GeneralPolicy.load(path, expected_policy_type="deterministic")
    if policy.task_order != tuple(tasks) or metadata["stage"] != stage:
        raise ValueError("Invalid evaluation policy")
    test = protocol["evaluation"]
    results = {task: rollout_task(policy, task, i, protocol["environments"][task], test["seed"], test["episodes"])
               for i, task in enumerate(tasks[:stage + 1])}
    record = dict(stage=stage, policy_sha256=fit["policy_sha256"], results=results)
    write_json(path.with_name("evaluation.json"), record)
    return record


def acquire_scores(task, obs, actions, train, root, entry, analysis):
    first = first_success(root, entry)[train]
    ape, provenance = get_ape(actions, train, entry["sha256"], analysis if task == "hammer-v3" else None)
    packet = dict(obs=obs[train], actions=actions[train], episode=np.asarray(train), first_success=first,
                  difference=action_difference(actions[train]), ape=ape)
    return packet, dict(phase=dict(source="SAC expert success trace"), first_success_timestep=first.tolist(), ape=provenance)


def train_all(pool, output, root, entries, tasks, protocol, settings, analysis):
    buffers = {seed: {} for seed in SEEDS}
    for stage, task in enumerate(tasks):
        entry = entries[task]
        obs, actions, (train, validation), _ = read_current_task(root, task, entry)
        source = json.loads(read_verified(root / entry["report"], entry["report_sha256"]))["sources"][task]
        configs = source["collection_configurations"]
        archive_ids = {row["task_data_sha256"] for row in configs}
        if len(archive_ids) != len(configs) or archive_ids & set(protocol["environments"][task]["ordered_task_hashes"]):
            raise ValueError(f"Expected distinct expert and evaluation configurations for {task}")
        obs, actions = obs.numpy(), actions.numpy()
        current = (obs[train], actions[train])
        held = flatten([(obs[validation], actions[validation], stage)])
        scoring_start = perf_counter()
        acquisition = dict(stage=stage, task=task, archive_sha256=entry["sha256"],
                           train_ids=train, validation_ids=validation)
        if stage + 1 < len(tasks):
            packet, labels = acquire_scores(task, obs, actions, train, root, entry, analysis)
            acquisition.update(labels)
        acquisition["importance_seconds"] = perf_counter() - scoring_start
        write_json(output / f"acquisition-{stage}.json", acquisition)
        del obs, actions

        futures, next_buffers = [], {}
        memory_by_seed = {}
        for seed in SEEDS:
            memory = buffers[seed]
            combined, weights, only_current, shares = training_batches(current, memory, stage, seed)
            replay = memory_report(memory, tasks)
            if stage + 1 < len(tasks):
                next_buffers[seed] = retain(memory, packet, stage, seed)
            memory_by_seed[str(seed)] = dict(before_fit=replay, after_fit=memory_report(next_buffers.get(seed, memory), tasks),
                                            post_success_weight_share={tasks[i]: dict(zip(METHODS[1:], row))
                                                                       for i, row in shares.items()})
            for i, method in enumerate(METHODS if stage else ("shared",)):
                data = only_current if method == "no-replay" else combined
                w = np.ones(len(data[0]), np.float32) if i == 0 else weights[i - 1]
                path = checkpoint(output, method, seed, stage)
                previous = checkpoint(output, method, seed, stage - 1) if stage else None
                used = memory_report({}, tasks) if method == "no-replay" else replay
                futures.append(pool.submit(fit_stage, path, previous, tasks, stage, method, seed,
                                           data, w, held, settings, used))
        expected = settings["epochs"] * math.ceil(len(combined[0]) / settings["batch_size"])
        for future in as_completed(futures):
            report = future.result()
            if report["updates"] != expected:
                raise ValueError(f"Inconsistent update budget at stage {stage}")
            print(f"Fit {task} | {report['method']} seed {report['seed']} | {report['updates']} updates", flush=True)
        write_json(output / f"memory-{stage}.json", memory_by_seed)
        buffers = next_buffers
        if stage + 1 < len(tasks):
            del packet
        del current, combined, only_current, weights, held, memory, data, w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Fresh output directory name")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="Use two stages and one epoch/rollout for validation")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(1)
    output = run_path(args.run)
    if output.exists():
        raise FileExistsError(f"Analysis output already exists: {output}")
    config = yaml.safe_load((PROJECT / "config.yaml").read_text())
    root = (PROJECT / config["data_root"]).resolve()
    manifest_path = (PROJECT / config["dataset_manifest"]).resolve()
    manifest = json.loads(manifest_path.read_text())
    protocol_sha = manifest["evaluation_sha256"]
    protocol = json.loads(read_verified(PROJECT / config["evaluation_protocol"], protocol_sha))
    tasks = config["tasks"]
    if manifest["contract"] != CONTRACT or protocol["data_contract"] != CONTRACT or protocol["tasks"] != tasks:
        raise ValueError("The archived Sawyer CW5 contracts must agree")
    for name, expected in protocol["runtime"].items():
        if version(name) != expected:
            raise ValueError(f"Evaluation requires {name} {expected}")
    settings = config["bc"]
    if args.smoke:
        tasks = tasks[:2]
        settings["epochs"] = 1
        protocol["evaluation"]["episodes"] = 1
    output.mkdir(parents=True)
    write_json(output / "protocol.json", dict(tasks=tasks, methods=METHODS, seeds=SEEDS, bc=settings,
               replay_capacity_episodes=CAPACITY, replay_capacity_rows=CAPACITY * HORIZON,
               data_manifest=str(manifest_path), data_manifest_sha256=file_hash(manifest_path),
               environment_protocol_sha256=protocol_sha, evaluation=protocol["evaluation"],
               selection="fixed final update", observation_normalization="native 39D with first-layer LayerNorm",
               runtime=dict(**protocol["runtime"], torch=version("torch")), workers=args.workers, smoke=args.smoke))
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        train_all(pool, output, root, manifest["tasks"], tasks, protocol, settings, run_path("hammer-trajectory-importance"))
        trained = perf_counter()
        print("All policies saved. Starting independent environment evaluation.", flush=True)
        jobs = {(method, seed, stage): pool.submit(assess, checkpoint(output, method, seed, stage), tasks, stage, protocol)
                for stage in range(len(tasks)) for method in (METHODS if stage else ("shared",)) for seed in SEEDS}
        keys = {future: key for key, future in jobs.items()}
        for future in as_completed(keys):
            method, seed, stage = keys[future]
            result = future.result()
            row = [f"{v['episode_success_rate']:.0%}" for v in result["results"].values()]
            print(f"Test stage {stage} | {method} seed {seed} | {' / '.join(row)}", flush=True)
    from replay_results import summarize

    summarize(output, tasks, METHODS, SEEDS)
    write_json(output / "complete.json", dict(training_wall_seconds=trained - started,
                                               evaluation_and_reporting_wall_seconds=perf_counter() - trained))
    print(output, flush=True)


if __name__ == "__main__":
    main()
