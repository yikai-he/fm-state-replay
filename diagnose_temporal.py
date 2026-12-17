"""Read-only final-checkpoint comparison on the SAC expert validation split."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import wasserstein_distance
import torch

from artifacts import file_hash, read_verified, run_path, write_json
from data import (
    GOAL_DIM, HORIZON, MIXED_RESIDUAL, PADDING_START, SINGLE_FRAME_TEMPORAL, STATE_DIM,
    assemble_temporal_observations, read_current_task, reconstruct_observations,
)
from flow_matching import FlowMatching
from policy import GeneralPolicy, relabel_actions
from plot_temporal import plot_task

REAL_EPISODES = 12
DRAWS_PER_EPISODE = 4
DIAGNOSTIC_SEED = 71000
BATCH_SIZE = 1600
POSITION_SLOTS = {"tcp": slice(0, 3), "object1": slice(4, 7), "object2": slice(11, 14)}
ROTATION_SLOTS = {"object1": slice(7, 11), "object2": slice(14, 18)}
ACTION_NAMES = ("x", "y", "z", "gripper")


def heldout_bank(root, task, task_id, entry, benchmark_hashes):
    """Select SAC expert validation episodes outside the benchmark bank."""
    observations, actions, (_, validation), _ = read_current_task(root, task, entry)
    source = json.loads(read_verified(root / entry["report"], entry["report_sha256"]))["sources"][task]
    configuration_ids = [row["task_data_sha256"] for row in source["collection_configurations"]]
    eligible = [i for i in validation if configuration_ids[i] not in benchmark_hashes]
    rng = np.random.default_rng(DIAGNOSTIC_SEED + task_id)
    selected = sorted(rng.choice(eligible, size=REAL_EPISODES, replace=False).tolist())
    selected_configs = [configuration_ids[i] for i in selected]
    if len(set(selected_configs)) != len(selected_configs):
        raise ValueError(f"{task} diagnostic configurations must be distinct")
    return observations[selected], actions[selected], dict(
        eligible_count=len(eligible), source_episode_ids=selected, configuration_ids=selected_configs,
        trajectory_sha256=[source["trajectory_sha256"][i] for i in selected],
        source_archive=entry["archive"], archive_sha256=entry["sha256"],
    )


def sample_groups(model, state_norm, goal_norm, task, task_id, group_goals, seed):
    goals = group_goals.repeat_interleave(HORIZON, dim=0)
    steps = torch.arange(HORIZON).repeat(len(group_goals))
    ids = torch.full((len(steps),), task_id, dtype=torch.long)
    normalized_goals = goal_norm.normalize(group_goals).repeat_interleave(HORIZON, dim=0)
    encoded = model.sample(steps, ids, normalized_goals, seed=seed, batch_size=BATCH_SIZE)
    physical = reconstruct_observations(state_norm.denormalize(encoded), goals, steps, task,
                                        state_representation=model.state_representation)
    return physical.unflatten(0, (-1, HORIZON))


def quaternion_angle_degrees(a, b):
    """Antipodally invariant geodesic distance on SO(3)."""
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    direct, antipodal = np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1)
    return np.degrees(4 * np.arctan2(np.minimum(direct, antipodal), np.maximum(direct, antipodal)))


def measure(observations, actions, task, real_anchor):
    current = observations[..., :STATE_DIM].astype(np.float64)
    previous = observations[..., STATE_DIM:2 * STATE_DIM].astype(np.float64)
    latest = current[:, 1:]
    pairs = {"adjacent": current[:, :-1], "presented": previous[:, 1:]}
    states = {"aperture": current[..., 3].ravel()}
    movements = {name: {} for name in pairs}
    gap = {"aperture_abs": np.abs(previous[:, 1:, 3] - current[:, :-1, 3]).ravel()}
    padding = PADDING_START[task]

    for entity, slots in POSITION_SLOTS.items():
        if slots.stop > padding:
            continue
        for axis, key in enumerate("xyz", start=slots.start):
            states[f"{entity}_{key}_mm"] = (1000 * current[..., axis]).ravel()
        for name, earlier in pairs.items():
            delta = 1000 * (latest[..., slots] - earlier[..., slots])
            movements[name][f"{entity}_jump_mm"] = np.linalg.norm(delta, axis=-1).ravel()
            for axis, key in enumerate("xyz"):
                movements[name][f"{entity}_delta_{key}_mm"] = delta[..., axis].ravel()
        gap[f"{entity}_gap_mm"] = (1000 * np.linalg.norm(previous[:, 1:, slots] - current[:, :-1, slots],
                                                        axis=-1)).ravel()

    for entity, slots in ROTATION_SLOTS.items():
        if slots.stop > padding:
            continue
        states[f"{entity}_angle_from_real_anchor_deg"] = quaternion_angle_degrees(
            current[..., slots], real_anchor[slots]).ravel()
        for name, earlier in pairs.items():
            movements[name][f"{entity}_rotation_deg"] = quaternion_angle_degrees(
                latest[..., slots], earlier[..., slots]).ravel()
        gap[f"{entity}_gap_deg"] = quaternion_angle_degrees(previous[:, 1:, slots], current[:, :-1, slots]).ravel()

    for name, earlier in pairs.items():
        change = (latest[..., 3] - earlier[..., 3]).ravel()
        movements[name].update(aperture_delta=change, aperture_jump=np.abs(change))
    exact = np.all(previous[:, 1:] == current[:, :-1], axis=-1)
    reset = np.all(previous[:, 0] == current[:, 0], axis=-1)
    return dict(
        state=states, adjacent=movements["adjacent"], presented=movements["presented"], history_gap=gap,
        action={name: actions[..., i].ravel() for i, name in enumerate(ACTION_NAMES)},
        history_exact_fraction=float(exact.mean()), reset_exact_fraction=float(reset.mean()),
    )


def describe(values):
    return dict(mean=float(values.mean()), median=float(np.median(values)),
                p95=float(np.quantile(values, 0.95)), max=float(values.max()))


def summarize(variants):
    reference = variants["real"]
    summaries = {}
    for key, measurement in variants.items():
        record = {metric: measurement[metric] for metric in ("history_exact_fraction", "reset_exact_fraction")}
        for section in ("state", "adjacent", "presented", "history_gap", "action"):
            record[section] = {
                name: dict(**describe(values),
                           wasserstein_to_real=float(wasserstein_distance(reference[section][name], values)))
                for name, values in measurement[section].items()
            }
        summaries[key] = record
    return summaries


def checkpoint_paths(run, tasks):
    stage = run / f"stage_{len(tasks) - 1}_{tasks[-1]}"
    report = json.loads((stage / "report.json").read_text())
    paths = {name: stage / f"{name}.pt" for name in ("generator", "policy")}
    for name, path in paths.items():
        if file_hash(path) != report[f"{name}_sha256"]:
            raise ValueError(f"Checkpoint digest differs from its stage report: {path}")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Name of the completed single-frame run")
    parser.add_argument("--absolute-run", type=Path, required=True, help="Archived absolute FM-G training directory")
    args = parser.parse_args()
    started = perf_counter()
    run = run_path(args.run)
    config, completion, protocol = (json.loads((run / name).read_text())
                                    for name in ("config.json", "complete.json", "protocol.json"))
    tasks, root = config["tasks"], Path(config["data_root"])
    if (completion["stages"] != len(tasks) or config["smoke"] or config["offline"]
            or not (run / "evaluation/success-matrix.json").is_file()
            or file_hash(run / "protocol.json") != config["evaluation_protocol_sha256"]):
        raise ValueError("Expected a complete formal run and its verified benchmark protocol")
    used = json.loads(read_verified(Path(config["dataset_manifest"]), config["dataset_manifest_sha256"]))
    absolute = checkpoint_paths(args.absolute_run.resolve(), tasks)
    single = checkpoint_paths(run, tasks)
    torch.set_num_threads(1)
    models = [FlowMatching.load(paths["generator"], expected_state_representation=representation)
              for paths, representation in ((absolute, MIXED_RESIDUAL), (single, SINGLE_FRAME_TEMPORAL))]
    teacher, _ = GeneralPolicy.load(absolute["policy"])
    teacher.requires_grad_(False)
    if teacher.task_order != tuple(tasks) or any(metadata["task_order"] != tasks or model.integration_steps != 10
                                                for model, _, _, metadata in models):
        raise ValueError("Expected matched task order and the original ten Euler steps")
    output = run / "diagnostics"
    output.mkdir(exist_ok=False)
    results, banks = {}, {}
    for task_id, task in enumerate(tasks):
        task_output = output / task
        task_output.mkdir()
        real, expert, bank = heldout_bank(root, task, task_id, used["tasks"][task],
                                         protocol["environments"][task]["ordered_task_hashes"])
        physical_goals = real[:, 0, -GOAL_DIM:]
        draw_episode = torch.arange(len(real)).repeat_interleave(DRAWS_PER_EPISODE)
        group_goals = physical_goals[draw_episode]
        draws = {}
        for key, (model, states, goals, _) in zip(("A", "C"), models):
            draws[key] = sample_groups(model, states, goals, task, task_id, group_goals, DIAGNOSTIC_SEED + task_id)
        draws["B"] = assemble_temporal_observations(draws["A"][..., :STATE_DIM], group_goals)
        obs = {"real": real, **{key: draws[key] for key in ("A", "B", "C")}}
        actions = {
            key: relabel_actions(teacher, values.flatten(0, 1),
                                 torch.full((values.shape[0] * values.shape[1],), task_id, dtype=torch.long))
            .unflatten(0, (-1, HORIZON)).numpy()
            for key, values in obs.items()
        }
        obs = {key: values.numpy() for key, values in obs.items()}
        real_anchor = obs["real"][0, 0, :STATE_DIM].astype(np.float64)
        measurements = {key: measure(values, actions[key], task, real_anchor) for key, values in obs.items()}
        if not (np.array_equal(obs["A"][..., :STATE_DIM], obs["B"][..., :STATE_DIM])
                and all(measurements[key]["history_exact_fraction"] == 1 for key in ("real", "B", "C"))):
            raise ValueError(f"History-only control or reconstruction consistency failed for {task}")
        results[task] = summarize(measurements)
        action_difference = actions["B"].astype(np.float64) - actions["A"]
        results[task]["A_to_B_action_l2"] = describe(np.linalg.norm(action_difference, axis=-1).ravel())
        results[task]["real"]["expert_action"] = {
            name: dict(**describe(expert[..., i].numpy().ravel()),
                       frozen_policy_wasserstein=float(wasserstein_distance(expert[..., i].numpy().ravel(),
                                                                             actions["real"][..., i].ravel())))
            for i, name in enumerate(ACTION_NAMES)
        }
        banks[task] = dict(**bank, physical_goals=physical_goals.tolist(), noise_seed=DIAGNOSTIC_SEED + task_id)
        np.savez_compressed(task_output / "samples.npz", expert_actions=expert.numpy(),
                            draw_episode=draw_episode.numpy(), goals=physical_goals.numpy(),
                            **{f"observations_{key}": values for key, values in obs.items()},
                            **{f"frozen_actions_{key}": values for key, values in actions.items()})
        plot_task(task_output, task, obs, actions, expert.numpy(), measurements, draw_episode.numpy())
        print(f"{task}: {len(real)} held-out episodes and {len(group_goals)} groups per arm", flush=True)

    write_json(output / "metrics.json", dict(
        variants=dict(A="absolute 36D with sampled history", B="A current states with shifted history",
                      C="single-frame 18D with shifted history", real="held-out real observations"),
        policy="Same frozen archived final 36D policy on all arms and real observations",
        checkpoints=dict(A_generator=file_hash(absolute["generator"]), C_generator=file_hash(single["generator"]),
                         teacher=file_hash(absolute["policy"])),
        source_manifest_sha256=config["dataset_manifest_sha256"], draws_per_episode=DRAWS_PER_EPISODE, banks=banks, tasks=results,
        runtime={package: version(package) for package in ("torch", "numpy", "scipy", "matplotlib")},
        seconds=perf_counter() - started,
    ))


if __name__ == "__main__":
    main()
