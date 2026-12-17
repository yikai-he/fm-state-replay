"""Evaluate saved General Policies on the fixed Sawyer CW5 rollout protocol."""

import argparse
import hashlib
from importlib.metadata import version
import json
import pickle
from time import perf_counter, sleep

import numpy as np
import torch

from artifacts import file_hash, read_verified, run_path, write_json
from data import ACTION_DIM, CONTRACT, OBSERVATION_DIM
from policy import GeneralPolicy, StochasticGeneralPolicy


def rollout_task(policy, task, task_id, spec, seed, episodes, *, action_seed_base=None, trace=None):
    """Optionally observe reset state 0 and each successor state without changing the rollout."""
    import gymnasium as gym
    import metaworld

    if (spec["horizon"], spec["reward"]) != (CONTRACT["horizon"], CONTRACT["reward"]):
        raise ValueError(f"Benchmark horizon or reward differs for {task}")
    bank = metaworld.MT1(task, seed=spec["task_set_seed"]).train_tasks
    hashes = [hashlib.sha256(item.data).hexdigest() for item in bank]
    if (not hashes or len(set(hashes)) != len(hashes) or hashes != spec["ordered_task_hashes"]
            or any(item.env_name != task for item in bank)):
        raise ValueError(f"Fixed configuration bank differs for {task}")

    env = gym.make("Meta-World/MT1", env_name=task, seed=seed, reward_function_version=spec["reward"],
                   disable_env_checker=True, use_one_hot=False, terminate_on_success=False,
                   max_episode_steps=spec["horizon"])
    try:
        if (env.spec.max_episode_steps != spec["horizon"] or env.observation_space.shape != (OBSERVATION_DIM,)
                or env.action_space.shape != (ACTION_DIM,) or not np.all(env.action_space.low == -1)
                or not np.all(env.action_space.high == 1)):
            raise ValueError(f"Invalid observation, action or horizon contract for {task}")
        wrapper = env
        while wrapper is not None and not hasattr(type(wrapper), "toggle_sample_tasks_on_reset"):
            wrapper = getattr(wrapper, "env", None)
        if wrapper is None:
            raise ValueError("Expected the MT1 task-selection wrapper")
        wrapper.toggle_sample_tasks_on_reset(False)
        records = []
        for episode in range(episodes):
            index = episode % len(bank)
            item = bank[index]
            env.unwrapped.set_task(item)
            observation, _ = env.reset(seed=seed + episode)
            if (not np.array_equal(env.unwrapped._last_rand_vec, pickle.loads(item.data)["rand_vec"])
                    or not np.allclose(observation[-3:], env.unwrapped._target_pos)):
                raise ValueError(f"Reset configuration or observation goal differs for {task}")
            if trace is not None:
                trace(env.unwrapped, episode, 0, observation, None, None, None)
            total_reward, any_success = 0.0, False
            generator = None
            if action_seed_base is not None:
                action_seed = action_seed_base + episode
                generator = torch.Generator(device="cpu").manual_seed(action_seed)
            for length in range(1, spec["horizon"] + 1):
                action = (policy.act(observation, task_id) if generator is None
                          else policy.act(observation, task_id, mode="stochastic", generator=generator))
                if action.shape != (ACTION_DIM,) or not np.isfinite(action).all() or (np.abs(action) > 1).any():
                    raise ValueError("Expected one finite bounded 4D action")
                observation, reward, terminated, truncated, info = env.step(action)
                if trace is not None:
                    trace(env.unwrapped, episode, length, observation, action, reward, info)
                total_reward += float(reward)
                final_success = bool(info.get("success", False))
                any_success |= final_success
                if terminated or truncated:
                    break
            else:
                raise ValueError(f"Benchmark failed to end at its declared horizon for {task}")
            if not np.isfinite(total_reward):
                raise ValueError("Nonfinite episode return")
            records.append(dict(configuration_index=index, configuration_sha256=hashes[index],
                                reset_seed=seed + episode, episode_return=total_reward, episode_length=length,
                                episode_success=any_success, final_step_success=final_success))
            if generator is not None:
                records[-1]["action_seed"] = action_seed
    finally:
        env.close()
    return dict(
        ordered_task_hashes=hashes, per_episode=records,
        episode_success_rate=float(np.mean([row["episode_success"] for row in records])),
        final_step_success_rate=float(np.mean([row["final_step_success"] for row in records])),
        mean_episode_return=float(np.mean([row["episode_return"] for row in records])),
        mean_episode_length=float(np.mean([row["episode_length"] for row in records])),
    )


def success_matrix(tasks, reports, policy_count):
    """Use signed acquisition-to-current differences for both forgetting measures."""
    rates = [[None] * policy_count for _ in range(policy_count)]
    metrics = {}
    for stage, report in enumerate(reports):
        results = report["results"]
        if report["stage"] != stage or set(results) != set(tasks[:stage + 1]):
            raise ValueError("Expected successive rows spanning exactly the learned tasks")
        learned = [results[name]["episode_success_rate"] for name in tasks[:stage + 1]]
        if any(not 0 <= rate <= 1 for rate in learned):
            raise ValueError("Expected success rates in [0, 1]")
        rates[stage][:stage + 1] = learned
        changes = [rates[index][index] - rate for index, rate in enumerate(learned)]
        metrics[str(stage)] = dict(
            average_performance=float(np.mean(learned)),
            forgetting=float(np.mean(changes)),
            forgetting_historical_only=float(np.mean(changes[:-1])) if stage else None,
        )
    return dict(tasks=tasks[:policy_count], R=rates, metrics_by_stage=metrics)


def print_matrix(matrix):
    stage = len(matrix["metrics_by_stage"]) - 1
    names = [name.removesuffix("-v3") for name in matrix["tasks"]]
    width = max(7, *map(len, names)) + 1
    print(f"\nR matrix — stage {stage} (episode success)")
    print("Stage " + "".join(name.rjust(width) for name in names))
    for i, row in enumerate(matrix["R"][:stage + 1]):
        cells = ["-" if x is None else f"{x:.1%}" for x in row]
        print(f"{i:>5} " + "".join(cell.rjust(width) for cell in cells))
    stats = matrix["metrics_by_stage"][str(stage)]
    historical = stats["forgetting_historical_only"]
    print(f"AP {stats['average_performance']:.1%}  Forgetting {stats['forgetting']:.1%}  "
          f"Historical forgetting {'-' if historical is None else format(historical, '.1%')}\n", flush=True)


def evaluate_stage(run, cfg, protocol, stage, output, inference="deterministic"):
    reports = [json.loads((output / f"stage-{i}.json").read_text()) for i in range(stage)]
    if (output / f"stage-{stage}.json").exists():
        raise FileExistsError(f"Stage {stage} already evaluated in {output}")
    tasks = cfg["tasks"]
    directory = run / f"stage_{stage}_{tasks[stage]}"
    report = json.loads((directory / "report.json").read_text())
    path = directory / "policy.pt"
    digest = file_hash(path)
    if digest != report["policy_sha256"]:
        raise ValueError("Policy SHA-256 differs from the training report")
    policy_type = cfg.get("policy", {}).get("type", "deterministic")
    policy, metadata = GeneralPolicy.load(path, expected_policy_type=policy_type)
    if inference == "stochastic" and policy.policy_type != StochasticGeneralPolicy.policy_type:
        raise ValueError("Stochastic benchmark inference requires a squashed Gaussian checkpoint")
    if (policy.task_order != tuple(tasks) or metadata["stage"] != stage or metadata["data_contract"] != CONTRACT):
        raise ValueError("Policy curriculum, stage or data contract differs from the benchmark")
    results = {}
    started = perf_counter()
    for task_id, task in enumerate(tasks[:stage + 1]):
        print(f"  Evaluating stage {stage}  {task_id + 1}/{stage + 1}  {task}  "
              f"({cfg['evaluation_episodes']} rollouts)", flush=True)
        # Match the action noise by task and episode across stages, independent of reset RNG.
        action_seed = 2_000_000 + cfg["seed"] * 10_000 + task_id * 1000 if inference == "stochastic" else None
        results[task] = rollout_task(policy, task, task_id, protocol["environments"][task],
                                     protocol["evaluation"]["seed"], cfg["evaluation_episodes"],
                                     action_seed_base=action_seed)
    row = dict(stage=stage, policy_sha256=digest, episodes_per_task=cfg["evaluation_episodes"],
               protocol_sha256=cfg["evaluation_protocol_sha256"], seconds=perf_counter() - started, results=results)
    matrix = success_matrix(tasks, [*reports, row], cfg["stages"])
    if "policy" in cfg:
        row.update(policy_type=policy_type, inference=inference)
        matrix.update(policy_type=policy_type, inference=inference)
    write_json(output / f"stage-{stage}.json", row)
    if stage == cfg["stages"] - 1:
        write_json(output / "success-matrix.json", matrix)
    print_matrix(matrix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Name of a saved run under outputs/")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--watch", action="store_true", help="Follow an offline run as each stage finishes")
    mode.add_argument("--stage", type=int, help="Evaluate one stage after earlier stages have been evaluated")
    parser.add_argument("--inference", choices=("deterministic", "stochastic"), default="deterministic")
    args = parser.parse_args()
    run = run_path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    protocol = json.loads(read_verified(run / "protocol.json", cfg["evaluation_protocol_sha256"]))
    if (protocol["backend"] != CONTRACT["backend"] or protocol["robot"] != CONTRACT["robot"]
            or protocol["data_contract"] != CONTRACT or protocol["tasks"] != cfg["tasks"]):
        raise ValueError("Invalid Sawyer benchmark protocol")
    for package, expected in protocol["runtime"].items():
        if version(package) != expected:
            raise ValueError(f"Evaluation requires {package} {expected}, found {version(package)}")
    if args.stage is not None and not 0 <= args.stage < cfg["stages"]:
        raise ValueError("Requested evaluation stage is outside the run")
    if args.inference == "stochastic" and cfg.get("policy", {}).get("type") != StochasticGeneralPolicy.policy_type:
        raise ValueError("Stochastic benchmark inference requires a stochastic policy run")

    torch.set_num_threads(1)
    output = run / ("evaluation-stochastic" if args.inference == "stochastic" else "evaluation")
    if output.is_symlink():
        raise ValueError("Evaluation artifacts must stay inside the run directory")
    if args.watch and not cfg["offline"]:
        parser.error("--watch requires an offline run with no built-in evaluator")
    output.mkdir(exist_ok=args.stage is not None or args.watch)
    stages = range(cfg["stages"]) if args.stage is None else [args.stage]
    started = perf_counter()
    for stage in stages:
        if args.watch:
            saved = output / f"stage-{stage}.json"
            if saved.exists():
                reports = [json.loads((output / f"stage-{i}.json").read_text()) for i in range(stage + 1)]
                print_matrix(success_matrix(cfg["tasks"], reports, cfg["stages"]))
                continue
            report = run / f"stage_{stage}_{cfg['tasks'][stage]}" / "report.json"
            if not report.exists():
                print(f"Waiting for stage {stage}  {cfg['tasks'][stage]} ...", flush=True)
            # write_json appends a newline after the complete document.
            while not report.exists() or not report.read_bytes().endswith(b"\n"):
                sleep(2)
        evaluate_stage(run, cfg, protocol, stage, output, args.inference)
    if args.stage is None and not args.watch and args.inference == "stochastic":
        write_json(output / "complete.json", dict(wall_seconds=perf_counter() - started))


if __name__ == "__main__":
    main()
