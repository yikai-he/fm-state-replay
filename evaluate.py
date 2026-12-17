"""Evaluate saved General Policies on the fixed Sawyer CW5 rollout protocol."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, ExitStack, nullcontext
import hashlib
from importlib.metadata import version
import json
import multiprocessing
from multiprocessing.util import Finalize
import os
from pathlib import Path
import pickle
import sys
from time import perf_counter, sleep

import numpy as np
import torch

from artifacts import file_hash, read_verified, run_path, write_json
from data import ACTION_DIM, CONTRACT, OBSERVATION_DIM
from policy import GeneralPolicy, StochasticGeneralPolicy


@contextmanager
def _task_environment(task, spec, seed):
    """Open and verify one process-local MT1 environment and its fixed task bank."""
    import gymnasium as gym
    import metaworld

    if (spec["horizon"], spec["reward"]) != (CONTRACT["horizon"], CONTRACT["reward"]):
        raise ValueError(f"Benchmark horizon or reward differs for {task}")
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
        # MT1 already built the bank at construction. A different protocol seed needs its own bank.
        bank = (wrapper.tasks if seed == spec["task_set_seed"]
                else metaworld.MT1(task, seed=spec["task_set_seed"]).train_tasks)
        hashes = [hashlib.sha256(item.data).hexdigest() for item in bank]
        if (not hashes or len(set(hashes)) != len(hashes) or hashes != spec["ordered_task_hashes"]
                or any(item.env_name != task for item in bank)):
            raise ValueError(f"Fixed configuration bank differs for {task}")
        yield env, bank
    finally:
        env.close()


def _rollout_episodes(env, bank, policy, task, task_id, spec, seed, indices, action_seed_base, trace=None):
    records = []
    for episode in indices:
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
        records.append(dict(configuration_index=index, configuration_sha256=spec["ordered_task_hashes"][index],
                            reset_seed=seed + episode, episode_return=total_reward, episode_length=length,
                            episode_success=any_success, final_step_success=final_success))
        if generator is not None:
            records[-1]["action_seed"] = action_seed
    return records


def _summarize(spec, records):
    return dict(
        ordered_task_hashes=spec["ordered_task_hashes"], per_episode=records,
        episode_success_rate=float(np.mean([row["episode_success"] for row in records])),
        final_step_success_rate=float(np.mean([row["final_step_success"] for row in records])),
        mean_episode_return=float(np.mean([row["episode_return"] for row in records])),
        mean_episode_length=float(np.mean([row["episode_length"] for row in records])),
    )


def rollout_task(policy, task, task_id, spec, seed, episodes, *, action_seed_base=None, trace=None):
    """Run a standalone task, optionally tracing reset state 0 and each successor."""
    with _task_environment(task, spec, seed) as (env, bank):
        records = _rollout_episodes(env, bank, policy, task, task_id, spec, seed, range(episodes),
                                    action_seed_base, trace)
    return _summarize(spec, records)


def worker_count(requested, episodes):
    """Bound automatic parallelism by CPU affinity, container quota and available work."""
    if requested < 0 or episodes < 1:
        raise ValueError("Expected nonnegative eval workers and positive episode count")
    if requested:
        return min(requested, episodes)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cpus = min(cpus, max(1, int(quota) // int(period)))
    except OSError:
        pass
    # Each worker holds its own CPU PyTorch runtime and one simulator per learned task.
    return min(4, cpus, episodes)


def _load_policy(path, digest, policy_type, tasks, stage, inference):
    """Verify the saved policy in the process that will run it."""
    if file_hash(path) != digest:
        raise ValueError("Policy SHA-256 differs from the training report")
    policy, metadata = GeneralPolicy.load(path, expected_policy_type=policy_type)
    if inference == "stochastic" and policy.policy_type != StochasticGeneralPolicy.policy_type:
        raise ValueError("Stochastic benchmark inference requires a squashed Gaussian checkpoint")
    if policy.task_order != tasks or metadata["stage"] != stage or metadata["data_contract"] != CONTRACT:
        raise ValueError("Policy curriculum, stage or data contract differs from the benchmark")
    return policy


class _RolloutWorker(ExitStack):
    """Retain the latest policy and the verified simulators for one run."""

    def __init__(self):
        super().__init__()
        self.tasks = {}
        self.checkpoint = None

    def rollout(self, checkpoint, task, task_id, spec, seed, indices, action_seed_base):
        if checkpoint != self.checkpoint:
            self.policy = _load_policy(*checkpoint)
            self.checkpoint = checkpoint
        if task not in self.tasks:
            self.tasks[task] = self.enter_context(_task_environment(task, spec, seed))
        env, bank = self.tasks[task]
        return _rollout_episodes(env, bank, self.policy, task, task_id, spec, seed, indices, action_seed_base)


def _init_worker():
    global _worker
    torch.set_num_threads(1)
    _worker = _RolloutWorker()
    Finalize(None, _worker.close, exitpriority=10)


def _worker_rollout(*args):
    return _worker.rollout(*args)


class RolloutPool(ExitStack):
    """Reuse the same CPU workers and simulators for every stage of this run."""

    def __init__(self, workers):
        super().__init__()
        self.workers = workers
        if workers == 1:
            self.local = self.enter_context(_RolloutWorker())
        else:
            self.pool = self.enter_context(ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init_worker,
            ))

    def evaluate(self, checkpoint, task, task_id, spec, seed, episodes, action_seed_base):
        args = (checkpoint, task, task_id, spec, seed)
        if self.workers == 1:
            records = self.local.rollout(*args, range(episodes), action_seed_base)
        else:
            # Use global episode indices for both RNGs. Merge in submission order, even for uneven splits.
            n = min(self.workers, episodes)
            chunks = [range(i * episodes // n, (i + 1) * episodes // n) for i in range(n)]
            futures = [self.pool.submit(_worker_rollout, *args, chunk, action_seed_base) for chunk in chunks]
            records = [row for future in futures for row in future.result()]
        return _summarize(spec, records)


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


def evaluate_stage(run, cfg, protocol, stage, output, inference="deterministic", *, pool=None):
    reports = [json.loads((output / f"stage-{i}.json").read_text()) for i in range(stage)]
    if (output / f"stage-{stage}.json").exists():
        raise FileExistsError(f"Stage {stage} already evaluated in {output}")
    tasks = cfg["tasks"]
    directory = run / f"stage_{stage}_{tasks[stage]}"
    report = json.loads((directory / "report.json").read_text())
    path = directory / "policy.pt"
    digest = report["policy_sha256"]
    policy_type = cfg.get("policy", {}).get("type", "deterministic")
    checkpoint = (path, digest, policy_type, tuple(tasks), stage, inference)
    results = {}
    started = perf_counter()
    with nullcontext(pool) if pool is not None else RolloutPool(1) as evaluator:
        for task_id, task in enumerate(tasks[:stage + 1]):
            print(f"  Evaluating stage {stage}  {task_id + 1}/{stage + 1}  {task}  "
                  f"({cfg['evaluation_episodes']} rollouts)", flush=True)
            # Match the action noise by task and episode across stages, independent of reset RNG.
            action_seed = 2_000_000 + cfg["seed"] * 10_000 + task_id * 1000 if inference == "stochastic" else None
            results[task] = evaluator.evaluate(checkpoint, task, task_id, protocol["environments"][task],
                                               protocol["evaluation"]["seed"], cfg["evaluation_episodes"], action_seed)
    row = dict(stage=stage, policy_sha256=digest, episodes_per_task=cfg["evaluation_episodes"],
               protocol_sha256=cfg["evaluation_protocol_sha256"], eval_workers=evaluator.workers,
               seconds=perf_counter() - started, results=results)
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
    mode.add_argument("--stage-stream", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--eval-workers", type=int, default=0, help="CPU processes (0 auto, 1 serial)")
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
    workers = worker_count(args.eval_workers, cfg["evaluation_episodes"])
    print(f"CPU evaluation workers: {workers} (reusing MT1 environments across stages)", flush=True)
    output = run / ("evaluation-stochastic" if args.inference == "stochastic" else "evaluation")
    if output.is_symlink():
        raise ValueError("Evaluation artifacts must stay inside the run directory")
    if args.watch and not cfg["offline"]:
        parser.error("--watch requires an offline run with no built-in evaluator")
    output.mkdir(exist_ok=args.stage is not None or args.watch)
    stages = range(cfg["stages"]) if args.stage is None else [args.stage]
    started = perf_counter()
    with RolloutPool(workers) as pool:
        for stage in stages:
            if args.stage_stream:
                request = sys.stdin.readline()
                if not request:
                    return  # The trainer exited before completing this stage.
                if request.strip() != str(stage):
                    raise ValueError(f"Expected stage {stage} from trainer")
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
            evaluate_stage(run, cfg, protocol, stage, output, args.inference, pool=pool)
            if args.stage_stream:
                print(f"STAGE_DONE {stage}", flush=True)
    if args.stage is None and not args.watch and args.inference == "stochastic":
        write_json(output / "complete.json", dict(wall_seconds=perf_counter() - started))


if __name__ == "__main__":
    main()
