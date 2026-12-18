"""Train the state-only FM-G continual learner on offline Sawyer CW5 demonstrations."""

import argparse
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
import yaml

from artifacts import PROJECT, file_hash, run_path, write_json
from data import (
    CONTRACT, GOAL_DIM, HORIZON, MINIMUM_SCALE, MIXED_RESIDUAL, PADDING_START, Normalizer, encode_observations,
    flatten_partition, generated_dim, read_current_task, reconstruct_observations, replay_allocation, replay_split,
    validate_state_representation,
)
from flow_matching import VALIDATION_DRAWS, WIDTH, FlowMatching, fit_flow_matching
from policy import GeneralPolicy, StochasticGeneralPolicy, fit_bc, relabel_actions


def load_config(path, smoke=False):
    cfg = yaml.safe_load(path.read_text())
    cfg.setdefault("state_representation", MIXED_RESIDUAL)
    if set(cfg) - {"policy"} != {"tasks", "seed", "device", "data_root", "dataset_manifest", "evaluation_protocol",
                    "current_budget", "replay_budget", "bc", "generator", "state_representation"}:
        raise ValueError("Unexpected or missing experiment configuration keys")
    validate_state_representation(cfg["state_representation"])
    if "policy" in cfg:
        settings = cfg["policy"]
        if (not isinstance(settings, dict)
                or set(settings) != {"type", "initial_log_std", "min_log_std", "max_log_std"}
                or settings["type"] != StochasticGeneralPolicy.policy_type
                or cfg["state_representation"] != MIXED_RESIDUAL):
            raise ValueError("Expected a squashed Gaussian policy preset with mixed_residual state")
        initial, low, high = (settings[key] for key in ("initial_log_std", "min_log_std", "max_log_std"))
        if (not all(type(x) in (float, int) and math.isfinite(x) for x in (initial, low, high))
                or not -20 <= low < initial < high <= 10):
            raise ValueError("Invalid log standard deviation limits or initialization")
    if type(cfg["current_budget"]) is not int or cfg["current_budget"] < 2:
        raise ValueError("current_budget must include at least one train and one validation trajectory")
    if (type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32
            or type(cfg["replay_budget"]) is not int or cfg["replay_budget"] < 1
            or cfg["device"] not in ("cpu", "cuda")):
        raise ValueError("Expected uint32 seed, positive replay budget and cpu or cuda device")
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation")
    for model, extra in (("bc", "hidden_dim"), ("generator", "integration_steps")):
        settings = cfg[model]
        if set(settings) != {"epochs", "batch_size", "learning_rate", extra}:
            raise ValueError(f"Unexpected or missing settings for {model}")
        if (any(type(settings[k]) is not int or settings[k] < 1 for k in ("epochs", "batch_size", extra))
                or type(settings["learning_rate"]) not in (int, float)
                or not math.isfinite(settings["learning_rate"]) or settings["learning_rate"] <= 0):
            raise ValueError(f"Invalid fit settings for {model}")
        if smoke:
            settings["epochs"] = 1
    if cfg["bc"]["hidden_dim"] not in (256, 512):
        raise ValueError("Use a reference General Policy width of 256 or 512")
    if (not isinstance(cfg["tasks"], list) or not cfg["tasks"]
            or any(task not in PADDING_START for task in cfg["tasks"]) or len(set(cfg["tasks"])) != len(cfg["tasks"])):
        raise ValueError("Expected a nonempty ordered list of unique Sawyer CW5 tasks")
    if smoke and len(cfg["tasks"]) < 2:
        raise ValueError("Smoke mode requires at least two tasks")
    for key in ("data_root", "dataset_manifest", "evaluation_protocol"):
        cfg[key] = str((path.resolve().parent / cfg[key]).resolve())
    cfg.update(smoke=smoke, stages=2 if smoke else len(cfg["tasks"]))
    return cfg


def generate_replay(flow, normalizers, teacher, task, task_id, bank, units, seed, batch_size, *, action_seed=None):
    state_normalizer, goal_normalizer = normalizers
    rows = np.random.default_rng(seed).choice(len(bank["goals"]), units)
    reference_goals = torch.tensor([bank["goals"][i] for i in rows], dtype=torch.float32)
    goals = reference_goals.repeat_interleave(HORIZON, dim=0)
    normalized_goals = goal_normalizer.normalize(reference_goals).repeat_interleave(HORIZON, dim=0)
    timesteps = torch.arange(HORIZON).repeat(units)
    task_ids = torch.full((len(timesteps),), task_id, dtype=torch.long)

    started = perf_counter()
    encoded = flow.sample(timesteps, task_ids, normalized_goals, seed=seed, batch_size=batch_size)
    sample_seconds = perf_counter() - started
    observations = reconstruct_observations(state_normalizer.denormalize(encoded), goals, timesteps, task,
                                            state_representation=flow.state_representation)
    reconstruct_seconds = perf_counter() - started - sample_seconds
    started = perf_counter()
    actions = relabel_actions(teacher, observations, task_ids, action_seed=action_seed)
    report = dict(seed=seed, sampling_seconds=sample_seconds, reconstruction_seconds=reconstruct_seconds,
                  relabel_seconds=perf_counter() - started,
                  reference_goals=reference_goals.tolist(), config_ids=[bank["config_ids"][i] for i in rows],
                  sampling_batch_size=min(len(timesteps), batch_size),
                  nfe=math.ceil(len(timesteps) / batch_size) * flow.integration_steps)
    if action_seed is not None:
        report["action_seed"] = action_seed
    packet = dict(observations=observations, actions=actions, task_ids=task_ids, timesteps=timesteps,
                  group_ids=torch.arange(units).repeat_interleave(HORIZON))
    return packet, report


def epoch_progress(label, epochs):
    started = perf_counter()
    interactive = sys.stdout.isatty()

    def render(epoch, details=""):
        prefix = f"  {label} {epoch:3}/{epochs} ["
        suffix = f"] {epoch/epochs:5.1%}  {details}"
        columns = shutil.get_terminal_size().columns
        width = max(6, min(32, columns - len(prefix) - max(55, len(suffix)) - 1))
        filled = width * epoch // epochs
        bar = "█" * filled + "░" * (width - filled)
        line = prefix + bar + suffix
        if interactive:
            line = "\r" + line[:columns - 1] + "\033[K"
        print(line, end="" if interactive and epoch < epochs else "\n", flush=True)

    def update(record):
        epoch = record["epoch"]
        if not interactive and epoch not in (1, epochs) and epoch % 10:
            return
        elapsed = perf_counter() - started
        eta = elapsed * (epochs - epoch) / epoch
        render(epoch, f"train {record['train_loss']:.5f}  val {record['validation_loss']:.5f}  "
                      f"{elapsed:.0f}s  ETA {eta:.0f}s")

    render(0, "Starting")
    return update


def retain_episodes(memory, stage, observations, actions, split, budget, seed, *, per_task=False):
    """Keep nested prefixes of the seeded archive order, separately for train and validation."""
    for index, units in enumerate(replay_allocation(stage + 1, budget, per_task=per_task)):
        if per_task and index != stage:
            continue  # The quota never shrinks and the original episodes stay in memory.
        if not units:
            memory.pop(index, None)
            continue
        if index == stage:
            obs, act, ids = observations, actions, split
        else:
            obs, act, ids = memory[index]
        ntrain, nval = map(len, replay_split(units, seed + (stage + 1) * 1000 + index))
        if ntrain > len(ids[0]) or nval > len(ids[1]):
            raise ValueError("Real replay quota exceeds available distinct episodes")
        kept = (ids[0][:ntrain], ids[1][:nval])
        if index == stage:
            rows = kept[0] + kept[1]
        else:
            rows = list(range(ntrain)) + list(range(len(ids[0]), len(ids[0]) + nval))
        memory[index] = obs[rows], act[rows], kept


def train_stages(cfg, entries, output):
    """Yield saved stages so the caller can evaluate each checkpoint in isolation."""
    seed, tasks, device = cfg["seed"], cfg["tasks"], cfg["device"]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    # Initialize the policy before the generator, whose input/output shapes affect RNG consumption.
    stochastic = "policy" in cfg
    if stochastic:
        policy = StochasticGeneralPolicy(tasks, cfg["bc"]["hidden_dim"],
                                         **{k: v for k, v in cfg["policy"].items() if k != "type"}).to(device)
    else:
        policy = GeneralPolicy(tasks, cfg["bc"]["hidden_dim"]).to(device)
    print(f"BC policy: 4x{policy.hidden_dim}, {sum(p.numel() for p in policy.parameters()):,} parameters", flush=True)
    representation = cfg.get("state_representation", MIXED_RESIDUAL)
    real = cfg.get("real_replay", False)
    per_task = cfg.get("real_per_task" if real else "fm_per_task", False)
    memory = {}
    flow = None if real else FlowMatching(len(tasks), cfg["generator"]["integration_steps"], state_representation=representation).to(device)
    bc_settings = {key: value for key, value in cfg["bc"].items() if key != "hidden_dim"}
    fm_settings = {} if real else {key: value for key, value in cfg["generator"].items() if key != "integration_steps"}
    banks, training_datasets = {}, {}
    normalizers = previous = None

    for stage, task in enumerate(tasks[:cfg["stages"]]):
        print(f"Stage {stage}/{cfg['stages'] - 1}  {task}", flush=True)
        started = perf_counter()
        directory = output / f"stage_{stage}_{task}"
        directory.mkdir()
        entry = entries[task]
        observations, actions, split, banks[task] = read_current_task(
            Path(cfg["data_root"]), task, entry, current_budget=cfg["current_budget"], seed=seed,
        )
        load_seconds = perf_counter() - started
        training_datasets[task] = entry["sha256"]

        groups, replay_reports, splits = [], {}, {}
        allocation = replay_allocation(stage, cfg["replay_budget"], per_task=per_task)
        print(f"  Current {cfg['current_budget']}/{len(observations)} "
              f"({len(split[0])} train, {len(split[1])} validation)  Replay {sum(allocation)}", flush=True)
        if real:
            for index, (obs, act, ids) in memory.items():
                name = tasks[index]
                n = len(ids[0])
                assert len(obs) == allocation[index]
                groups.append((index, obs, act, (list(range(n)), list(range(n, len(obs))))))
                splits[name] = ids
                replay_reports[name] = dict(source="sac_episodes", archive_sha256=training_datasets[name],
                                            units=len(obs))
            if stage + 1 < cfg["stages"]:
                retain_episodes(memory, stage, observations, actions, split, cfg["replay_budget"], seed,
                                per_task=per_task)
            banks.clear()
        elif stage:
            if stochastic:
                # The in-memory FM already holds the weights selected and saved at the previous stage.
                with torch.random.fork_rng(devices=[]):
                    teacher, _ = GeneralPolicy.load(policy_path, expected_policy_type=policy.policy_type)
                teacher = teacher.to(device).requires_grad_(False)
            else:
                teacher = deepcopy(policy).eval().requires_grad_(False)
            for index, units in enumerate(allocation):
                if units == 0:
                    continue
                historical_task = tasks[index]
                split_seed = seed + stage * 1000 + index
                packet, replay_report = generate_replay(
                    flow, normalizers, teacher, historical_task, index, banks[historical_task],
                    units, split_seed + 100000, fm_settings["batch_size"],
                    action_seed=1_000_000 + split_seed if stochastic else None,
                )
                replay_path = directory / f"replay_{index}.npz"
                np.savez(replay_path, **{key: tensor.numpy() for key, tensor in packet.items()})
                replay_reports[historical_task] = dict(
                    **replay_report, split_seed=split_seed, archive_sha256=file_hash(replay_path),
                    teacher_checkpoint_sha256=previous["policy_sha256"],
                    generator_checkpoint_sha256=previous["generator_sha256"],
                )
                replay_membership = replay_split(units, split_seed)
                splits[historical_task] = replay_membership
                groups.append((index, packet["observations"].unflatten(0, (units, HORIZON)),
                               packet["actions"].unflatten(0, (units, HORIZON)), replay_membership))
                del packet
            del teacher

        # The reference concatenates historical groups in curriculum order, then current episodes.
        groups.append((stage, observations, actions, split))
        splits[task] = split
        train = flatten_partition(groups, 0)
        validation = flatten_partition(groups, 1)
        del groups, observations, actions

        bc_started = perf_counter()
        bc = fit_bc(policy, train[:3], validation[:3], seed=seed + stage, current_task_id=stage,
                    balanced_replay=cfg.get("balanced_replay", False) and stage > 0,
                    progress=epoch_progress("BC", bc_settings["epochs"]), **bc_settings)
        bc_seconds = perf_counter() - bc_started
        policy_path = directory / "policy.pt"
        policy.save(policy_path, dict(stage=stage, robot=CONTRACT["robot"], backend=CONTRACT["backend"],
                                     data_contract=CONTRACT, training_datasets=training_datasets))

        previous = dict(policy_sha256=file_hash(policy_path))
        if real:
            details = dict(real_replay=True, generator_seconds=0.0)
        else:
            fm_started = perf_counter()
            train_observations, val_observations = train[0], validation[0]
            train_states = encode_observations(train_observations, train[2], tasks, state_representation=representation)
            val_states = encode_observations(val_observations, validation[2], tasks, state_representation=representation)
            train_goals, val_goals = train_observations[:, -GOAL_DIM:], val_observations[:, -GOAL_DIM:]
            states, goals = Normalizer.fit(train_states), Normalizer.fit(train_goals)
            fm = fit_flow_matching(
                flow, (states.normalize(train_states), train[3], train[2], goals.normalize(train_goals)),
                (states.normalize(val_states), validation[3], validation[2], goals.normalize(val_goals)),
                seed=seed + stage, progress=epoch_progress("FM", fm_settings["epochs"]), **fm_settings,
            )
            fm_seconds = perf_counter() - fm_started
            normalizers = states, goals
            generator_path = directory / "generator.pt"
            flow.save(generator_path, states, goals, dict(stage=stage, task_order=tasks, training_conditions=banks,
                                                        data_contract=CONTRACT))
            previous["generator_sha256"] = file_hash(generator_path)
            details = dict(state_representation=representation, generated_dim=flow.generated_dim,
                           generator=fm, generator_seconds=fm_seconds)
            del train_observations, val_observations, train_states, val_states, train_goals, val_goals
        report = dict(
            stage=stage, task=task, **details,
            **previous, current_archive_sha256=entry["sha256"],
            fit_seed=seed + stage, historical_allocation=dict(zip(tasks[:stage], allocation)),
            splits={name: dict(train_ids=split[0], validation_ids=split[1]) for name, split in splits.items()},
            replay=replay_reports, training_samples=len(train[0]), validation_samples=len(validation[0]),
            bc=bc, current_data_seconds=load_seconds, bc_seconds=bc_seconds,
            stage_seconds=perf_counter() - started,
        )
        if stochastic:
            report["policy_type"] = policy.policy_type
        write_json(directory / "report.json", report)
        selected_fm = "" if real else f", FM epoch {fm['best_epoch']}"
        print(f"  Selected BC epoch {bc['best_epoch']}{selected_fm} "
              f"({report['stage_seconds']:.2f} s)", flush=True)
        del train, validation
        yield report


@contextmanager
def stage_evaluator(args):
    """Keep the pinned CPU interpreter alive and wait for each printed matrix."""
    command = [args.eval_python, "-Bu", str(PROJECT / "evaluate.py"), "--run", args.run,
               "--stage-stream", "--eval-workers", str(args.eval_workers)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def evaluate(stage):
            print(stage, file=proc.stdin, flush=True)
            for line in proc.stdout:
                if line.rstrip() == f"STAGE_DONE {stage}":
                    return
                print(line, end="", flush=True)
            raise RuntimeError(f"Evaluator exited with code {proc.wait()} before completing stage {stage}")

        yield evaluate
        proc.stdin.close()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "config.yaml")
    parser.add_argument("--run", required=True, help="Fresh run name under outputs/")
    parser.add_argument("--smoke", action="store_true", help="Two stages, one epoch per model and one rollout per cell")
    parser.add_argument("--seed", type=int, help="Override the sampling and training seed")
    parser.add_argument("--policy-width", type=int, choices=(256, 512), help="Width of all four BC hidden layers")
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--real-replay", action="store_true", help="Replay stored expert episodes without FM")
    replay.add_argument("--real-per-task", action="store_true",
                        help="Keep replay_budget real expert episodes per historical task without FM")
    replay.add_argument("--fm-per-task", action="store_true",
                        help="Generate replay_budget FM groups for each earlier task at every stage")
    parser.add_argument("--balanced-replay", action="store_true",
                        help="Split BC batches equally between current and real replay after stage 0")
    parser.add_argument("--offline", action="store_true", help="Defer simulator evaluation")
    parser.add_argument("--eval-python", default=sys.executable, help="Python interpreter with the pinned simulator")
    parser.add_argument("--eval-workers", type=int, default=0, help="CPU evaluation processes (0 auto, 1 serial)")
    args = parser.parse_args()
    if args.eval_workers < 0:
        parser.error("--eval-workers must be nonnegative")
    cfg = load_config(args.config, args.smoke)
    if args.policy_width is not None:
        cfg["bc"]["hidden_dim"] = args.policy_width
    if args.real_per_task:
        cfg["real_per_task"] = True
        print(f"Real replay: {cfg['replay_budget']} SAC episodes per historical task", flush=True)
    if args.fm_per_task:
        cfg["fm_per_task"] = True
        print(f"FM replay: {cfg['replay_budget']} groups per historical task", flush=True)
    if args.balanced_replay:
        if not args.real_replay or cfg["replay_budget"] < 1 or cfg["bc"]["batch_size"] % 2:
            parser.error("--balanced-replay requires --real-replay, positive replay budget and even batch size")
        cfg["balanced_replay"] = True
        print("Balanced BC batches after stage 0 (50% current, 50% real replay)", flush=True)
    if args.seed is not None:
        if not 0 <= args.seed < 2**32:
            parser.error("--seed must be an unsigned 32-bit integer")
        cfg["seed"] = args.seed
    output = run_path(args.run)
    manifest_bytes = Path(cfg["dataset_manifest"]).read_bytes()
    manifest = json.loads(manifest_bytes)
    protocol_bytes = Path(cfg["evaluation_protocol"]).read_bytes()
    protocol = json.loads(protocol_bytes)
    if (manifest["evaluation_sha256"] != hashlib.sha256(protocol_bytes).hexdigest()
            or manifest["contract"] != CONTRACT or list(manifest["tasks"]) != cfg["tasks"]
            or protocol["data_contract"] != CONTRACT or protocol["tasks"] != cfg["tasks"]):
        raise ValueError("Configuration, Sawyer data manifest and benchmark protocol must agree")

    cfg["expert_source"] = "sac"
    if args.real_replay or args.real_per_task:
        if cfg["replay_budget"] > cfg["current_budget"]:
            parser.error("Real replay requires replay_budget <= current_budget")
        cfg.pop("generator")
        cfg.pop("state_representation")
        cfg["real_replay"] = True
    else:
        cfg.update(solver="euler", generated_dim=generated_dim(cfg["state_representation"]),
                   generator_width=WIDTH, generator_residual_blocks=3, normalizer_scale_floor=MINIMUM_SCALE,
                   generator_validation_draws=VALIDATION_DRAWS)
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_bytes(protocol_bytes)
    write_json(output / "config.json", dict(
        **cfg, data_contract=CONTRACT, replay_unit_observations=HORIZON, torch_threads=1,
        offline=args.offline, eval_python=None if args.offline else args.eval_python,
        eval_workers=None if args.offline else args.eval_workers,
        evaluation_episodes=1 if args.smoke else protocol["evaluation"]["episodes"],
        evaluation_protocol_sha256=hashlib.sha256(protocol_bytes).hexdigest(),
        dataset_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        python_version=sys.version.split()[0], torch_version=str(torch.__version__), numpy_version=np.__version__,
    ))
    started = perf_counter()
    if args.offline:
        print("Offline training. For live R matrices run in a second terminal:", flush=True)
        print(f"  ../continual-learning/.venv/bin/python -B evaluate.py --run {args.run} --watch", flush=True)
    training_seconds = evaluation_seconds = 0.0
    with nullcontext() if args.offline else stage_evaluator(args) as evaluate:
        for report in train_stages(cfg, manifest["tasks"], output):
            training_seconds += report["stage_seconds"]
            if evaluate is not None:
                evaluation_started = perf_counter()
                evaluate(report["stage"])
                evaluation_seconds += perf_counter() - evaluation_started
    write_json(output / "complete.json", dict(stages=cfg["stages"], training_seconds=training_seconds,
                                             evaluation_seconds=evaluation_seconds,
                                             wall_seconds=perf_counter() - started))
    print(f"Saved run to {output}", flush=True)


if __name__ == "__main__":
    main()
