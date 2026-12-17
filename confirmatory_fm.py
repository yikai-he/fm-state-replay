"""Prepare an independent CW5 replay archive with the original goal-relative FM preset."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from artifacts import PROJECT, file_hash, read_verified, run_path, write_json
from data import CONTRACT, HORIZON, read_current_task, replay_allocation, replay_split
from flow_matching import FlowMatching
from phase_repair import SOURCE, STAGE, load_json
from policy import GeneralPolicy
from train import generate_replay, load_config, train_stages


def archive_stage_four(output, cfg, entries):
    tasks, stage = cfg["tasks"], STAGE
    prior = output / f"stage_3_{tasks[3]}"
    original = load_json(prior / "report.json")
    generator_path, policy_path = prior / "generator.pt", prior / "policy.pt"
    if file_hash(generator_path) != original["generator_sha256"] or file_hash(policy_path) != original["policy_sha256"]:
        raise ValueError("Stage 3 generator or policy hash changed")
    flow, states, goals, metadata = FlowMatching.load(generator_path, expected_state_representation=cfg["state_representation"])
    teacher, teacher_meta = GeneralPolicy.load(policy_path, expected_policy_type="deterministic")
    if (metadata["stage"] != 3 or teacher_meta["stage"] != 3 or metadata["task_order"] != tasks
            or teacher.task_order != tuple(tasks)):
        raise ValueError("Invalid Stage 3 replay inputs")
    teacher.requires_grad_(False)
    directory = output / f"stage_4_{tasks[4]}"
    directory.mkdir()
    allocation = replay_allocation(stage, cfg["replay_budget"])
    replay, splits = {}, {}
    for i, (task, units) in enumerate(zip(tasks[:stage], allocation, strict=True)):
        split_seed = cfg["seed"] + stage * 1000 + i
        packet, info = generate_replay(flow, (states, goals), teacher, task, i, metadata["training_conditions"][task],
                                       units, split_seed + 100000, cfg["generator"]["batch_size"])
        path = directory / f"replay_{i}.npz"
        np.savez(path, **{key: tensor.numpy() for key, tensor in packet.items()})
        replay[task] = dict(**info, split_seed=split_seed, archive_sha256=file_hash(path),
                            teacher_checkpoint_sha256=original["policy_sha256"],
                            generator_checkpoint_sha256=original["generator_sha256"])
        splits[task] = replay_split(units, split_seed)
    task = tasks[stage]
    _, _, splits[task], _ = read_current_task(
        Path(cfg["data_root"]), task, entries[task], current_budget=cfg["current_budget"], seed=cfg["seed"],
    )
    write_json(directory / "report.json", dict(
        stage=stage, task=task, replay_only=True, current_archive_sha256=entries[task]["sha256"], replay=replay,
        historical_allocation=dict(zip(tasks[:stage], allocation, strict=True)),
        splits={name: dict(train_ids=split[0], validation_ids=split[1]) for name, split in splits.items()},
        training_samples=HORIZON * sum(len(split[0]) for split in splits.values()),
        validation_samples=HORIZON * sum(len(split[1]) for split in splits.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=(1, 2, 3))
    parser.add_argument("--eval-python", type=Path, required=True)
    args = parser.parse_args()
    base = load_json(run_path(SOURCE) / "config.json")
    cfg = load_config(PROJECT / "config.goal-relative.yaml")
    if any(base[k] != v for k, v in cfg.items()) or (base["torch_version"], base["numpy_version"]) != (torch.__version__, np.__version__):
        raise ValueError("Run with the original goal-relative preset and CPU training runtime")
    output = run_path(f"cw5-relative-30-seed{args.seed}")
    output.mkdir()
    cfg.update(seed=args.seed, stages=STAGE)
    manifest = json.loads(read_verified(cfg["dataset_manifest"], base["dataset_manifest_sha256"]))
    protocol = read_verified(cfg["evaluation_protocol"], base["evaluation_protocol_sha256"])
    (output / "protocol.json").write_bytes(protocol)
    write_json(output / "config.json", {**base, **cfg, "offline": True, "eval_python": str(args.eval_python),
                                        "confirmatory_stage4_replay_only": True})
    started = perf_counter()
    torch.set_num_threads(1)
    for _ in train_stages(cfg, manifest["tasks"], output):
        pass
    archive_stage_four(output, cfg, manifest["tasks"])
    training = perf_counter() - started
    subprocess.run([str(args.eval_python.absolute()), "-B", str(PROJECT / "evaluate.py"), "--run", output.name], check=True)
    write_json(output / "complete.json", dict(stages=STAGE, training_seconds=training, wall_seconds=perf_counter() - started,
                                              stage4_replay_only=True, data_contract=CONTRACT))


if __name__ == "__main__":
    main()
