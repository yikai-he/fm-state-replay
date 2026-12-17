"""Collect deterministic CW5 SAC demonstrations with any and final success."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
import pickle
from zipfile import ZipFile

import gymnasium as gym
import metaworld
import numpy as np
import torch
from torch import nn

from artifacts import PROJECT, file_hash, read_verified, write_json
from data import CONTRACT, HORIZON

ROOT = PROJECT / "expert-trajectories"
PROTOCOL = PROJECT / "evaluation.json"
BANK_SEED, RESET_SEED = 71000, 72000
COUNT, TRAIN = 200, 160


def load_actor(entry):
    """Read only the deterministic mean path of the pinned SB3 actors."""
    with ZipFile(BytesIO(read_verified(PROJECT / entry["checkpoint"], entry["checkpoint_sha256"]))) as z:
        with z.open("policy.pth") as f:
            weights = torch.load(f, map_location="cpu", weights_only=True)
    legacy = "actor.latent_pi.1.weight" in weights
    layers = [nn.Linear(39, 256)]
    layers += [nn.LayerNorm(256), nn.Tanh()] if legacy else [nn.ReLU()]
    for _ in range(3):
        layers.extend([nn.Linear(256, 256), nn.LeakyReLU(0.01) if legacy else nn.ReLU()])
    actor = nn.Sequential()
    actor.add_module("latent_pi", nn.Sequential(*layers))
    actor.add_module("mu", nn.Linear(256, 4))
    actor.add_module("squash", nn.Tanh())
    actor.load_state_dict({k.removeprefix("actor."): v for k, v in weights.items()
                           if k.startswith(("actor.latent_pi.", "actor.mu."))})
    return actor.eval()


@torch.inference_mode()
def expert_action(actor, state):
    pred = actor(torch.as_tensor(state, dtype=torch.float32).reshape(1, 39))[0].numpy()
    return np.clip(-1 + (pred + 1), -1, 1)  # SB3 unscale to [-1, 1]


@torch.inference_mode()
def rollout(env, item, actor, seed):
    env.unwrapped.set_task(item)
    env.unwrapped.seed(seed)
    obs, _ = env.reset(seed=seed)
    if (not np.array_equal(env.unwrapped._last_rand_vec, pickle.loads(item.data)["rand_vec"])
            or not np.allclose(obs[-3:], env.unwrapped._target_pos)):
        raise ValueError("MT1 configuration or goal mismatch")
    states = np.empty((HORIZON + 1, 39), np.float32)
    actions = np.empty((HORIZON, 4), np.float32)
    rewards = np.empty(HORIZON, np.float32)
    success = np.empty(HORIZON, bool)
    states[0] = obs
    for t in range(HORIZON):
        actions[t] = expert_action(actor, states[t])
        obs, rewards[t], terminated, truncated, info = env.step(actions[t])
        if (terminated or truncated != (t == HORIZON - 1) or env.unwrapped._did_see_sim_exception
                or info["success"] not in (0, 1)):
            raise ValueError(f"Unexpected MT1 transition at step {t}")
        states[t+1], success[t] = obs, info["success"]
    if not all(np.isfinite(v).all() for v in (states, actions, rewards)):
        raise ValueError("Nonfinite SAC rollout")
    return dict(observations=states[:-1], next_observations=states[1:], actions=actions,
                rewards=rewards, success=success)


def collect_task(task):
    torch.set_num_threads(1)
    entry = json.loads((PROJECT / "experts.json").read_text())[task]
    actor = load_actor(entry)
    spec = json.loads(PROTOCOL.read_text())["environments"][task]
    seen = set(spec["ordered_task_hashes"])
    episodes, configs = [], []
    env = gym.make("Meta-World/MT1", env_name=task, seed=RESET_SEED, use_one_hot=False,
                   terminate_on_success=False, reward_function_version="v2",
                   max_episode_steps=HORIZON, disable_env_checker=True)
    try:
        env.get_wrapper_attr("toggle_sample_tasks_on_reset")(False)
        for batch in range(40):
            items = metaworld.MT1(task, seed=BANK_SEED + batch).train_tasks
            if len(items) != 50:
                raise ValueError("Unexpected MT1 bank size")
            for i, item in enumerate(items):
                fingerprint = hashlib.sha256(item.data).hexdigest()
                if fingerprint in seen or item.env_name != task:
                    raise ValueError(f"Duplicate or incorrect configuration for {task}")
                seen.add(fingerprint)
                attempt = batch * 50 + i
                seed = RESET_SEED + attempt
                episode = rollout(env, item, actor, seed)
                if episode["success"].any() and episode["success"][-1]:
                    configs.append(dict(episode_id=attempt, reset_seed=seed, task_data_sha256=fingerprint,
                                        split="train" if len(episodes) < TRAIN else "validation"))
                    episodes.append(episode)
                if len(episodes) == COUNT:
                    break
            print(task, len(episodes), "accepted from", attempt + 1, flush=True)
            if len(episodes) == COUNT:
                break
        else:
            raise ValueError(f"Insufficient unique successful episodes for {task}")
    finally:
        env.close()

    data = {k: np.stack([e[k] for e in episodes]) for k in episodes[0]}
    success = data["success"]
    archive, report = ROOT / f"{task}.npz", ROOT / f"{task}.json"
    with archive.open("xb") as stream:
        np.savez_compressed(stream, task=task, **data, episode_success=success.any(1),
                            final_step_success=success[:, -1], first_success_timestep=success.argmax(1),
                            config_ids=[c["task_data_sha256"] for c in configs])
    packed = np.concatenate((data["observations"], data["actions"]), axis=-1)
    source = dict(**entry, kind="sac_expert", deterministic=True, metaworld_version=version("metaworld"),
                  trajectory_count=len(configs), seeds=[c["reset_seed"] for c in configs],
                  episode_successes=success.any(1).tolist(),
                  bank_seed=BANK_SEED, attempts=attempt + 1, collection_configurations=configs,
                  trajectory_sha256=[hashlib.sha256(ep.tobytes()).hexdigest() for ep in packed])
    split = dict(train_ids=list(range(TRAIN)), validation_ids=list(range(TRAIN, COUNT)))
    write_json(report, dict(task=task, sources={task: source}, splits={task: split}))
    return dict(archive=archive.name, sha256=file_hash(archive), report=report.name, report_sha256=file_hash(report))


if __name__ == "__main__":
    protocol = json.loads(PROTOCOL.read_text())
    if (protocol["data_contract"] != CONTRACT or any(version(k) != v for k, v in protocol["runtime"].items())):
        raise ValueError("Use the pinned stock evaluation environment")
    ROOT.mkdir()
    with ProcessPoolExecutor(len(protocol["tasks"])) as pool:
        entries = dict(zip(protocol["tasks"], pool.map(collect_task, protocol["tasks"])))
    write_json(ROOT / "datasets.json", dict(contract=CONTRACT, tasks=entries, evaluation_sha256=file_hash(PROTOCOL)))
