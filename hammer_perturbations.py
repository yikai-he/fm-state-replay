"""Paired, single-action perturbations of the archived Sawyer Hammer expert."""

from importlib.metadata import version

import numpy as np

from data import ACTION_DIM, CONTRACT, HORIZON, OBSERVATION_DIM

TIMESTEPS = np.array([*range(0, 49, 2), 52, 60])
ARCHIVE_ATOL = 1e-5


def bounded_action(action, delta):
    return np.clip(action + delta, -1, 1).astype(np.float32)


def rollout(env_class, task, reset_seed, predict, *, clean=None, timestep=None, delta=None, trace=None):
    # A fresh simulator prevents any previous trial's physics state from leaking into reset.
    env = env_class(reward_function_version=CONTRACT["reward"])
    try:
        env.max_path_length = HORIZON
        env.set_task(task)
        env.seed(reset_seed)
        obs, _ = env.reset(seed=reset_seed)
        if trace is not None:
            trace(env, 0, obs, None, None, None)
        if clean is None:
            observations = np.empty((HORIZON, OBSERVATION_DIM))
            actions = np.empty((HORIZON, ACTION_DIM), dtype=np.float32)
        first_success = -1
        for t in range(HORIZON):
            if clean is not None and t <= timestep:
                action = clean["actions"][t]
                if t == timestep:
                    if not np.array_equal(obs, clean["observations"][t]):
                        raise ValueError(f"Paired pre-action state differs at timestep {t}")
                    action = bounded_action(action, delta)
                    applied = action - clean["actions"][t]
            else:
                action, _ = predict(obs, deterministic=True)
                if action.shape != (ACTION_DIM,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
                    raise ValueError("Invalid deterministic expert action")
            if clean is None:
                observations[t], actions[t] = obs, action
            obs, reward, terminated, truncated, info = env.step(action)
            if trace is not None:
                trace(env, t + 1, obs, action, reward, info)
            if terminated or truncated != (t == HORIZON - 1):
                raise ValueError("Hammer rollout ended outside the archived horizon")
            if first_success < 0 and bool(info["success"]):
                first_success = t
                if clean is not None:
                    if t < timestep:
                        raise ValueError(f"Paired prefix unexpectedly succeeded at timestep {t}")
                    break
        if clean is not None:
            return first_success, applied
        return dict(observations=observations, actions=actions, first_success=first_success)
    finally:
        env.close()


def run_perturbations(source, observations, actions,
                      episode_ids, *, epsilon, trials, seed):
    import metaworld
    from metaworld.envs.sawyer_hammer_v3 import SawyerHammerEnvV3
    from collect import expert_action, load_actor

    configurations = source["collection_configurations"]
    expert = load_actor(source)
    banks = {}

    def predict(obs, deterministic=True):
        return expert_action(expert, obs), None

    # Common draws make the nominal perturbation budget and directions identical across timings.
    requested = np.random.default_rng(seed).uniform(-epsilon, epsilon, (trials, ACTION_DIM))
    shape = (len(episode_ids), len(TIMESTEPS), trials)
    applied = np.full((*shape, ACTION_DIM), np.nan, dtype=np.float32)
    trial_first_success = np.full(shape, -1, dtype=int)
    at_risk = np.ones(shape[:2], dtype=bool)
    baseline_first_success = []
    max_obs_error, max_action_error = 0.0, 0.0
    for row, episode_id in enumerate(episode_ids):
        reset_seed = configurations[episode_id]["reset_seed"]
        batch, index = divmod(configurations[episode_id]["episode_id"], 50)
        if batch not in banks:
            banks[batch] = metaworld.MT1("hammer-v3", seed=source["bank_seed"] + batch).train_tasks
        task = banks[batch][index]
        clean = rollout(SawyerHammerEnvV3, task, reset_seed, predict)
        obs_error = float(np.max(np.abs(clean["observations"] - observations[episode_id])))
        action_error = float(np.max(np.abs(clean["actions"] - actions[episode_id])))
        max_obs_error, max_action_error = max(max_obs_error, obs_error), max(max_action_error, action_error)
        first = clean["first_success"]
        if max(obs_error, action_error) > ARCHIVE_ATOL or first < 0:
            raise ValueError(f"Control failed to reproduce archived expert episode {episode_id}: "
                             f"observation error {obs_error:.3g}, action error {action_error:.3g}, "
                             f"first success {first}")
        baseline_first_success.append(first)
        for col, t in enumerate(TIMESTEPS):
            if t > first:
                # The shared prefix already met the any-step success criterion.
                at_risk[row, col] = False
                trial_first_success[row, col] = first
                continue
            for draw, delta in enumerate(requested):
                trial_first_success[row, col, draw], applied[row, col, draw] = rollout(
                    SawyerHammerEnvV3, task, reset_seed, predict, clean=clean, timestep=t, delta=delta)
        print(f"Hammer perturbations finished for archive episode {episode_id}", flush=True)

    baseline_first_success = np.array(baseline_first_success)
    success = trial_first_success >= 0
    drop = (baseline_first_success[:, None] >= 0).astype(float) - success.mean(axis=-1)
    data = dict(trajectory_id=np.asarray(episode_ids), timestep=TIMESTEPS,
                baseline_first_success=baseline_first_success, trial_first_success=trial_first_success,
                at_risk=at_risk, requested_delta=requested, applied_delta=applied, success_drop=drop)
    summary = dict(
        status="measured", method="mean success drop under uniform single-action perturbations",
        epsilon=epsilon, draws_per_timestep=trials, seed=seed, checkpoint_sha256=source["checkpoint_sha256"],
        runtime={name: version(name) for name in ("metaworld", "mujoco")},
        archive_max_observation_error=max_obs_error, archive_max_action_error=max_action_error,
        baseline_success_rate=float(np.mean(baseline_first_success >= 0)),
        evaluated_trials=int(at_risk.sum() * trials),
        failed_trials=int((~success).sum()),
        by_timestep=[dict(timestep=int(t), at_risk_episodes=int(at_risk[:, col].sum()),
                          success_rate=float(success[:, col].mean()), success_drop=float(drop[:, col].mean()))
                     for col, t in enumerate(TIMESTEPS)],
    )
    return data, summary
