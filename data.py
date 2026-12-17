"""Sawyer CW5 demonstrations, physical observations and replay conditioning."""

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json

import numpy as np
import torch

from artifacts import PROJECT, read_verified

HORIZON = 200
STATE_DIM = 18
STATE_PAIR_DIM = 36
OBSERVATION_DIM = 39
GOAL_DIM = 3
ACTION_DIM = 4
EUCLIDEAN = (0, 1, 2, 3, 4, 5, 6, 11, 12, 13)
POSITION_SLICES = (slice(0, 3), slice(4, 7), slice(11, 14))
MINIMUM_SCALE = 1e-3
MIXED_RESIDUAL = "mixed_residual"
GOAL_RELATIVE_MIXED_RESIDUAL = "goal_relative_mixed_residual"
SINGLE_FRAME_TEMPORAL = "single_frame_temporal"
PADDING_START = {
    "hammer-v3": 18,
    "push-wall-v3": 11,
    "faucet-close-v3": 11,
    "push-back-v3": 11,
    "stick-pull-v3": 14,
}
CONTRACT = {
    "backend": "metaworld-v3",
    "robot": "sawyer",
    "horizon": HORIZON,
    "reward": "v2",
    "controller": "sawyer-metaworld-v3-world-cartesian-mocap-0.01m-opposed-gripper",
    "observation": "metaworld-v3-task-object-slots-native-quaternions-current18-previous18-goal3",
    "action": "bounded-cartesian-delta-gripper-4",
}


def read_current_task(root, task, entry, *, current_budget=None, seed=None):
    """Load complete SAC episodes and draw disjoint, seeded whole-episode subsets."""
    report = json.loads(read_verified(root / entry["report"], entry["report_sha256"]))
    source, split = report["sources"][task], report["splits"][task]
    expert = json.loads((PROJECT / "experts.json").read_text())[task]
    if (report["task"] != task or source["kind"] != "sac_expert" or source["deterministic"] is not True
            or any(source[k] != v for k, v in expert.items())):
        raise ValueError(f"SAC expert mismatch for {task}")
    configs = source["collection_configurations"]
    config_ids = [row["task_data_sha256"] for row in configs]
    count = len(config_ids)
    with np.load(BytesIO(read_verified(root / entry["archive"], entry["sha256"])), allow_pickle=False) as archive:
        if (len(set(config_ids)) != count or archive["task"].item() != task
                or archive["config_ids"].tolist() != config_ids):
            raise ValueError(f"Invalid SAC configurations for {task}")
        observations, actions, success = archive["observations"], archive["actions"], archive["success"]
        if (success.shape != (count, HORIZON) or success.dtype != bool
                or not success.any(1).all() or not success[:, -1].all()
                or not np.array_equal(archive["episode_success"], success.any(1))
                or not np.array_equal(archive["final_step_success"], success[:, -1])
                or not np.array_equal(archive["first_success_timestep"], success.argmax(1))):
            raise ValueError(f"Expected both episode-any and final-step success for {task}")

    for values, width in ((observations, OBSERVATION_DIM), (actions, ACTION_DIM)):
        if (values.shape != (count, HORIZON, width) or values.dtype != np.float32
                or not np.isfinite(values).all()):
            raise ValueError(f"Invalid demonstration tensor for {task}")
    if np.any(np.abs(actions) > 1):
        raise ValueError(f"Actions outside [-1, 1] for {task}")
    current, previous, goals = observations[..., :18], observations[..., 18:36], observations[..., 36:]
    if (not np.array_equal(previous[:, 0], current[:, 0])
            or not np.array_equal(previous[:, 1:], current[:, :-1])
            or not np.all(goals == goals[:, :1])):
        raise ValueError(f"Misaligned observation history or goals for {task}")
    physical_episodes = np.concatenate((observations, actions), axis=-1)
    hashes = [hashlib.sha256(episode.tobytes()).hexdigest() for episode in physical_episodes]
    if hashes != source["trajectory_sha256"]:
        raise ValueError(f"Episode contents or ordering differ from the source report for {task}")

    train, validation = split["train_ids"], split["validation_ids"]
    if (not train or not validation or any(type(i) is not int for i in train + validation)
            or sorted(train + validation) != list(range(count))
            or any(configs[i]["split"] != name
                   for name, ids in (("train", train), ("validation", validation)) for i in ids)):
        raise ValueError(f"Expected a disjoint whole-episode split for {task}")

    # Keep archive indices in reports and preserve the fixed train/validation boundary.
    if current_budget is not None:
        if seed is None or not 2 <= current_budget <= count:
            raise ValueError(f"{task} needs a seed and current_budget in [2, {count}]")
        # Real replay later retains prefixes, even when the entire library is selected.
        nval = max(1, round(current_budget * len(validation) / count))
        rng = np.random.default_rng([seed, list(PADDING_START).index(task)])
        train = rng.permutation(train)[:current_budget - nval].tolist()
        validation = rng.permutation(validation)[:nval].tolist()

    bank = dict(goals=goals[train, 0].tolist(), config_ids=[config_ids[i] for i in train])
    return torch.from_numpy(observations), torch.from_numpy(actions), (train, validation), bank


def encode_state_pairs(pairs):
    """Store Euclidean history as current − previous, keeping native quaternion slots."""
    current, previous = pairs.unflatten(-1, (2, STATE_DIM)).unbind(-2)
    history = previous.clone()
    history[..., EUCLIDEAN] = current[..., EUCLIDEAN] - previous[..., EUCLIDEAN]
    return torch.cat((current, history), dim=-1)


def validate_state_representation(representation):
    if representation not in (MIXED_RESIDUAL, GOAL_RELATIVE_MIXED_RESIDUAL, SINGLE_FRAME_TEMPORAL):
        raise ValueError(f"Unknown state_representation: {representation!r}")


def generated_dim(state_representation):
    validate_state_representation(state_representation)
    return STATE_DIM if state_representation == SINGLE_FRAME_TEMPORAL else STATE_PAIR_DIM


def encode_observations(observations, task_ids, tasks, *, state_representation):
    """Encode physical observations in the selected FM target space."""
    validate_state_representation(state_representation)
    if state_representation == SINGLE_FRAME_TEMPORAL:
        return observations[:, :STATE_DIM]
    encoded = encode_state_pairs(observations[:, :STATE_PAIR_DIM])
    if state_representation == GOAL_RELATIVE_MIXED_RESIDUAL:
        goals = observations[:, STATE_PAIR_DIM:]
        for task_id in task_ids.unique().tolist():
            rows = task_ids == task_id
            padding = PADDING_START[tasks[task_id]]
            task_goals = goals[rows]
            for position in POSITION_SLICES:
                if position.stop <= padding:
                    encoded[rows, position] -= task_goals
            encoded[rows, padding:STATE_DIM] = 0
            encoded[rows, STATE_DIM + padding:] = 0
    return encoded


def project_frames(frames, task):
    """Apply the simulator's aperture, inactive-slot and rotation rules in place."""
    if not torch.isfinite(frames).all():
        raise FloatingPointError("Nonfinite decoded replay states")
    padding = PADDING_START[task]
    frames[..., 3].clamp_(0, 1)
    frames[..., padding:] = 0
    rotations = (slice(7, 11), slice(14, 18)) if padding == STATE_DIM else (slice(7, 11),)
    for indices in rotations:
        rotation = frames[..., indices]
        norm = torch.linalg.vector_norm(rotation, dim=-1, keepdim=True, dtype=torch.float64)
        if (norm <= 1e-6).any():
            raise FloatingPointError(f"Near-zero active quaternion in replay for {task}")
        rotation.div_(norm)


def assemble_temporal_observations(current, goals):
    """Build physical observations from already projected, group-shaped current states."""
    if (current.ndim != 3 or current.shape[-1] != STATE_DIM or min(current.shape[:2]) < 1
            or goals.shape != (len(current), GOAL_DIM)):
        raise ValueError("Expected grouped states (G,T,18) and one goal (G,3) per group")
    previous = torch.cat((current[:, :1], current[:, :-1]), dim=1)
    return torch.cat((current, previous, goals[:, None].expand(-1, current.shape[1], -1)), dim=-1)


def reconstruct_observations(encoded, goals, timesteps, task, *, state_representation=MIXED_RESIDUAL):
    """Decode physical history, project both frames, repair resets and append goals."""
    width = generated_dim(state_representation)
    if encoded.ndim != 2 or encoded.shape[1] != width:
        raise ValueError(f"Expected {width}D samples for {state_representation}")
    if state_representation == SINGLE_FRAME_TEMPORAL:
        if (not len(encoded) or len(encoded) % HORIZON or goals.shape != (len(encoded), GOAL_DIM)
                or not torch.equal(timesteps, torch.arange(HORIZON, device=timesteps.device)
                                   .repeat(len(encoded) // HORIZON))):
            raise ValueError("Expected complete replay groups in timestep order")
        grouped_goals = goals.unflatten(0, (-1, HORIZON))
        if not torch.equal(grouped_goals, grouped_goals[:, :1].expand_as(grouped_goals)):
            raise ValueError("Expected one constant physical goal per replay group")
        current = encoded.unflatten(0, (-1, HORIZON)).clone()
        project_frames(current, task)
        return assemble_temporal_observations(current, grouped_goals[:, 0]).flatten(0, 1)

    padding = PADDING_START[task]
    if state_representation == GOAL_RELATIVE_MIXED_RESIDUAL:
        encoded = encoded.clone()
        for position in POSITION_SLICES:
            if position.stop <= padding:
                encoded[:, position] += goals
    # The same subtraction maps current − previous back to previous.
    states = encode_state_pairs(encoded)
    frames = states.unflatten(-1, (2, STATE_DIM))
    project_frames(frames, task)
    current, previous = frames.unbind(-2)
    previous = torch.where(timesteps[:, None] == 0, current, previous)
    return torch.cat((current, previous, goals), dim=-1)


def validate_features(values, width):
    if (values.ndim != 2 or not len(values) or values.shape[1] != width
            or values.dtype != torch.float32 or values.device.type != "cpu"
            or not torch.isfinite(values).all()):
        raise ValueError(f"Expected a nonempty finite float32 CPU tensor (N,{width})")


@dataclass(frozen=True)
class Normalizer:
    mean: torch.Tensor
    scale: torch.Tensor

    def validate(self, width):
        if (self.mean.shape != (width,) or self.scale.shape != (width,)
                or self.mean.dtype != torch.float32 or self.scale.dtype != torch.float32
                or not torch.isfinite(self.mean).all() or not torch.isfinite(self.scale).all()
                or (self.scale < MINIMUM_SCALE).any()):
            raise ValueError("Invalid feature normalization statistics")

    @classmethod
    def fit(cls, values):
        validate_features(values, values.shape[-1])
        result = cls(values.mean(dim=0), values.std(dim=0, unbiased=False).clamp_min(MINIMUM_SCALE))
        result.validate(values.shape[1])
        return result

    def normalize(self, values):
        validate_features(values, self.mean.numel())
        return (values - self.mean) / self.scale

    def denormalize(self, values):
        validate_features(values, self.mean.numel())
        return values * self.scale + self.mean


def replay_allocation(stage, budget, *, per_task=False):
    if per_task:
        return [budget] * stage
    if stage == 0:
        return []
    units, remainder = divmod(budget, stage)
    return [units + (index < remainder) for index in range(stage)]


def replay_split(count, seed):
    indices = np.random.default_rng(seed).permutation(count)
    validation_count = min(count - 1, max(1, round(0.2 * count)))
    return indices[validation_count:].tolist(), indices[:validation_count].tolist()


def flatten_partition(groups, partition):
    """Keep archived group and row order before applying either optimizer's shuffle."""
    observations, actions, task_ids, timesteps = [], [], [], []
    for index, obs, act, split in groups:
        rows = split[partition]
        observations.append(obs[rows].flatten(0, 1))
        actions.append(act[rows].flatten(0, 1))
        task_ids.append(torch.full((len(rows) * HORIZON,), index, dtype=torch.long))
        timesteps.append(torch.arange(HORIZON).repeat(len(rows)))
    return tuple(map(torch.cat, (observations, actions, task_ids, timesteps)))
