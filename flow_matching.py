"""Conditional Flow Matching on normalized observation coordinates."""

from copy import deepcopy
import math

import torch
from torch import nn

from artifacts import restore_weights, save_checkpoint
from data import (
    GOAL_DIM, GOAL_RELATIVE_MIXED_RESIDUAL, HORIZON, MIXED_RESIDUAL, SINGLE_FRAME_TEMPORAL,
    STATE_PAIR_DIM, Normalizer, generated_dim, validate_features,
)

KIND = "observation_flow_matching_mixed_residual_36_v1"
GOAL_RELATIVE_KIND = "observation_flow_matching_goal_relative_mixed_residual_36_v1"
SINGLE_FRAME_KIND = "observation_flow_matching_single_frame_temporal_18_v1"
WIDTH = 256
VALIDATION_DRAWS = 4


class ContinuousTimeEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        half = WIDTH // 2
        self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(half) / (half - 1)))
        self.projection = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))

    def forward(self, time):
        angles = 100.0 * time[:, None] * self.frequencies[None]
        return self.projection(torch.cat((angles.sin(), angles.cos()), dim=-1))


class VelocityModel(nn.Module):
    def __init__(self, num_tasks, feature_dim=STATE_PAIR_DIM):
        super().__init__()
        self.input = nn.Linear(feature_dim, WIDTH)
        self.time_embedding = ContinuousTimeEmbedding()
        self.task_embedding = nn.Embedding(num_tasks, WIDTH)
        self.goal_projection = nn.Linear(GOAL_DIM, WIDTH)
        self.position_projection = nn.Linear(1, WIDTH)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.SiLU(), nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
            for _ in range(3)
        )
        self.output = nn.Linear(WIDTH, feature_dim)

    def forward(self, states, time, timesteps, task_ids, goals):
        position = 2 * timesteps[:, None].to(states.dtype) / (HORIZON - 1) - 1
        condition = (self.time_embedding(time) + self.task_embedding(task_ids)
                     + self.goal_projection(goals) + self.position_projection(position))
        hidden = self.input(states)
        for block in self.blocks:
            hidden = (hidden + block(hidden + condition)) / math.sqrt(2)
        return self.output(hidden)


class FlowMatching(nn.Module):
    def __init__(self, num_tasks, integration_steps=10, *, state_representation=MIXED_RESIDUAL):
        super().__init__()
        if any(type(value) is not int or value < 1 for value in (num_tasks, integration_steps)):
            raise ValueError("Flow Matching requires positive task and integration counts")
        self.num_tasks = num_tasks
        self.integration_steps = integration_steps
        self.state_representation = state_representation
        self.generated_dim = generated_dim(state_representation)
        self.velocity_model = VelocityModel(num_tasks, self.generated_dim)

    def validate_conditions(self, timesteps, task_ids, goals, count):
        validate_features(goals, GOAL_DIM)
        if len(goals) != count:
            raise ValueError("Expected one goal per state")
        for values, limit, name in ((timesteps, HORIZON, "timestep"), (task_ids, self.num_tasks, "task ID")):
            if (values.shape != (count,) or values.dtype != torch.long or values.device.type != "cpu"
                    or ((values < 0) | (values >= limit)).any()):
                raise ValueError(f"Expected one CPU integer {name} in [0,{limit - 1}] per state")

    def loss(self, clean, timesteps, task_ids, goals, rng):
        time = torch.rand(len(clean), device=clean.device, generator=rng)
        noise = torch.randn(clean.shape, device=clean.device, generator=rng)
        weight = time[:, None]
        states = (1 - weight) * noise + weight * clean
        velocity = self.velocity_model(states, time, timesteps, task_ids, goals)
        return nn.functional.mse_loss(velocity, clean - noise)

    @torch.no_grad()
    def sample(self, timesteps, task_ids, goals, *, seed, batch_size):
        from torchdiffeq import odeint  # Real replay never needs the ODE solver.

        self.validate_conditions(timesteps, task_ids, goals, len(task_ids))
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Expected a positive sampling batch size")
        self.eval()
        device = next(self.parameters()).device
        rng = torch.Generator(device=device).manual_seed(seed)
        noise = torch.randn((len(task_ids), self.generated_dim), device=device, generator=rng)
        conditions = tuple(x.to(device) for x in (timesteps, task_ids, goals))
        times = torch.tensor([0.0, 1.0], device=device)
        samples = []
        for start in range(0, len(noise), batch_size):
            batch = slice(start, start + batch_size)
            inputs = tuple(x[batch] for x in conditions)

            def velocity(time, states):
                return self.velocity_model(states, time.clamp(0, 1).expand(len(states)), *inputs)

            samples.append(odeint(velocity, noise[batch], times, method="euler",
                                  options={"step_size": 1.0 / self.integration_steps})[-1])
        result = torch.cat(samples).cpu()
        validate_features(result, self.generated_dim)
        return result

    def save(self, path, state_normalizer, goal_normalizer, metadata):
        kind = KIND
        if self.state_representation == GOAL_RELATIVE_MIXED_RESIDUAL:
            kind = GOAL_RELATIVE_KIND
        elif self.state_representation == SINGLE_FRAME_TEMPORAL:
            kind = SINGLE_FRAME_KIND
        save_checkpoint(path, dict(
            kind=kind, state_representation=self.state_representation, generated_dim=self.generated_dim,
            config=dict(num_tasks=self.num_tasks, integration_steps=self.integration_steps),
            state_dict=self.state_dict(), state_mean=state_normalizer.mean, state_scale=state_normalizer.scale,
            goal_mean=goal_normalizer.mean, goal_scale=goal_normalizer.scale, metadata=metadata,
        ))

    @classmethod
    def load(cls, path, *, expected_state_representation=None):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        kind = checkpoint.get("kind")
        if kind == KIND:
            kind_representation = MIXED_RESIDUAL
        elif kind == GOAL_RELATIVE_KIND:
            kind_representation = GOAL_RELATIVE_MIXED_RESIDUAL
        elif kind == SINGLE_FRAME_KIND:
            kind_representation = SINGLE_FRAME_TEMPORAL
        else:
            raise ValueError("Expected an observation Flow Matching checkpoint")
        representation = checkpoint.get("state_representation", MIXED_RESIDUAL)
        width = generated_dim(representation)
        if representation != kind_representation:
            raise ValueError("Checkpoint state_representation disagrees with its kind")
        stored_dim = checkpoint.get("generated_dim", STATE_PAIR_DIM)
        if type(stored_dim) is not int or stored_dim != width:
            raise ValueError("Checkpoint generated_dim disagrees with its state_representation")
        if expected_state_representation is not None and representation != expected_state_representation:
            raise ValueError(f"Checkpoint state_representation is {representation!r}, "
                             f"expected {expected_state_representation!r}")
        model = cls(**checkpoint["config"], state_representation=representation)
        restore_weights(model, checkpoint["state_dict"])
        states = Normalizer(checkpoint["state_mean"], checkpoint["state_scale"])
        goals = Normalizer(checkpoint["goal_mean"], checkpoint["goal_scale"])
        states.validate(width)
        goals.validate(GOAL_DIM)
        metadata = checkpoint["metadata"]
        order, stage, banks = (metadata[key] for key in ("task_order", "stage", "training_conditions"))
        if (len(order) != model.num_tasks or len(set(order)) != len(order)
                or type(stage) is not int or not 0 <= stage < len(order) or list(banks) != order[:stage + 1]):
            raise ValueError("Generator checkpoint task order and conditioning banks differ")
        for bank in banks.values():
            values = torch.tensor(bank["goals"], dtype=torch.float32)
            validate_features(values, GOAL_DIM)
            if len(values) != len(bank["config_ids"]):
                raise ValueError("Generator checkpoint goal and configuration counts differ")
        return model.eval(), states, goals, metadata


def fit_flow_matching(model, train, validation, *, epochs, batch_size, learning_rate, seed, progress=None):
    """Fit the Gaussian-to-data velocity and inherit the lowest validation loss epoch."""
    for states, timesteps, task_ids, goals in (train, validation):
        validate_features(states, model.generated_dim)
        model.validate_conditions(timesteps, task_ids, goals, len(states))
    # Validate the archive on CPU, then keep both partitions resident for the whole fit.
    device = next(model.parameters()).device
    train = tuple(x.to(device) for x in train)
    validation = tuple(x.to(device) for x in validation)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = torch.Generator(device=device).manual_seed(seed)

    @torch.no_grad()
    def assess(partition, offset):
        draws = torch.Generator(device=device).manual_seed(seed + offset)
        losses = [model.loss(*partition, draws) for _ in range(VALIDATION_DRAWS)]
        loss = torch.stack(losses).mean(dtype=torch.float64).item()
        if not math.isfinite(loss):
            raise FloatingPointError("Nonfinite Flow Matching loss")
        return loss

    def metrics():
        return dict(train_loss=assess(train, 1000), validation_loss=assess(validation, 2000))

    model.eval()
    initial = metrics()
    history, best_loss, best_state = [], float("inf"), None
    updates = best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for rows in torch.randperm(len(train[0]), device=device, generator=rng).split(batch_size):
            optimizer.zero_grad()
            loss = model.loss(*(x[rows] for x in train), rng)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite Flow Matching loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            updates += 1
        model.eval()
        record = dict(epoch=epoch, **metrics())
        history.append(record)
        if progress is not None:
            progress(record)
        if record["validation_loss"] < best_loss:
            best_loss, best_epoch = record["validation_loss"], epoch
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return dict(initial=initial, best_epoch=best_epoch, actual_gradient_updates=updates, history=history, **metrics())
