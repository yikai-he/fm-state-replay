"""Task-headed General Policies, replay action relabeling and behavior cloning."""

from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from artifacts import restore_weights, save_checkpoint
from data import ACTION_DIM, OBSERVATION_DIM, validate_features

KIND = "general_policy_multi_head_mse_v1"
STOCHASTIC_KIND = "general_policy_multi_head_tanh_gaussian_v1"
BOUNDARY = 1 - 1e-4


@dataclass(frozen=True)
class _HeadRoute:
    """Active task heads and the row-to-head mapping for a validated batch."""

    active: list[int]
    ids: torch.Tensor
    packed: bool = False

    def project(self, heads, latent):
        if len(self.active) == 1:
            return heads[self.active[0]](latent)
        if self.packed:
            # Only include participating heads. A zero gradient would still let Adam move an absent head.
            weight = torch.cat([heads[i].weight for i in self.active])
            bias = torch.cat([heads[i].bias for i in self.active])
            outputs = nn.functional.linear(latent, weight, bias).view(len(latent), len(self.active), ACTION_DIM)
            columns = self.ids[:, None, None].expand(-1, 1, ACTION_DIM)
            return outputs.gather(1, columns).squeeze(1)
        # Keep the original per-head matrix shapes and row order for CPU reproducibility.
        output = latent.new_empty((len(latent), ACTION_DIM))
        for index in self.active:
            rows = (self.ids == index).nonzero(as_tuple=True)[0]
            output.index_copy_(0, rows, heads[index](latent.index_select(0, rows)))
        return output


class GeneralPolicy(nn.Module):
    policy_type = "deterministic"

    def __init__(self, task_order, hidden_dim=256):
        super().__init__()
        if not task_order or len(set(task_order)) != len(task_order) or hidden_dim not in (256, 512):
            raise ValueError("Invalid General Policy task order or hidden width")
        self.hidden_dim = hidden_dim
        self.task_order = tuple(task_order)
        self.register_buffer("action_low", torch.full((ACTION_DIM,), -1.0))
        self.register_buffer("action_high", torch.full((ACTION_DIM,), 1.0))
        self.shared_network = nn.Sequential(
            nn.Linear(OBSERVATION_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.mean_heads = nn.ModuleList(nn.Linear(hidden_dim, ACTION_DIM) for _ in self.task_order)

    def _validate_inputs(self, observations, ids):
        if (observations.ndim not in (1, 2) or observations.shape[-1] != OBSERVATION_DIM
                or ids.shape != observations.shape[:-1] or ids.dtype != torch.long
                or ((ids < 0) | (ids >= len(self.task_order))).any()):
            raise ValueError("Expected 39D observations with one valid integer head ID each")

    def _features(self, observations, task_ids):
        if isinstance(task_ids, _HeadRoute):
            return self.shared_network(observations), task_ids
        ids = torch.as_tensor(task_ids, device=observations.device)
        self._validate_inputs(observations, ids)
        active = [ids.item()] if ids.ndim == 0 else ids.unique().tolist()
        return self.shared_network(observations), _HeadRoute(active, ids)

    def _bounded(self, latent_action):
        return self.action_low + (latent_action.tanh() + 1) * 0.5 * (self.action_high - self.action_low)

    def forward(self, observations, task_ids):
        latent, route = self._features(observations, task_ids)
        return self._bounded(route.project(self.mean_heads, latent))

    @torch.no_grad()
    def act(self, observation, task_id, *, mode="deterministic", generator=None):
        observation = np.asarray(observation, dtype=np.float32)
        if observation.shape != (OBSERVATION_DIM,) or not np.isfinite(observation).all():
            raise ValueError("Expected one finite 39D observation")
        observation = torch.from_numpy(observation).to(self.action_low.device)
        if mode == "deterministic":
            action = self(observation, task_id)
        elif mode == "stochastic" and self.policy_type == "squashed_gaussian":
            action = self.sample_actions(observation, task_id, generator=generator)
        else:
            raise ValueError(f"{self.policy_type} does not support inference mode {mode!r}")
        return action.cpu().numpy()

    def save(self, path, metadata):
        save_checkpoint(path, dict(kind=KIND, task_order=list(self.task_order), hidden_dim=self.hidden_dim,
                                   state_dict=self.state_dict(), metadata=metadata))

    @classmethod
    def load(cls, path, *, expected_policy_type=None):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        kind = checkpoint.get("kind")
        architecture = (checkpoint["task_order"], checkpoint["hidden_dim"]) if kind in (KIND, STOCHASTIC_KIND) else ()
        if kind == KIND and cls is GeneralPolicy:
            policy = GeneralPolicy(*architecture)
        elif kind == STOCHASTIC_KIND and checkpoint.get("policy_type") == StochasticGeneralPolicy.policy_type:
            distribution = checkpoint["distribution"]
            if distribution.get("boundary") != BOUNDARY:
                raise ValueError("Incompatible censored action boundary")
            policy = StochasticGeneralPolicy(
                *architecture, **{key: value for key, value in distribution.items() if key != "boundary"},
            )
            if checkpoint.get("architecture") != policy.architecture():
                raise ValueError("Incompatible stochastic General Policy architecture")
        else:
            raise ValueError("Incompatible multi-head General Policy checkpoint")
        if expected_policy_type is not None and policy.policy_type != expected_policy_type:
            raise ValueError(f"Expected {expected_policy_type} General Policy, found {policy.policy_type}")
        restore_weights(policy, checkpoint["state_dict"])
        if not ((policy.action_low == -1).all() and (policy.action_high == 1).all()):
            raise ValueError("General Policy action bounds differ")
        metadata = checkpoint["metadata"]
        if not isinstance(metadata, dict):
            raise ValueError("Invalid General Policy checkpoint metadata")
        return policy.eval(), metadata


class StochasticGeneralPolicy(GeneralPolicy):
    policy_type = "squashed_gaussian"

    def __init__(self, task_order, hidden_dim=256, *, initial_log_std=-2.0, min_log_std=-5.0, max_log_std=2.0):
        if (not all(type(x) in (float, int) and math.isfinite(x)
                    for x in (min_log_std, initial_log_std, max_log_std))
                or not -20 <= min_log_std < initial_log_std < max_log_std <= 10):
            raise ValueError("Invalid log standard deviation limits or initialization")
        super().__init__(task_order, hidden_dim)
        self.distribution_settings = dict(initial_log_std=initial_log_std, min_log_std=min_log_std,
                                          max_log_std=max_log_std, boundary=BOUNDARY)
        # Preserve the trunk/mean initialization and the following FM initialization.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            self.log_std_heads = nn.ModuleList(nn.Linear(hidden_dim, ACTION_DIM) for _ in self.task_order)
            for head in self.log_std_heads:
                head.weight.zero_()
                head.bias.fill_(initial_log_std)

    def distribution(self, observations, task_ids):
        """Return latent means and clamped log standard deviations."""
        latent, route = self._features(observations, task_ids)
        mean = route.project(self.mean_heads, latent)
        log_std = route.project(self.log_std_heads, latent)
        return mean, log_std.clamp(self.distribution_settings["min_log_std"],
                                   self.distribution_settings["max_log_std"])

    def sample_actions(self, observations, task_ids, *, generator):
        if generator is None:
            raise ValueError("Stochastic actions require a seeded torch.Generator")
        mean, log_std = self.distribution(observations, task_ids)
        noise = torch.randn(mean.shape, generator=generator, device=mean.device, dtype=mean.dtype)
        return self._bounded(mean + log_std.exp() * noise)

    def architecture(self):
        return dict(observation_dim=OBSERVATION_DIM, hidden_dims=[self.hidden_dim] * 4,
                    normalization="layer_norm_after_first_linear", activation="relu",
                    heads_by_task=len(self.task_order), mean_dim=ACTION_DIM, log_std_dim=ACTION_DIM,
                    action_transform="tanh")

    def save(self, path, metadata):
        save_checkpoint(path, dict(kind=STOCHASTIC_KIND, policy_type=self.policy_type,
                                   task_order=list(self.task_order), hidden_dim=self.hidden_dim,
                                   architecture=self.architecture(), distribution=self.distribution_settings,
                                   state_dict=self.state_dict(), metadata=metadata))


def censored_action_nll(mean, log_std, actions):
    """Four-component NLL per row, with Gaussian tail masses at and beyond the cutoff."""
    clipped = actions.clamp(-BOUNDARY, BOUNDARY)
    inverse_std = (-log_std).exp()
    residual = (clipped.atanh() - mean) * inverse_std
    nll = 0.5 * (residual.square() + math.log(2 * math.pi)) + log_std + (-clipped.square()).log1p()
    boundary = actions.abs() >= BOUNDARY
    if boundary.any():
        # log_ndtr avoids subtracting a CDF from one. Float64 also stabilizes far-tail gradients.
        tail = (actions[boundary].sign() * mean[boundary] - math.atanh(BOUNDARY)).double()
        tail = tail * (-log_std[boundary].double()).exp()
        nll = nll.masked_scatter(boundary, -torch.special.log_ndtr(tail).to(nll.dtype))
    return nll.sum(dim=-1)


@torch.no_grad()
def relabel_actions(teacher, observations, task_ids, *, action_seed=None):
    if teacher.training or any(parameter.requires_grad for parameter in teacher.parameters()):
        raise ValueError("Replay action labels require a frozen General Policy in evaluation mode")
    validate_features(observations, OBSERVATION_DIM)
    device = teacher.action_low.device
    observations, task_ids = observations.to(device), task_ids.to(device)
    if teacher.policy_type == StochasticGeneralPolicy.policy_type:
        if action_seed is None:
            raise ValueError("Stochastic replay requires an explicit action seed")
        generator = torch.Generator(device=device).manual_seed(action_seed)
        actions = teacher.sample_actions(observations, task_ids, generator=generator).cpu()
    else:
        if action_seed is not None:
            raise ValueError("A deterministic teacher cannot use a replay action seed")
        actions = teacher(observations, task_ids).cpu()
    if not torch.isfinite(actions).all():
        raise FloatingPointError("Nonfinite replay action labels")
    return actions.clamp(-1, 1)


class BalancedReplaySampler:
    """Interleave current and replay rows, preserving the original epoch length."""

    def __init__(self, task_ids, current_task_id, seed):
        current = task_ids.cpu() == current_task_id
        self.pools = [mask.nonzero().flatten() for mask in (current, ~current)]
        self.size = len(task_ids)
        if self.size % 2 or any(len(pool) == 0 for pool in self.pools):
            raise ValueError("Balanced sampling needs both pools and an even training set size")
        self.rng = torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.size

    def __iter__(self):
        half = self.size // 2
        rows = []
        for pool in self.pools:
            # Exhaust each shuffled pool before drawing another permutation.
            draws = [pool[torch.randperm(len(pool), generator=self.rng)]
                     for _ in range(math.ceil(half / len(pool)))]
            rows.append(torch.cat(draws)[:half])
        return iter(torch.stack(rows, dim=1).flatten().tolist())


def _bc_routes(task_ids, batch_size, device):
    """Plan batches on CPU so CUDA forward passes never need to read task IDs back."""
    batches = task_ids.split(batch_size)
    if device.type == "cuda":
        return _packed_routes(batches, device)
    return [_HeadRoute(batch.unique().tolist(), batch) for batch in batches]


def _packed_routes(batches, device):
    # Map possibly nonconsecutive task IDs to local columns, then upload one vector per epoch.
    active, columns = [], []
    for batch in batches:
        tasks, inverse = torch.unique(batch, return_inverse=True)
        active.append(tasks.tolist())
        columns.append(inverse)
    indices = torch.cat(columns).to(device).split([len(batch) for batch in batches])
    return [_HeadRoute(tasks, ids, packed=True) for tasks, ids in zip(active, indices, strict=True)]


def _bc_batches(dataset, task_ids, loader, batch_size):
    # Consume the full loader so its seeded sampler advances exactly as in the original mini-batch loop.
    rows, = loader
    device = dataset[0].device
    routes = _bc_routes(task_ids.index_select(0, rows), batch_size, device)
    rows = rows.to(device)
    batches = [tensor.index_select(0, rows).split(batch_size) for tensor in dataset]
    return zip(routes, *batches, strict=True)


def fit_bc(policy, train, validation, *, epochs, batch_size, learning_rate, seed, current_task_id=None,
           sample_weights=None, keep_last=False, save_final=None, progress=None, balanced_replay=False):
    """Train with fresh Adam. By default select the epoch with lowest validation action MSE."""
    device = policy.action_low.device
    cuda = device.type == "cuda"
    for observations, actions, task_ids in (train, validation):
        validate_features(observations, OBSERVATION_DIM)
        validate_features(actions, ACTION_DIM)
        policy._validate_inputs(observations, task_ids)
        if len(observations) != len(actions) or (actions.abs() > 1).any():
            raise ValueError("Expected one bounded action per observation")
    train_ids, validation_ids = train[2].cpu(), validation[2].cpu()
    train_route, = _bc_routes(train_ids, len(train_ids), device)
    validation_route, = _bc_routes(validation_ids, len(validation_ids), device)
    train = tuple(tensor.to(device) for tensor in train)
    validation = tuple(tensor.to(device) for tensor in validation)
    stochastic = policy.policy_type == StochasticGeneralPolicy.policy_type
    dataset = train[:2]
    if sample_weights is not None:
        if (stochastic or sample_weights.shape != (len(train[0]),) or sample_weights.dtype != torch.float32
                or not torch.isfinite(sample_weights).all() or (sample_weights <= 0).any()
                or not math.isclose(sample_weights.mean().item(), 1, abs_tol=1e-6)):
            raise ValueError("Deterministic BC weights must be positive, finite, aligned and have mean one")
        dataset = (*dataset, sample_weights.to(device))
    sampler = None
    if balanced_replay:
        if batch_size % 2 or current_task_id is None:
            raise ValueError("Balanced replay requires an even batch size and a current task")
        sampler = BalancedReplaySampler(train_ids, current_task_id, seed)
    # Sample only row numbers. Gather each resident tensor once, including any repeated replay rows.
    loader = DataLoader(range(len(train_ids)), batch_size=len(train_ids), shuffle=sampler is None, sampler=sampler,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)

    def mse(partition, route):
        return nn.functional.mse_loss(policy(partition[0], route), partition[1])

    def partitions(task_ids):
        current = task_ids == current_task_id
        yield "all", slice(None)
        yield "current", current
        if (~current).any():
            yield "replay", ~current

    def describe(targets, outputs, log_std, nll):
        std = log_std.exp()
        limits = policy.distribution_settings
        return dict(rows=len(nll), mse=nn.functional.mse_loss(outputs, targets).item(), nll=nll.mean().item(),
                    latent_std_mean=std.mean().item(), latent_std_by_action=std.mean(dim=0).tolist(),
                    latent_std_min=std.min().item(), latent_std_max=std.max().item(),
                    at_min_log_std=(log_std == limits["min_log_std"]).float().mean().item(),
                    at_max_log_std=(log_std == limits["max_log_std"]).float().mean().item(),
                    median_saturated_by_action=(outputs.abs() == 1).float().mean(dim=0).tolist())

    @torch.no_grad()
    def metrics():
        if stochastic:
            details = {}
            for name, (observations, actions, ids), route in (("train", train, train_route),
                                                             ("validation", validation, validation_route)):
                mean, log_std = policy.distribution(observations, route)
                nll = censored_action_nll(mean, log_std, actions)
                if not (torch.isfinite(nll).all() and torch.isfinite(log_std).all() and torch.isfinite(mean).all()):
                    raise FloatingPointError(f"Nonfinite stochastic BC metric on {name}")
                output = policy._bounded(mean)
                details[name] = {key: describe(actions[rows], output[rows], log_std[rows], nll[rows])
                                 for key, rows in partitions(ids)}
            return dict(train_loss=details["train"]["all"]["mse"], validation_loss=details["validation"]["all"]["mse"],
                        train_nll=details["train"]["all"]["nll"], validation_nll=details["validation"]["all"]["nll"],
                        partitions=details)
        losses = dict(train_loss=mse(train, train_route).item(), validation_loss=mse(validation, validation_route).item())
        if not all(map(math.isfinite, losses.values())):
            raise FloatingPointError("Nonfinite BC loss")
        return losses

    extra = {}
    if balanced_replay:
        extra["sample_visits_per_epoch"] = dict(current=len(sampler) // 2, replay=len(sampler) // 2)
    if stochastic:
        if current_task_id is None or any(not (partition[2] == current_task_id).any() for partition in (train, validation)):
            raise ValueError("Stochastic BC requires current-task training and validation rows")
        extra["target_saturation"] = {
            name: {key: dict(exact_by_action=(actions[rows].abs() == 1).float().mean(dim=0).tolist(),
                             censored_by_action=(actions[rows].abs() >= BOUNDARY).float().mean(dim=0).tolist())
                   for key, rows in partitions(ids)}
            for name, (_, actions, ids) in (("train", train), ("validation", validation))
        }
    policy.eval()
    initial = metrics()
    history, best_loss, best_state = [], float("inf"), None
    updates = best_epoch = samples_seen = 0
    for epoch in range(1, epochs + 1):
        policy.train()
        epoch_losses = []
        for route, observations, actions, *weights in _bc_batches(dataset, train_ids, loader, batch_size):
            optimizer.zero_grad(set_to_none=True)
            if stochastic:
                mean, log_std = policy.distribution(observations, route)
                loss = censored_action_nll(mean, log_std, actions).mean()
            elif sample_weights is not None:
                per_sample_loss = (policy(observations, route) - actions).square().mean(dim=-1)
                loss = (weights[0] * per_sample_loss).mean()
            else:
                loss = nn.functional.mse_loss(policy(observations, route), actions)
            if cuda:
                epoch_losses.append(loss.detach())
            elif not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite BC loss")
            loss.backward()
            optimizer.step()
            updates += 1
            samples_seen += len(observations)
        # Check every CUDA loss with one host synchronization before metrics or checkpoint selection.
        if cuda and not torch.isfinite(torch.stack(epoch_losses)).all():
            raise FloatingPointError("Nonfinite BC loss")
        if keep_last and epoch != epochs:
            continue
        policy.eval()
        record = dict(epoch=epoch, **metrics())
        history.append(record)
        if progress is not None:
            progress(record)
        if not keep_last and record["validation_loss"] < best_loss:
            best_loss, best_epoch = record["validation_loss"], epoch
            best_state = deepcopy(policy.state_dict())
    if save_final is not None:
        save_final(policy)
    if keep_last:
        best_epoch = epochs
    else:
        policy.load_state_dict(best_state)
    return dict(initial=initial, best_epoch=best_epoch, actual_gradient_updates=updates,
                total_sample_visits=samples_seen, history=history, **metrics(), **extra)
