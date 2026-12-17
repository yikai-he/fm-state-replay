"""Score recorded Sawyer Hammer demonstrations with action-only metrics and optional paired rollouts."""

import argparse
import json

import numpy as np
import torch
from torch import nn
import yaml

from artifacts import PROJECT, read_verified, run_path, write_json
from data import ACTION_DIM, CONTRACT, read_current_task

TASK = "hammer-v3"


def action_difference(actions):
    score = np.full(actions.shape[:2], np.nan, dtype=actions.dtype)
    score[:, 1:] = np.linalg.norm(np.diff(actions, axis=1), axis=-1)
    return score


def action_histories(actions, history):
    if actions.ndim != 3 or actions.shape[-1] != ACTION_DIM or not 1 <= history < actions.shape[1]:
        raise ValueError("Expected actions (episodes, timesteps, 4) and 1 <= history < timesteps")
    windows = actions.unfold(1, history, 1)[:, :-1].transpose(-1, -2)
    return windows.flatten(2), actions[:, history:]


def prediction_error(actions, folds, training_ids, *, history, epochs, seed):
    """Score each trajectory with a model that has never been fitted on its windows."""
    x, y = action_histories(actions, history)
    if len(folds) < 2 or any(not len(ids) for ids in folds) or sorted(np.concatenate(folds)) != list(range(len(x))):
        raise ValueError("Folds must be a nonempty partition of whole episodes")
    predictions = torch.full_like(actions, torch.nan)
    for fold, held_out in enumerate(folds):
        train = np.setdiff1d(training_ids, held_out)
        if not len(train):
            raise ValueError("Every fold needs separate training episodes")
        train_x, train_y = x[train].flatten(0, 1), y[train].flatten(0, 1)
        torch.manual_seed(seed + fold)
        model = nn.Sequential(nn.Linear(x.shape[-1], 64), nn.ReLU(), nn.Linear(64, 64),
                              nn.ReLU(), nn.Linear(64, ACTION_DIM), nn.Tanh())
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        shuffle = torch.Generator().manual_seed(seed + fold)
        for _ in range(epochs):
            for idx in torch.randperm(len(train_x), generator=shuffle).split(256):
                loss = nn.functional.mse_loss(model(train_x[idx]), train_y[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            predictions[held_out, history:] = model(x[held_out])
    error = (predictions - actions).square().sum(dim=-1)
    return predictions.numpy(), error.numpy()


def spearman(x, y):
    from scipy.stats import spearmanr

    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


def hammer_context(observations, actions):
    height = 1000 * observations[..., 6]
    nail = 1000 * (observations[..., 12] - observations[:, :1, 12])
    markers = []
    for command, travel in zip(actions[..., 3], nail, strict=True):
        close = np.flatnonzero(command > 0.5)
        markers.append(dict(first_close_command_timestep=int(close[0]) if len(close) else None,
                            fastest_nail_advance_observed_timestep=int(np.argmax(np.diff(travel))) + 1))
    return height, nail, markers


def plot(output, scores, episode, marker, perturbations):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = 4 if perturbations is None else 5
    fig, axes = plt.subplots(rows, 1, sharex=True, figsize=(11, 2 * rows), layout="constrained")
    t = scores["timestep"]
    for action, name, color in zip(scores["actions"][episode].T, ("Δx", "Δy", "Δz", "Gripper"),
                                   ("#165fa7", "#0c8469", "#b95419", "#592e83"), strict=True):
        axes[0].plot(t, action, color=color, label=name, linewidth=1.2)
    axes[0].set_ylabel("Expert action")
    axes[0].legend(loc="upper right", ncols=4, frameon=False)
    axes[1].plot(t, scores["action_difference"][episode], color="#165fa7")
    axes[1].set_ylabel("Action difference\nL2 distance")
    axes[2].plot(t, scores["action_prediction_error"][episode], color="#592e83")
    axes[2].set_ylabel("APE\nSquared L2 error")
    axes[3].plot(t, scores["hammer_height_mm"][episode], color="#b95419", label="Hammer height")
    axes[3].plot(t, scores["nail_travel_mm"][episode], color="#0c8469", label="Nail travel (+Y)")
    axes[3].set_ylabel("Object position\n(mm)")
    axes[3].legend(loc="upper right", frameon=False)
    event_lines = [(marker["first_close_command_timestep"], "Close command", "#596676"),
                   (marker["fastest_nail_advance_observed_timestep"], "Fastest nail advance", "#0c8469")]
    if perturbations is not None:
        row = np.flatnonzero(perturbations["trajectory_id"] == episode).item()
        sample_t = perturbations["timestep"]
        drop = 100 * perturbations["success_drop"]
        axes[4].plot(sample_t, drop.mean(axis=0), "o", ms=5, mfc="none", color="#165fa7",
                     label="Held-out mean")
        axes[4].plot(sample_t, drop[row], "x", ms=5, color="#b95419", label="Shown trajectory")
        axes[4].set_ylabel("Random perturbation\nSuccess drop (pp)")
        axes[4].set_ylim(-3, max(10, float(drop.max()) * 1.15))
        axes[4].legend(loc="upper right", frameon=False)
        event_lines.append((perturbations["baseline_first_success"][row], "First success after action", "#a55830"))
    for ax in axes:
        for step, _, color in event_lines:
            if step is not None:
                ax.axvline(step, color=color, alpha=0.55, linewidth=0.9, linestyle="--")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    legend = "  ·  ".join(f"{name} t={step}" for step, name, _ in event_lines if step is not None)
    axes[0].set_title(legend, fontsize=10, loc="left")
    axes[-1].set_xlabel("Original timestep (zero-based)")
    source_id = scores["source_trajectory_id"][episode]
    fig.suptitle(f"Sawyer Hammer | Held-out episode {episode} (source {source_id})", fontweight="bold")
    axes[-1].set_xlim(0, t[-1])
    fig.savefig(output / "hammer-trajectory.png", dpi=160)
    axes[-1].set_xlim(0, 65)
    fig.savefig(output / "hammer-trajectory-detail.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Fresh analysis directory name under outputs/")
    parser.add_argument("--history", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--perturb", action="store_true", help="Run the optional SAC expert MetaWorld experiment")
    parser.add_argument("--epsilon", type=float, default=0.2, help="Per-action-dimension perturbation bound")
    parser.add_argument("--trials", type=int, default=12, help="Shared perturbation draws per sampled timestep")
    args = parser.parse_args()
    if args.epochs < 1 or args.trials < 1 or args.seed < 0 or not 0 < args.epsilon <= 1:
        parser.error("Expected positive epochs/trials, nonnegative seed and 0 < epsilon <= 1")
    output = run_path(args.run)
    if output.exists():
        raise FileExistsError(f"Analysis output already exists: {output}")
    torch.set_num_threads(1)
    config = yaml.safe_load((PROJECT / "config.yaml").read_text())
    root = (PROJECT / config["data_root"]).resolve()
    manifest_path = (PROJECT / config["dataset_manifest"]).resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest["contract"] != CONTRACT:
        raise ValueError("The dataset manifest differs from the Sawyer contract")
    entry = manifest["tasks"][TASK]
    obs, actions, (train, validation), _ = read_current_task(root, TASK, entry)
    source = json.loads(read_verified(root / entry["report"], entry["report_sha256"]))["sources"][TASK]
    configurations = source["collection_configurations"]
    if len({c["task_data_sha256"] for c in configurations}) != len(actions):
        raise ValueError("The Hammer cross-validation expects one episode per reset configuration")
    # Cross-fit the training episodes separately from validation.
    folds = [np.asarray(validation), *np.array_split(np.random.default_rng(args.seed).permutation(train), 4)]
    pred, ape = prediction_error(actions, folds, train, history=args.history, epochs=args.epochs, seed=args.seed)
    obs, actions = obs.numpy(), actions.numpy()
    diff = action_difference(actions)
    height, nail, markers = hammer_context(obs, actions)
    ids = np.arange(len(actions))
    membership = np.empty(len(actions), dtype=int)
    for i, fold in enumerate(folds):
        membership[fold] = i
    scores = dict(trajectory_id=ids, source_trajectory_id=np.array([c["episode_id"] for c in configurations]),
                  trajectory_sha256=np.array(source["trajectory_sha256"]),
                  configuration_sha256=np.array([c["task_data_sha256"] for c in configurations]),
                  reset_seed=np.array(source["seeds"]), episode_success=np.array(source["episode_successes"]),
                  timestep=np.arange(actions.shape[1]), fold=membership, actions=actions,
                  action_difference=diff, predicted_actions=pred, action_prediction_error=ape,
                  hammer_height_mm=height, nail_travel_mm=nail)
    nail_times = np.array([m["fastest_nail_advance_observed_timestep"] for m in markers])
    example = min(validation, key=lambda i: (abs(nail_times[i] - np.median(nail_times[validation])), i))

    perturbations = None
    perturb_summary = dict(status="not_requested", reason="Run with --perturb to evaluate in MetaWorld")
    if args.perturb:
        from hammer_perturbations import run_perturbations

        try:
            perturbations, perturb_summary = run_perturbations(
                source, obs, actions, validation,
                epsilon=args.epsilon, trials=args.trials, seed=args.seed)
        except (ImportError, FileNotFoundError) as error:
            perturb_summary = dict(status="unavailable", reason=str(error))
            print(f"Hammer perturbations unavailable: {error}", flush=True)
    if perturbations is not None:
        t = perturbations["timestep"]
        at_risk = perturbations["at_risk"]
        drop = perturbations["success_drop"][at_risk]
        perturb_summary["spearman_on_sampled_at_risk_pairs"] = {
            name: spearman(metric[np.ix_(validation, t)][at_risk], drop)
            for name, metric in (("action_difference", diff), ("action_prediction_error", ape))}

    episode_summary = [dict(trajectory_id=i, **markers[i],
                            peak_action_difference_timestep=int(np.nanargmax(diff[i])),
                            peak_action_prediction_error_timestep=int(np.nanargmax(ape[i])),
                            spearman_action_difference_ape=spearman(diff[i], ape[i])) for i in validation]
    summary = dict(
        task=TASK, source=dict(archive=str(root / entry["archive"]), sha256=entry["sha256"],
                               manifest=str(manifest_path), kind=source["kind"]),
        trajectories=len(actions), timesteps_per_trajectory=len(scores["timestep"]),
        archived_successes=int(scores["episode_success"].sum()), seed=args.seed,
        ape=dict(history=args.history, epochs=args.epochs, hidden_widths=[64, 64],
                 scoring="squared L2 on native actions using out-of-fold predictions",
                 training_pool_ids=train, held_out_ids_by_fold=[fold.tolist() for fold in folds]),
        held_out=dict(
            trajectory_ids=validation, example_trajectory_id=example,
            scored_timesteps=int(np.isfinite(ape[validation]).sum()),
            spearman_action_difference_ape=spearman(diff[validation], ape[validation]),
            mean_ape=float(np.nanmean(ape[validation])),
            repeat_last_action_mean_squared_l2=float(np.mean(diff[validation, args.history:] ** 2)),
            episodes=episode_summary),
        random_perturbation=perturb_summary,
    )
    output.mkdir(parents=True)
    np.savez_compressed(output / "scores.npz", **scores)
    if perturbations is not None:
        np.savez_compressed(output / "perturbations.npz", **perturbations)
    plot(output, scores, example, markers[example], perturbations)
    write_json(output / "summary.json", summary)
    print(output, flush=True)


if __name__ == "__main__":
    main()
