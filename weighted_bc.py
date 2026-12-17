"""Compare five deterministic BC weighting methods on archived Sawyer Hammer demonstrations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from importlib.metadata import version
import json
import multiprocessing

import numpy as np
import torch
import yaml

from artifacts import PROJECT, file_hash, read_verified, run_path, write_json
from data import CONTRACT, read_current_task
from evaluate import rollout_task
from policy import GeneralPolicy, fit_bc
from trajectory_importance import TASK, action_difference, prediction_error

METHODS = ("Uniform", "Post-success", "Action Difference", "APE", "Shuffled APE")
SEEDS = (0, 1, 2)
METRICS = ("success_rate", "mean_episode_return", "validation_mse", "pre_success_mse", "post_success_mse")
APE_HISTORY = 4
POST_WEIGHT = 0.25
RANK_LOW, RANK_HIGH = 0.4, 1.6


def post_success_mask(first_success, horizon):
    first_success = np.asarray(first_success)
    return (first_success[:, None] >= 0) & (np.arange(horizon) > first_success[:, None])


def first_success(root, entry):
    with np.load(root / entry["archive"], allow_pickle=False) as archive:
        return archive["success"].argmax(axis=1)


def get_ape(actions, train, source_digest, analysis):
    excluded = np.setdiff1d(np.arange(len(actions)), train)
    if analysis is not None and (analysis / "summary.json").is_file() and (analysis / "scores.npz").is_file():
        report = json.loads((analysis / "summary.json").read_text())
        ape = report.get("ape", {})
        folds = ape.get("held_out_ids_by_fold", [])
        if (report.get("source", {}).get("sha256") == source_digest and ape.get("history") == APE_HISTORY
                and set(ape.get("training_pool_ids", [])) == set(train) and folds and set(folds[0]) == set(excluded)
                and sorted(i for fold in folds for i in fold) == list(range(len(actions)))):
            with np.load(analysis / "scores.npz", allow_pickle=False) as scores:
                error = scores["action_prediction_error"]
                if (np.array_equal(scores["actions"], actions) and error.shape == actions.shape[:2]
                        and np.array_equal(scores["trajectory_id"], np.arange(len(actions)))
                        and np.array_equal(scores["timestep"], np.arange(actions.shape[1]))
                        and all(np.all(scores["fold"][ids] == i) for i, ids in enumerate(folds))
                        and np.isnan(error[:, :APE_HISTORY]).all()
                        and np.isfinite(error[:, APE_HISTORY:]).all()
                        and (error[:, APE_HISTORY:] >= 0).all()):
                    return error[train], dict(source=str(analysis), scores_sha256=file_hash(analysis / "scores.npz"),
                                              **ape)
    folds = [excluded, *np.array_split(np.random.default_rng(0).permutation(train), 3 if len(train) == 6 else 4)]
    _, error = prediction_error(torch.from_numpy(actions), folds, train, history=APE_HISTORY, epochs=80, seed=0)
    return error[train], dict(source="recomputed", history=APE_HISTORY, epochs=80, seed=0,
                              training_pool_ids=train, held_out_ids_by_fold=[ids.tolist() for ids in folds])


def percentile_weights(scores):
    valid = np.isfinite(scores)
    weights = np.ones(scores.shape, dtype=np.float64)
    if np.count_nonzero(valid) > 1:
        _, group, counts = np.unique(scores[valid], return_inverse=True, return_counts=True)
        zero_based_midranks = np.cumsum(counts) - (counts + 1) / 2
        weights[valid] = RANK_LOW + (RANK_HIGH - RANK_LOW) * zero_based_midranks[group] / (len(group) - 1)
    return weights


def training_weights(diff, ape, post_success, seed, *, phase_preserving=False):
    ranked_ape = percentile_weights(ape)
    rng = np.random.default_rng(seed)
    candidates = (np.ones_like(ranked_ape), np.where(post_success, POST_WEIGHT, 1.0),
                  percentile_weights(diff), ranked_ape)
    weights = [(values / values.mean()).astype(np.float32) for values in candidates]
    if phase_preserving:
        shuffled = weights[-1].copy()
        for row, post in zip(shuffled, post_success, strict=True):
            for phase in (~post, post):
                row[phase] = rng.permutation(row[phase])
    else:
        shuffled = np.stack([rng.permutation(row) for row in weights[-1]])
    return np.stack([*weights, shuffled])


def partition(observations, actions):
    obs = torch.from_numpy(observations).flatten(0, 1)
    act = torch.from_numpy(actions).flatten(0, 1)
    return obs, act, torch.zeros(len(obs), dtype=torch.long)


def fit_one(directory, method, seed, train, validation, val_post, weights, settings):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    policy = GeneralPolicy([TASK], settings["hidden_dim"])
    training = fit_bc(policy, partition(*train), partition(*validation), sample_weights=torch.from_numpy(weights.ravel()),
                      seed=seed, **{key: settings[key] for key in ("epochs", "batch_size", "learning_rate")})
    with torch.inference_mode():
        obs, actions, ids = partition(*validation)
        error = (policy(obs, ids) - actions).square().mean(dim=-1).numpy().reshape(val_post.shape)
    report = dict(method=method, seed=seed, best_epoch=training["best_epoch"],
                  gradient_updates=training["actual_gradient_updates"],
                  validation_mse=float(error.mean()), pre_success_mse=float(error[~val_post].mean()),
                  post_success_mse=float(error[val_post].mean()))
    directory.mkdir(parents=True)
    policy.save(directory / "policy.pt", report)
    write_json(directory / "fit.json", report)
    print(f"Fit {method}, seed {seed}, selected epoch {report['best_epoch']}", flush=True)
    return report


def evaluate_one(directory, fit, spec, seed, episodes):
    torch.set_num_threads(1)
    policy, metadata = GeneralPolicy.load(directory / "policy.pt")
    if metadata != fit:
        raise ValueError("Saved policy metadata differs from the selected fit")
    test = rollout_task(policy, TASK, 0, spec, seed, episodes)
    write_json(directory / "evaluation.json", test)
    print(f"Test {fit['method']}, seed {fit['seed']}, success {test['episode_success_rate']:.0%}", flush=True)
    return dict(**fit, success_rate=test["episode_success_rate"], mean_episode_return=test["mean_episode_return"])


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_results(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped = {method: [r for r in rows if r["method"] == method] for method in METHODS}
    summary = {method: {m: dict(mean=float(np.mean([r[m] for r in runs])),
                                 std=float(np.std([r[m] for r in runs], ddof=1))) for m in METRICS}
               for method, runs in grouped.items()}
    aggregate = [dict(method=method, **{f"{m}_{stat}": value for m in METRICS
                                       for stat, value in summary[method][m].items()}) for method in METHODS]
    write_csv(output / "seed-results.csv", rows)
    write_csv(output / "results.csv", aggregate)
    paired = {}
    for a, b in (("Post-success", "Uniform"), ("APE", "Action Difference"),
                 ("APE", "Shuffled APE"), ("APE", "Post-success")):
        delta = [100 * (first["success_rate"] - second["success_rate"])
                 for first, second in zip(grouped[a], grouped[b], strict=True)]
        paired[f"{a} minus {b}"] = dict(mean_pp=float(np.mean(delta)), by_seed_pp=delta)
    write_json(output / "results.json", dict(seeds=list(SEEDS), methods=summary, paired_success_differences=paired))

    x = np.arange(len(METHODS))
    means = [100 * summary[m]["success_rate"]["mean"] for m in METHODS]
    deviations = [100 * summary[m]["success_rate"]["std"] for m in METHODS]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.bar(x, means, width=0.56, color="#c5d6e5", zorder=2)
    ax.errorbar(x, means, yerr=deviations, fmt="none", color="#1f4965", capsize=5, zorder=4, label="Mean ± SD")
    for i, seed in enumerate(SEEDS):
        y = [100 * next(r["success_rate"] for r in grouped[m] if r["seed"] == seed) for m in METHODS]
        ax.scatter(x + (i - 1) * 0.12, y, marker=("o", "s", "D")[i], s=25, color="#244f67",
                   zorder=5, label=f"Seed {seed}")
    ax.set_xticks(x, ["Uniform", "Post-success", "Action\nDifference", "APE", "Shuffled\nAPE"])
    ax.set_ylim(0, max(105, max(m + s for m, s in zip(means, deviations, strict=True)) + 3))
    ax.set_ylabel("Task success (%)")
    ax.set_title("Sawyer Hammer | Weighted behavior cloning", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), frameon=False, ncols=4)
    fig.savefig(output / "success-rates.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Fresh output directory name")
    parser.add_argument("--ape-run", default="hammer-trajectory-importance", help="Existing trajectory analysis run")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--small", action="store_true", help="Use six fixed training episodes with matched updates")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(1)
    output = run_path(args.run)
    if output.exists():
        raise FileExistsError(f"Analysis output already exists: {output}")

    config = yaml.safe_load((PROJECT / "config.yaml").read_text())
    root = (PROJECT / config["data_root"]).resolve()
    manifest_path = (PROJECT / config["dataset_manifest"]).resolve()
    manifest = json.loads(manifest_path.read_text())
    protocol_sha = manifest["evaluation_sha256"]
    protocol = json.loads(read_verified(PROJECT / config["evaluation_protocol"], protocol_sha))
    if manifest["contract"] != CONTRACT or protocol["data_contract"] != CONTRACT:
        raise ValueError("Expected the archived Sawyer data and evaluation contracts")
    for name, expected in protocol["runtime"].items():
        if version(name) != expected:
            raise ValueError(f"Evaluation requires {name} {expected}")
    settings = config["bc"]
    entry = manifest["tasks"][TASK]
    obs, acts, (train, validation), _ = read_current_task(root, TASK, entry)
    repeats = 1
    if args.small:
        train = np.sort(np.random.default_rng(0).choice(train, size=6, replace=False)).tolist()
        repeats = 4
    observations, actions = obs.numpy(), acts.numpy()
    source = json.loads(read_verified(root / entry["report"], entry["report_sha256"]))["sources"][TASK]
    configurations = source["collection_configurations"]
    spec, test = protocol["environments"][TASK], protocol["evaluation"]
    test_ids = set(spec["ordered_task_hashes"])
    archive_ids = {row["task_data_sha256"] for row in configurations}
    if len(archive_ids) != len(actions) or archive_ids & test_ids or len(test_ids) != test["episodes"]:
        raise ValueError("Expected distinct recorded reset configurations and an independent evaluation bank")

    first = first_success(root, entry)
    post = post_success_mask(first, actions.shape[1])
    print(f"Expert first success t={first.min()}–{first.max()} | post-success samples {post.mean():.2%}", flush=True)
    ape, ape_source = get_ape(actions, train, entry["sha256"], run_path(args.ape_run))
    diff = action_difference(actions)[train]
    weights = np.stack([training_weights(diff, ape, post[train], seed) for seed in SEEDS])
    output.mkdir(parents=True)
    write_csv(output / "expert-success.csv", [dict(trajectory_id=i, source_episode=row["episode_id"],
              split=row["split"] if i in train or i in validation else "unused",
              first_success_timestep=int(first[i]), post_success_rows=int(post[i].sum()),
              post_success_fraction=float(post[i].mean())) for i, row in enumerate(configurations)])
    np.savez_compressed(output / "training-weights.npz", weights=weights, method=np.array(METHODS), seed=np.array(SEEDS),
                        trajectory_id=np.asarray(train), timestep=np.arange(actions.shape[1]))
    write_json(output / "protocol.json", dict(
        task=TASK, source_archive=str(root / entry["archive"]), source_sha256=entry["sha256"],
        train_ids=train, validation_ids=validation, expert_first_success=dict(
            count=len(first), min=int(first.min()), median=float(np.median(first)), max=int(first.max()),
            post_success_rows=int(post.sum()), total_rows=int(post.size), post_success_fraction=float(post.mean()),
            source="SAC expert success trace"),
        ape=ape_source, bc=settings, visits_per_unique_sample_per_epoch=repeats,
        selection="minimum unweighted validation action MSE with earliest epoch breaking ties",
        normalization="raw 39D observations and existing first-layer LayerNorm",
        rank_weight_bounds=[RANK_LOW, RANK_HIGH], post_success_raw_weight=POST_WEIGHT,
        post_success_training_fraction=float(post[train].mean()),
        post_success_weight_share={m: (weights[:, i, post[train]].sum(axis=-1)
                                      / weights[:, i].sum(axis=(1, 2))).astype(float).tolist()
                                   for i, m in enumerate(METHODS)},
        evaluation=dict(**test, protocol_sha256=protocol_sha, configuration_sha256=spec["ordered_task_hashes"]),
        runtime=dict(**protocol["runtime"], torch=version("torch")), seeds=list(SEEDS), methods=list(METHODS),
    ))

    jobs = [(i, j, method, seed, output / f"{i + 1}-{method.lower().replace(' ', '-')}" / f"seed-{seed}")
            for i, method in enumerate(METHODS) for j, seed in enumerate(SEEDS)]
    train_data = (np.tile(observations[train], (repeats, 1, 1)), np.tile(actions[train], (repeats, 1, 1)))
    validation_data = (observations[validation], actions[validation])
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as workers:
        fits = [workers.submit(fit_one, path, method, seed, train_data, validation_data, post[validation],
                               np.tile(weights[j, i], (repeats, 1)), settings) for i, j, method, seed, path in jobs]
        reports = [fit.result() for fit in fits]
        if len({r["gradient_updates"] for r in reports}) != 1:
            raise ValueError("Training updates differ across experimental groups")
        tests = [workers.submit(evaluate_one, job[-1], report, spec, test["seed"], test["episodes"])
                 for job, report in zip(jobs, reports, strict=True)]
        write_results(output, [evaluation.result() for evaluation in tests])
    print(output, flush=True)


if __name__ == "__main__":
    main()
