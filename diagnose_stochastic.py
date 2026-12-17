"""Compare saved CW5 policies on fixed held-out and Variant A observations."""

import argparse
from base64 import b64encode
from html import escape
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from plotly.offline import get_plotlyjs
import torch

from artifacts import PROJECT, file_hash, run_path, write_json
from data import ACTION_DIM, HORIZON, OBSERVATION_DIM
from policy import BOUNDARY, GeneralPolicy
from visualize_mixed_residual import ARCHIVE, STYLE, TASKS

DRAWS = 64
FIELDS = ("reference", "archived", "median", "sample", "p05", "p95", "latent_std")


def describe(array):
    rows = array.reshape(-1, ACTION_DIM)
    return dict(mean=rows.mean(axis=0).tolist(), std=rows.std(axis=0).tolist(),
                quantiles=np.quantile(rows, (.05, .5, .95), axis=0).tolist(),
                exact_saturation=(np.abs(rows) == 1).mean(axis=0).tolist(),
                censored_fraction=(np.abs(rows) >= BOUNDARY).mean(axis=0).tolist())


def distance(left, right):
    delta = (left - right).reshape(-1, ACTION_DIM)
    return dict(mse=np.square(delta).mean(axis=0).tolist(), mae=np.abs(delta).mean(axis=0).tolist())


def drift(values, previous):
    result = {}
    for key in ("archived", "median", "sample", "latent_std"):
        first, second = (values[key].reshape(-1, ACTION_DIM), previous[key].reshape(-1, ACTION_DIM))
        # Equal-size, equally weighted empirical 1D distributions.
        w1 = np.abs(np.sort(first, axis=0) - np.sort(second, axis=0)).mean(axis=0)
        result[key] = dict(**distance(first, second), wasserstein_1=w1.tolist())
    return result


@torch.no_grad()
def predict(policy, archived, observations, targets, task_id, seed):
    rows = torch.from_numpy(observations.reshape(-1, OBSERVATION_DIM))
    ids = torch.full((len(rows),), task_id, dtype=torch.long)
    mean, log_std = policy.distribution(rows, ids)
    std = log_std.exp()
    rng = torch.Generator().manual_seed(seed)
    noise = torch.randn(DRAWS, len(rows), ACTION_DIM, generator=rng)
    samples = policy._bounded(mean + std * noise).numpy()
    lower, upper = np.quantile(samples, (.05, .95), axis=0).astype(np.float32)
    values = dict(reference=targets, archived=archived(rows, ids).numpy(), median=policy(rows, ids).numpy(),
                  sample=samples[0], p05=lower, p95=upper, latent_std=std.numpy())
    values = {key: value.reshape(targets.shape) for key, value in values.items()}
    if not all(np.isfinite(value).all() for value in values.values()):
        raise FloatingPointError("Nonfinite action diagnostic")
    limits = policy.distribution_settings
    expected_mse = np.square(samples - targets.reshape(-1, ACTION_DIM)).mean(axis=(0, 1))
    report = dict(rows=len(rows), action_seed=seed,
                  action_statistics={key: describe(values[key]) for key in ("reference", "archived", "median", "sample")},
                  all_draw_action_statistics=describe(samples),
                  reference_error={key: distance(values[key], targets) for key in ("archived", "median", "sample")},
                  expected_sample_mse=expected_mse.tolist(),
                  sample_vs_median=distance(values["sample"], values["median"]),
                  median_vs_archived=distance(values["median"], values["archived"]),
                  latent_std=dict(mean=std.mean(dim=0).tolist(), min=std.amin(dim=0).tolist(),
                                  max=std.amax(dim=0).tolist(),
                                  quantiles=np.quantile(std.numpy(), (.05, .5, .95), axis=0).tolist(),
                                  at_min=(log_std == limits["min_log_std"]).float().mean(dim=0).tolist(),
                                  at_max=(log_std == limits["max_log_std"]).float().mean(dim=0).tolist()),
                  empirical_interval_width=(values["p95"] - values["p05"]).mean(axis=(0, 1)).tolist())
    return values, report


def load_policies(root, tasks, policy_type):
    policies, provenance = [], []
    for stage, task in enumerate(tasks):
        directory = root / f"stage_{stage}_{task}"
        path = directory / "policy.pt"
        report = json.loads((directory / "report.json").read_text())
        digest = file_hash(path)
        policy, metadata = GeneralPolicy.load(path, expected_policy_type=policy_type)
        if (digest != report["policy_sha256"] or metadata["stage"] != stage
                or policy.task_order[:len(tasks)] != tuple(tasks)):
            raise ValueError(f"Checkpoint lineage differs for {path}")
        policies.append(policy.requires_grad_(False))
        provenance.append(dict(path=str(path), sha256=digest, stage=stage))
    return policies, provenance


def read_observations(path, bank, draws_per_episode):
    with np.load(path, allow_pickle=False) as archive:
        real, generated, expert, teacher, goals, groups = (
            archive[key] for key in ("observations_real", "observations_A", "expert_actions",
                                     "frozen_actions_A", "goals", "draw_episode")
        )
    for obs, actions in ((real, expert), (generated, teacher)):
        if (obs.shape != (len(obs), HORIZON, OBSERVATION_DIM) or actions.shape != (len(obs), HORIZON, ACTION_DIM)
                or not np.isfinite(obs).all() or not np.isfinite(actions).all() or (np.abs(actions) > 1).any()):
            raise ValueError(f"Invalid observation or action arrays in {path}")
    if (goals.shape != (len(real), 3) or len(real) != len(bank["source_episode_ids"])
            or len(real) != len(bank["configuration_ids"]) or groups.shape != (len(generated),)
            or not np.issubdtype(groups.dtype, np.integer) or (groups < 0).any() or (groups >= len(real)).any()
            or not (np.bincount(groups, minlength=len(real)) == draws_per_episode).all()
            or not np.array_equal(real[:, 1:, 18:36], real[:, :-1, :18])
            or np.array_equal(generated[:, 1:, 18:36], generated[:, :-1, :18])
            or not np.all(real[..., -3:] == goals[:, None]) or not np.all(generated[..., -3:] == goals[groups, None])):
        raise ValueError(f"Invalid goal matching or state history in {path}")
    return {"real": (real, expert), "generated": (generated, teacher)}, goals, groups


def pack(values):
    data = np.stack([values[key] for key in FIELDS], axis=-2).astype("<f4", copy=False)
    return b64encode(data.tobytes()).decode("ascii")


def task_diagnostics(task_id, task, run, observations, bank, draws_per_episode, policies, archived):
    path = observations / task / "samples.npz"
    corpora, goals, groups = read_observations(path, bank, draws_per_episode)
    raw, stages, pages = {}, {}, {}
    for index, (corpus, (obs, targets)) in enumerate(corpora.items()):
        previous = acquisition = None
        # Reuse diagnostic noise across stages on the same inputs to measure policy drift.
        seed = 3_000_000 + task_id * 1000 + index
        for stage in range(task_id, len(policies)):
            values, report = predict(policies[stage], archived[stage], obs, targets, task_id, seed)
            if previous is not None:
                report.update(drift_from_previous=drift(values, previous),
                              drift_from_acquisition=drift(values, acquisition))
            else:
                acquisition = values
            previous = values
            stages.setdefault(str(stage), {})[corpus] = report
            pages.setdefault(str(stage), {})[corpus] = pack(values)
            raw.update({f"{corpus}_{stage}_{key}": values[key] for key in FIELDS})
    filename = f"{task}.npz"
    np.savez_compressed(run / filename, **raw, goals=goals, draw_episode=groups,
                        source_episode_ids=bank["source_episode_ids"],
                        configuration_ids=bank["configuration_ids"], task_id=task_id)
    label = TASKS[task.removesuffix("-v3")][0]
    return (dict(source=str(path), sha256=file_hash(path), source_bank=bank, arrays=filename, stages=stages),
            dict(title=label, task=task, steps=HORIZON, draws=DRAWS, stages=pages, fields=FIELDS,
                 source_ids=bank["source_episode_ids"], goal_for_group=groups.tolist(), goals=goals.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Name of a finished stochastic policy run")
    parser.add_argument("--observations", type=Path, default=PROJECT / "outputs/cw5-single-frame-30-seed0/diagnostics")
    parser.add_argument("--reference-run", type=Path, default=ARCHIVE.parent.parent)
    args = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(1)
    run = run_path(args.run)
    complete = json.loads((run / "complete.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    if cfg.get("policy", {}).get("type") != "squashed_gaussian" or complete["stages"] != cfg["stages"]:
        raise ValueError("Expected complete stochastic policy checkpoints")
    tasks = cfg["tasks"][:cfg["stages"]]
    source = args.observations.resolve()
    reference = args.reference_run.resolve()
    provenance = json.loads((source / "metrics.json").read_text())
    final = reference / f"stage_{len(cfg['tasks']) - 1}_{cfg['tasks'][-1]}"
    if (provenance["variants"]["A"] != "absolute 36D with sampled history"
            or provenance["checkpoints"]["A_generator"] != file_hash(final / "generator.pt")
            or provenance["checkpoints"]["teacher"] != file_hash(final / "policy.pt")):
        raise ValueError("The fixed diagnostic observations do not use the archived Variant A lineage")
    policies, checkpoints = load_policies(run, tasks, "squashed_gaussian")
    archived, reference_checkpoints = load_policies(reference, tasks, "deterministic")
    destination = run / "diagnostics"
    destination.mkdir(exist_ok=False)
    viewers = destination / "visualizations"
    viewers.mkdir()
    template = (PROJECT / "stochastic_actions_viewer.html").read_text()
    plotly = get_plotlyjs()
    metrics, links = {}, []
    for task_id, task in enumerate(tasks):
        report, data = task_diagnostics(task_id, task, destination, source, provenance["banks"][task],
                                        provenance["draws_per_episode"], policies, archived)
        metrics[task] = report
        slug = task.removesuffix("-v3")
        links.append(f'<li><a href="{slug}.html">{escape(data["title"])}</a></li>')
        replacements = dict(TITLE=escape(data["title"]), STYLE=STYLE, PLOTLY=plotly,
                            DATA=json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"))
        html = re.sub(r"@@(TITLE|STYLE|PLOTLY|DATA)@@", lambda match: replacements[match[1]], template)
        (viewers / f"{slug}.html").write_text(html, encoding="utf-8")
        print(f"  Saved action diagnostics for {task}", flush=True)
    (viewers / "index.html").write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sawyer CW5 · Stochastic action diagnostics</title><style>{STYLE}
ul {{ padding: 0; max-width: 460px; list-style: none; }}
li a {{ display: block; padding: 12px 16px; border-bottom: 1px solid #dfe6ea; background: white; }}
</style><main><h1>Sawyer CW5 action diagnostics</h1>
<p>Inspect archived and stochastic policy predictions on held-out expert episodes and goal-matched Variant A pseudo-trajectories.</p>
<ul>{''.join(links)}</ul></main></html>
""", encoding="utf-8")
    write_json(destination / "metrics.json", dict(
        stochastic_checkpoints=checkpoints, archived_checkpoints=reference_checkpoints,
        observation_checkpoints=provenance["checkpoints"], observation_source=str(source),
        references=dict(real="Held-out expert labels", generated="Final archived deterministic policy labels"),
        quantile_draws=DRAWS, action_dimensions=["X", "Y", "Z", "Gripper"],
        paired_scope="Both policies use identical inputs within each corpus. Real and generated groups share goals.",
        processes="Read-only inference on selected checkpoints, outside training and benchmark.",
        tasks=metrics, seconds=perf_counter() - started,
    ))


if __name__ == "__main__":
    main()
