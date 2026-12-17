"""Post-hoc closed-loop and expert-state phase analysis for the archived Sawyer Hammer policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from importlib.metadata import version
import json
import multiprocessing

import numpy as np
import torch
import yaml

from artifacts import PROJECT, file_hash, read_verified, run_path, write_json
from continual_weighted_replay import checkpoint
from data import ACTION_DIM, CONTRACT, HORIZON, OBSERVATION_DIM, read_current_task
from evaluate import rollout_task
from hammer_perturbations import ARCHIVE_ATOL, rollout
from policy import GeneralPolicy
from replay_results import mean_sd
from trajectory_importance import TASK, spearman
from weighted_bc import write_csv

METHODS = ("no-replay", "uniform", "ape", "phase-shuffled-ape")
EVENTS = ("approach", "lift_proxy", "nail_advancement", "success")
ACTION_PHASES = (*EVENTS, "post_success")
OUTCOMES = (*EVENTS, "out_of_order_failure", "out_of_order_success", "ordered_success")
APPROACH_M, LIFT_M, ADVANCE_M = 0.030, 0.045, 0.010


def trace_arrays(episodes):
    state = (episodes, HORIZON + 1)
    transitions = (episodes, HORIZON)
    return dict(observations=np.full((*state, OBSERVATION_DIM), np.nan), tcp_position=np.full((*state, 3), np.nan),
                handle_distance=np.full(state, np.nan), physics_unstable=np.zeros(state, dtype=bool),
                actions=np.full((*transitions, ACTION_DIM), np.nan, dtype=np.float32),
                rewards=np.full(transitions, np.nan), success_flags=np.zeros(transitions, dtype=bool))


def capture_state(trace, env, episode, state, observation, action, reward, info):
    tcp = env.tcp_center
    geom = env.data.geom("HammerHandle")
    axis = geom.xmat.reshape(3, 3)[:, 2]
    offset = tcp - geom.xpos
    half_length = env.HAMMER_HANDLE_LENGTH / 2
    closest = np.clip(offset @ axis, -half_length, half_length) * axis
    trace["observations"][episode, state] = observation
    trace["tcp_position"][episode, state] = tcp
    trace["handle_distance"][episode, state] = np.linalg.norm(offset - closest)
    trace["physics_unstable"][episode, state] = env._did_see_sim_exception
    if action is not None:
        trace["actions"][episode, state - 1] = action
        trace["rewards"][episode, state - 1] = reward
        trace["success_flags"][episode, state - 1] = bool(info["success"])


def complete_trace(trace):
    if any(not np.isfinite(array).all() for array in trace.values()):
        raise ValueError("An episode did not record every state and action")
    obs = trace["observations"]
    return dict(**trace, gripper_opening=obs[..., 3], hammer_position=obs[..., 4:7], nail_position=obs[..., 11:14],
                state_timestep=np.arange(HORIZON + 1), action_timestep=np.arange(HORIZON))


def event_times(trace):
    nail_y = trace["nail_position"][..., 1]
    success = np.pad(trace["success_flags"], ((0, 0), (1, 0)))
    mask = np.stack((trace["handle_distance"] <= APPROACH_M, trace["hammer_position"][..., 2] >= LIFT_M,
                     nail_y - nail_y[:, :1] >= ADVANCE_M, success), axis=-1)
    return np.where(mask.any(axis=1), mask.argmax(axis=1), -1)


def ordered_events(times):
    observed = times >= 0
    order = np.concatenate((np.ones((len(times), 1), dtype=bool), times[:, 1:] >= times[:, :-1]), axis=1)
    prefix = np.logical_and.accumulate(observed & order, axis=1)
    anomaly = (observed & ~prefix).any(axis=1)
    return observed, prefix, anomaly


def failure_categories(times):
    observed, _, anomaly = ordered_events(times)
    first_missing = (~observed).argmax(axis=1)
    success = observed[:, -1]
    return np.where(success, np.where(anomaly, 5, 6), np.where(anomaly, 4, first_missing))


def expert_action_phases(times, horizon):
    observed, _, anomaly = ordered_events(times)
    if not observed.all() or anomaly.any():
        raise ValueError("Expert action segmentation requires observed milestones in order")
    # The action that triggers the event is in the preceding phase. Policy inputs use s[t].
    return (np.arange(horizon)[None, :, None] >= times[:, None]).sum(axis=-1)


def held_out_expert(source):
    import metaworld
    from metaworld.envs.sawyer_hammer_v3 import SawyerHammerEnvV3

    cfg = yaml.safe_load((PROJECT / "config.yaml").read_text())
    root = (PROJECT / cfg["data_root"]).resolve()
    manifest = json.loads(read_verified(source["data_manifest"], source["data_manifest_sha256"]))
    entry = manifest["tasks"][TASK]
    obs, actions, (train, validation), _ = read_current_task(root, TASK, entry)
    report = json.loads(read_verified(root / entry["report"], entry["report_sha256"]))["sources"][TASK]
    obs, actions = obs[validation].numpy(), actions[validation].numpy()
    trace = trace_arrays(len(validation))
    for row, i in enumerate(validation):
        config = report["collection_configurations"][i]
        if config["split"] != "validation":
            raise ValueError("Expected held-out Hammer configurations")
        task = metaworld._encode_task(TASK, dict(rand_vec=obs[row, 0, 4:7].astype(np.float64),
                                                env_cls=SawyerHammerEnvV3, partially_observable=False))
        recorded = iter(actions[row])
        rollout(SawyerHammerEnvV3, task, config["reset_seed"], lambda obs, deterministic: (next(recorded), None),
                trace=lambda env, t, s, a, r, info: capture_state(trace, env, row, t, s, a, r, info))
    trace = complete_trace(trace)
    error = float(np.max(np.abs(trace["observations"][:, :-1] - obs)))
    if (error > ARCHIVE_ATOL or not np.array_equal(trace["actions"], actions)
            or not np.array_equal(trace["success_flags"].any(axis=1), np.array(report["episode_successes"])[validation])):
        raise ValueError("Held-out recorded-action playback differs from the expert archive")
    times = event_times(trace)
    return dict(**trace, archived_observations=obs, trajectory_id=np.asarray(validation),
                first_event_state=times, action_phase=expert_action_phases(times, HORIZON)), dict(
        archive_sha256=entry["sha256"], archive=str(root / entry["archive"]), held_out_ids=validation,
        training_ids=train, max_observation_error=error, first_event_state=times.tolist())


def check_parity(actual, expected):
    if actual["ordered_task_hashes"] != expected["ordered_task_hashes"]:
        raise ValueError("Evaluation reset order differs from the original study")
    keys = ("configuration_index", "configuration_sha256", "reset_seed", "episode_length", "episode_success",
            "final_step_success")
    max_error = 0.0
    for a, b in zip(actual["per_episode"], expected["per_episode"], strict=True):
        error = abs(a["episode_return"] - b["episode_return"])
        if any(a[k] != b[k] for k in keys) or error > 1e-8:
            raise ValueError(f"Benchmark changed at configuration {b['configuration_index']}: original {b}; traced {a}")
        max_error = max(max_error, error)
    return max_error


def collect(path, target, tasks, key, spec, seed, expert):
    torch.set_num_threads(1)
    method, model_seed, stage = key
    original = json.loads(path.with_name("evaluation.json").read_text())
    fit = json.loads(path.with_name("fit.json").read_text())
    digest = file_hash(path)
    if not (digest == original["policy_sha256"] == fit["policy_sha256"]):
        raise ValueError(f"Checkpoint hashes disagree for {path}")
    policy, metadata = GeneralPolicy.load(path, expected_policy_type="deterministic")
    if (policy.task_order != tuple(tasks) or metadata["stage"] != stage or original["stage"] != stage
            or metadata["seed"] != model_seed or metadata["method"] != method):
        raise ValueError(f"Unexpected checkpoint identity for {path}")
    expected = original["results"][TASK]
    trace = trace_arrays(len(expected["per_episode"]))
    task_index = tasks.index(TASK)
    actual = rollout_task(policy, TASK, task_index, spec, seed, len(trace["actions"]), trace=partial(capture_state, trace))
    parity = check_parity(actual, expected)
    trace = complete_trace(trace)
    times = event_times(trace)
    obs = torch.from_numpy(expert["archived_observations"]).flatten(0, 1)
    with torch.inference_mode():
        pred = policy(obs, torch.full((len(obs),), task_index, dtype=torch.long)).numpy().reshape(expert["actions"].shape)
    error = np.square(pred - expert["actions"]).mean(axis=-1, dtype=np.float64)
    phase_mse = [float(error[expert["action_phase"] == i].mean()) for i in range(len(ACTION_PHASES))]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        np.savez_compressed(stream, **trace, first_event_state=times, expert_predicted_actions=pred,
                            configuration_sha256=np.array(actual["ordered_task_hashes"]),
                            reset_seed=np.array([r["reset_seed"] for r in actual["per_episode"]]))
    return dict(method=method, seed=model_seed, stage=stage, path=str(target.relative_to(target.parents[3])),
                policy_sha256=digest, max_episode_return_error=parity, episodes=len(times),
                success_rate=actual["episode_success_rate"], final_step_success_rate=actual["final_step_success_rate"],
                times=times, mse=phase_mse, unstable_episodes=int(trace["physics_unstable"].any(axis=1).sum()))


def phase_counts(times):
    observed, prefix, _ = ordered_events(times)
    numerators = prefix.sum(axis=0)
    return observed.sum(axis=0), numerators, np.r_[len(times), numerators[:-1]]


def drop(before, after):
    return None if before is None or after is None else before - after


def summarize(output, acquisitions, seeds, expert):
    event_rows, seed_rows, action_rows, totals, failures = [], [], [], [], []
    for key, record in sorted(acquisitions.items()):
        times = record["times"]
        anomaly = ordered_events(times)[2]
        for i, outcome in enumerate(failure_categories(times)):
            event_rows.append(dict(method=key[0], seed=key[1], stage=key[2], configuration_index=i,
                                   event_order_anomaly=bool(anomaly[i]), outcome=OUTCOMES[outcome],
                                   **dict(zip(EVENTS, times[i].tolist()))))
    for method in METHODS:
        for stage in range(5):
            cells = [acquisitions[method if stage else "shared", seed, stage] for seed in seeds]
            count = [phase_counts(cell["times"]) for cell in cells]
            baseline = [acquisitions["shared", seed, 0] for seed in seeds]
            base_count = [phase_counts(cell["times"]) for cell in baseline]
            for i, event in enumerate(EVENTS):
                phase_rows = []
                eligible_times = [cell["times"][:, i] for cell in cells]
                for seed, n, b, observed in zip(seeds, count, base_count, eligible_times, strict=True):
                    done, num, den = (int(x[i]) for x in n)
                    rate = done / len(cells[0]["times"])
                    conditional = num / den if den else None
                    base_cond = float(b[1][i] / b[2][i]) if b[2][i] else None
                    phase_rows.append(dict(method=method, stage=stage, seed=seed, event=event, completed=done,
                                           episodes=len(observed), completion_rate=rate, conditional_numerator=num,
                                           conditional_denominator=den, conditional_rate=conditional,
                                           completion_drop=float(b[0][i] / len(observed) - rate),
                                           conditional_drop=drop(base_cond, conditional),
                                           median_first_state=float(np.median(observed[observed >= 0])) if done else None))
                seed_rows.extend(phase_rows)
                times = np.concatenate([t[t >= 0] for t in eligible_times])
                q = np.quantile(times, [0.25, 0.5, 0.75]).tolist() if len(times) else [None] * 3
                num = sum(r["conditional_numerator"] for r in phase_rows)
                den = sum(r["conditional_denominator"] for r in phase_rows)
                totals.append(dict(method=method, stage=stage, event=event, q25_first_state=q[0],
                                   median_first_state=q[1], q75_first_state=q[2],
                                   completed=len(times), episodes=sum(r["episodes"] for r in phase_rows),
                                   conditional_numerator=num, conditional_denominator=den,
                                   conditional_pooled_rate=num / den if den else None,
                                   defined_conditional_seeds=sum(row["conditional_rate"] is not None for row in phase_rows),
                                   **{f"{m}_{s}": v for m in ("completion_rate", "conditional_rate", "completion_drop",
                                                              "conditional_drop")
                                      for s, v in mean_sd([row[m] for row in phase_rows]).items()}))
            for seed, cell, base in zip(seeds, cells, baseline, strict=True):
                for i, phase in enumerate(ACTION_PHASES):
                    action_rows.append(dict(method=method, stage=stage, seed=seed, phase=phase,
                                            expert_action_rows=int((expert["action_phase"] == i).sum()),
                                            action_mse=cell["mse"][i], mse_growth=cell["mse"][i] - base["mse"][i]))
            outcomes = failure_categories(np.concatenate([cell["times"] for cell in cells]))
            failures.append(dict(method=method, stage=stage, episodes=len(outcomes),
                                 **dict(zip(OUTCOMES, np.bincount(outcomes, minlength=len(OUTCOMES)).tolist()))))

    errors = {(r["method"], r["stage"], r["seed"], r["phase"]): r["mse_growth"] for r in action_rows}
    correlations = []
    for event in EVENTS:
        for cohort in ("all", "replay-only"):
            rows = [r for r in seed_rows if r["stage"] and r["event"] == event
                    and (cohort == "all" or r["method"] != "no-replay")]
            x = np.array([errors[r["method"], r["stage"], r["seed"], event] for r in rows])
            y = np.array([r["completion_drop"] for r in rows])
            correlations.append(dict(event=event, cohort=cohort, paired_cells=len(rows), spearman=spearman(x, y)))
    write_csv(output / "rollout-events.csv", event_rows)
    for filename, rows in (("seed-phase-rates.csv", seed_rows), ("phase-rates.csv", totals)):
        write_csv(output / filename, [{k: "undefined" if v is None and k.startswith("conditional_") else v
                                       for k, v in row.items()} for row in rows])
    write_csv(output / "failure-distribution.csv", failures)
    write_csv(output / "expert-action-mse.csv", action_rows)
    write_csv(output / "mse-completion-correlation.csv", correlations)
    return totals, failures, action_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default="cw5-weighted-episodic")
    parser.add_argument("--run", required=True, help="Fresh output directory name")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(1)
    output, source_dir = run_path(args.run), run_path(args.source_run)
    source = json.loads((source_dir / "protocol.json").read_text())
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    cfg = yaml.safe_load((PROJECT / "config.yaml").read_text())
    protocol = json.loads(read_verified(PROJECT / cfg["evaluation_protocol"], source["environment_protocol_sha256"]))
    tasks, seeds, test = source["tasks"], source["seeds"], source["evaluation"]
    if (source["smoke"] or tasks != protocol["tasks"] or tasks[0] != TASK or len(tasks) != 5
            or not set(METHODS) <= set(source["methods"]) or len(set(seeds)) != 3
            or protocol["data_contract"] != CONTRACT or test != protocol["evaluation"] or test["episodes"] != 50):
        raise ValueError("Expected the full independent Sawyer CW5 protocol")
    for package, expected in source["runtime"].items():
        if version(package) != expected:
            raise ValueError(f"Original evaluation requires {package} {expected}")
    expert, provenance = held_out_expert(source)
    acquisition = json.loads((source_dir / "acquisition-0.json").read_text())
    if (provenance["held_out_ids"] != acquisition["validation_ids"] or provenance["training_ids"] != acquisition["train_ids"]
            or provenance["archive_sha256"] != acquisition["archive_sha256"]):
        raise ValueError("The archived expert validation episodes differ from the original training split")
    output.mkdir(parents=True)
    np.savez_compressed(output / "held-out-expert.npz", **expert)
    write_json(output / "protocol.json", dict(source_run=str(source_dir), seeds=seeds, methods=METHODS,
               environment_protocol_sha256=source["environment_protocol_sha256"], evaluation=test, expert=provenance,
               event_state_clock="0 is reset, k is the state after action k-1",
               thresholds_m=dict(approach=APPROACH_M, lift_proxy=LIFT_M, nail_advancement=ADVANCE_M),
               success_source="environment info.success", expected_order=EVENTS, same_state_ties_allowed=True))
    models = [(method, seed, stage) for stage in range(5) for method in (METHODS if stage else ("shared",))
              for seed in seeds]
    records = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {}
        for method, seed, stage in models:
            key = (method, seed, stage)
            path = checkpoint(source_dir, method, seed, stage)
            target = output / "traces" / method / f"seed-{seed}" / f"stage-{stage}.npz"
            jobs[pool.submit(collect, path, target, tasks, key, protocol["environments"][TASK], test["seed"], expert)] = key
        for future in as_completed(jobs):
            key = jobs[future]
            records[key] = future.result()
            print(f"Trace {key[0]} stage {key[2]} seed {key[1]} | original success verified", flush=True)
    write_json(output / "rollout-verification.json", [dict((k, v) for k, v in record.items() if k != "times")
                                                     for _, record in sorted(records.items())])
    rates, failures, errors = summarize(output, records, seeds, expert)
    from phase_forgetting_plots import plot_all

    plot_all(output, records, seeds, expert, rates, failures, errors)
    print(output, flush=True)


if __name__ == "__main__":
    main()
