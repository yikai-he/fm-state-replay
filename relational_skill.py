"""Read-only relational skill analysis for Sawyer Hammer expert, policy and FM state samples."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch
import yaml

from artifacts import PROJECT, file_hash, read_verified, run_path, write_json
from continual_weighted_replay import checkpoint
from data import CONTRACT, HORIZON, SINGLE_FRAME_TEMPORAL, project_frames, read_current_task, reconstruct_observations
from evaluate import rollout_task
from flow_matching import FlowMatching
from hammer_perturbations import ARCHIVE_ATOL, rollout
from phase_forgetting import (METHODS, capture_state, check_parity, complete_trace, event_times, ordered_events,
                              trace_arrays)
from policy import GeneralPolicy
from trajectory_importance import TASK

PHASES = ("approach", "lift_proxy", "tool_use", "maintenance")
FEATURES = ("ee_to_hammer_x_m", "ee_to_hammer_y_m", "ee_to_hammer_z_m", "head_to_nail_x_m", "head_to_nail_y_m",
            "head_to_nail_z_m", "hammer_height_m", "nail_progress_m", "gripper_opening",
            "ee_hammer_motion_m_per_step", "head_nail_motion_m_per_step")
STATIC = 9
UNKNOWN = len(PHASES)
KNOTS = 20
DRAWS = 16
NOISE_SEED = 71000
SCALE_FLOOR = np.array([0.010] * 8 + [0.05, 0.002, 0.002])


def relational_features(observations, *, temporal=False):
    obs = np.asarray(observations, dtype=np.float64)
    if obs.ndim < (2 if temporal else 1) or obs.shape[-1] != 39 or not np.isfinite(obs[..., :18]).all():
        raise ValueError("Expected native Hammer observations with the current 18 channels")
    ee, hammer, nail = obs[..., :3], obs[..., 4:7], obs[..., 11:14]
    q = obs[..., 7:11]
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if (norm < 1e-6).any() or not np.isfinite(obs[..., -3:]).all():
        raise ValueError("Expected a valid Hammer body rotation and world goal")
    w, x, y, z = np.moveaxis(q / norm, -1, 0)
    body_x = np.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), axis=-1)
    head = hammer + 0.16 * body_x  # MuJoCo HammerHead geom center in the Hammer body's local frame.
    # In the fixed Hammer scene, reset nail Y is goal Y minus 0.10 m.
    travel = nail[..., 1:2] - (obs[..., 37:38] - 0.10)
    values = np.concatenate((hammer - ee, nail - head, hammer[..., 2:3], travel, obs[..., 3:4]), axis=-1)
    if temporal:
        motion = np.diff(values[..., :6], axis=-2, prepend=values[..., :1, :6])
        values = np.concatenate((values, np.linalg.norm(motion[..., :3], axis=-1, keepdims=True),
                                 np.linalg.norm(motion[..., 3:], axis=-1, keepdims=True)), axis=-1)
    return values


def phase_windows(times, success_flags):
    """Keep raw events, ordered milestone chains, and positive-duration windows distinct."""
    observed, prefix, anomaly = ordered_events(times)
    horizon = success_flags.shape[1]
    maintained = observed[:, 3] & np.all(success_flags | (np.arange(horizon) < times[:, 3:4] - 1), axis=1)
    complete = np.column_stack((observed[:, :2], observed[:, 3], maintained))
    ordered = np.column_stack((prefix[:, :2], prefix[:, 3], prefix[:, 3] & maintained))
    start = np.column_stack((np.zeros(len(times), dtype=int), times[:, 0], times[:, 1], times[:, 3]))
    stop = np.column_stack((times[:, 0], times[:, 1], times[:, 3], np.full(len(times), horizon)))
    duration = stop - start
    at_risk = np.column_stack((np.ones(len(times), dtype=bool), ordered[:, :-1]))
    status = np.where(at_risk, "unfinished", "missing_or_unordered_start").astype("<U28")
    status[complete & ~ordered] = "out_of_order"
    status[ordered] = "complete"
    status[ordered & (duration <= 0)] = "zero_duration"
    valid = ordered & (duration > 0)
    return dict(start=start, stop=stop, duration=np.where(ordered, duration, -1), valid=valid, status=status,
                complete=complete, ordered=ordered, at_risk=at_risk, event_anomaly=anomaly)


def align(features, windows, knots=KNOTS):
    aligned = np.full((len(features), windows["valid"].shape[1], knots, features.shape[-1]), np.nan)
    target = np.linspace(0, 1, knots)
    for i, phase in zip(*np.nonzero(windows["valid"]), strict=True):
        start, stop = windows["start"][i, phase], windows["stop"][i, phase]
        seq = features[i, start:stop + 1]
        source = np.linspace(0, 1, len(seq))
        aligned[i, phase] = np.stack([np.interp(target, source, channel) for channel in seq.T], axis=-1)
    return aligned


def fit_reference(curves):
    valid = np.isfinite(curves).all(axis=(2, 3))
    if (valid.sum(axis=0) < 2).any():
        raise ValueError("Each phase reference requires multiple complete expert episodes")
    return np.nanmean(curves, axis=0), np.nanstd(curves, axis=0, ddof=1)


def deviation(curves, mean, sd):
    squared = (curves - mean) ** 2 / (sd ** 2 + SCALE_FLOOR ** 2)
    band = np.where(np.isfinite(squared).all(axis=(-2, -1)), np.mean(squared <= 4, axis=(-2, -1)), np.nan)
    return np.sqrt(squared.mean(axis=(-2, -1))), np.sqrt(squared.mean(axis=-2)), band


def nearest_phase(rows, mean, scale):
    delta = (rows[:, None, None, :STATIC] - mean[None, ..., :STATIC]) / scale
    distance = np.sqrt(np.square(delta).mean(axis=-1)).min(axis=-1)
    rank = np.argsort(distance, axis=-1)[:, :2]
    best, second = np.take_along_axis(distance, rank, axis=-1).T
    return rank[:, 0], best, second


def scale_from_reference(sd):
    return np.sqrt((sd[..., :STATIC] ** 2).mean(axis=(0, 1)) + SCALE_FLOOR[:STATIC] ** 2)


def class_limits(curves):
    """Calibrate rejection using leave-one-expert-trajectory-out distances to its true phase."""
    scores = [[] for _ in range(curves.shape[1])]
    for i in range(len(curves)):
        mean, sd = fit_reference(np.delete(curves, i, axis=0))
        scale = scale_from_reference(sd)
        for phase in range(curves.shape[1]):
            rows = curves[i, phase, :, :STATIC]
            if np.isfinite(rows).all():
                delta = (rows[:, None] - mean[phase, :, :STATIC]) / scale
                scores[phase].extend(np.sqrt(np.square(delta).mean(axis=-1)).min(axis=-1))
    return np.array([np.quantile(s, 0.95) for s in scores])


def classify(rows, mean, sd, limits):
    scale = scale_from_reference(sd)
    labels, best, second = nearest_phase(rows, mean, scale)
    accepted = (best <= limits[labels]) & (second > 1.10 * best)
    # Cross-sectional residual uses the nearest point of the accepted phase, independent of time labels.
    delta = ((rows[:, None, :STATIC] - mean[labels, :, :STATIC])
             / np.sqrt(sd[labels, :, :STATIC] ** 2 + SCALE_FLOOR[:STATIC] ** 2))
    squared = np.square(delta)
    rms = squared.mean(axis=-1)
    residual = np.sqrt(squared[np.arange(len(rows)), rms.argmin(axis=1)])
    residual[~accepted] = np.nan
    return np.where(accepted, labels, UNKNOWN), np.sqrt(np.square(residual).mean(axis=-1)), residual


def expert_traces(policy_run, phase_source):
    import metaworld
    from metaworld.envs.sawyer_hammer_v3 import SawyerHammerEnvV3

    root = (PROJECT / yaml.safe_load((PROJECT / "config.yaml").read_text())["data_root"]).resolve()
    manifest = json.loads(read_verified(policy_run["data_manifest"], policy_run["data_manifest_sha256"]))
    entry = manifest["tasks"][TASK]
    obs, actions, (train, held), _ = read_current_task(root, TASK, entry)
    source = json.loads(read_verified(root / entry["report"], entry["report_sha256"]))["sources"][TASK]
    if (set(train) & set(held) or source["trajectory_count"] != 30 or len(train) != 24 or len(held) != 6
            or entry["sha256"] != phase_source["expert"]["archive_sha256"]
            or held != phase_source["expert"]["held_out_ids"]):
        raise ValueError("Expert reference and validation data differ from the original split")
    trace = trace_arrays(len(obs))
    for i, (states, commands) in enumerate(zip(obs.numpy(), actions.numpy(), strict=True)):
        record = source["collection_configurations"][i]
        item = metaworld._encode_task(TASK, dict(rand_vec=states[0, 4:7].astype(np.float64),
                                                env_cls=SawyerHammerEnvV3, partially_observable=False))
        tape = iter(commands)
        rollout(SawyerHammerEnvV3, item, record["reset_seed"], lambda obs, deterministic: (next(tape), None),
                trace=lambda env, t, s, a, r, info: capture_state(trace, env, i, t, s, a, r, info))
    trace = complete_trace(trace)
    error = float(np.max(np.abs(trace["observations"][:, :-1] - obs.numpy())))
    if error > ARCHIVE_ATOL or not np.array_equal(trace["success_flags"].any(axis=1), source["episode_successes"]):
        raise ValueError("Archived expert playback did not match")
    times = event_times(trace)
    if not np.array_equal(times[held], phase_source["expert"]["first_event_state"]):
        raise ValueError("Expert validation event labels differ from the earlier phase analysis")
    return trace, train, held, dict(archive_sha256=entry["sha256"], archive=str(root / entry["archive"]),
                                    replay_observation_max_error=error, train_ids=train, held_out_ids=held)


def run_record(key, trace, hashes):
    features = relational_features(trace["observations"], temporal=True)
    if not np.allclose(features[:, 0, 7], 0, atol=1e-6):
        raise ValueError("Hammer reset nail offset differs from the fixed scene geometry")
    times = event_times(trace)
    windows = phase_windows(times, trace["success_flags"])
    return dict(key=key, hashes=np.asarray(hashes), features=features.astype(np.float32), times=times, windows=windows,
                success=trace["success_flags"].any(axis=1), final_success=trace["success_flags"][:, -1])


def cached_behavior(directory, policy_run):
    records = []
    report = json.loads((directory / "rollout-verification.json").read_text())
    cases = {(r["method"], r["seed"], r["stage"]): r for r in report}
    expected = {(m, seed, stage) for m in METHODS for seed in range(3) for stage in range(1, 5)}
    expected |= {("shared", seed, 0) for seed in range(3)}
    if set(cases) != expected or len(report) != len(expected):
        raise ValueError("Expected all 51 checkpoint trace records")
    for key, row in sorted(cases.items()):
        path = checkpoint(policy_run, *key)
        original = json.loads(path.with_name("evaluation.json").read_text())["results"][TASK]
        with np.load(directory / row["path"], allow_pickle=False) as t:
            if (file_hash(path) != row["policy_sha256"] or not np.array_equal(t["configuration_sha256"], original["ordered_task_hashes"])
                    or not np.array_equal(t["success_flags"].any(axis=1), [r["episode_success"] for r in original["per_episode"]])
                    or not np.array_equal(t["success_flags"][:, -1], [r["final_step_success"] for r in original["per_episode"]])
                    or not np.allclose(t["rewards"].sum(axis=1), [r["episode_return"] for r in original["per_episode"]],
                                       atol=1e-8, rtol=0)):
                raise ValueError(f"Cached Hammer rollouts differ from checkpoint or benchmark for {key}")
            record = run_record(key, t, t["configuration_sha256"])
            if not np.array_equal(record["times"], t["first_event_state"]):
                raise ValueError(f"Cached phase events differ for {key}")
        records.append(record)
    return records


def sample_checkpoint(run, cfg, stage, protocol):
    torch.set_num_threads(1)
    stage_dir = run / f"stage_{stage}_{cfg['tasks'][stage]}"
    report = json.loads((stage_dir / "report.json").read_text())
    source = json.loads((run / "evaluation" / f"stage-{stage}.json").read_text())
    generator_path, policy_path = (stage_dir / f"{name}.pt" for name in ("generator", "policy"))
    if (file_hash(generator_path) != report["generator_sha256"] or file_hash(policy_path) != report["policy_sha256"]
            or source["policy_sha256"] != report["policy_sha256"]
            or source["protocol_sha256"] != cfg["evaluation_protocol_sha256"]):
        raise ValueError(f"FM stage {stage} checkpoints or evaluation differ from provenance")
    generator, state_norm, goal_norm, metadata = FlowMatching.load(generator_path, expected_state_representation=cfg["state_representation"])
    if metadata["stage"] != stage or metadata["task_order"] != cfg["tasks"] or metadata["data_contract"] != CONTRACT:
        raise ValueError("Mismatched FM stage or task order")
    goals = torch.tensor(metadata["training_conditions"][TASK]["goals"], dtype=torch.float32)
    if not torch.all(goals == goals[:1]):
        raise ValueError("Expected a single fixed Hammer goal for matched state sampling")
    timesteps = torch.arange(HORIZON).repeat_interleave(DRAWS)
    goals = goals[:1].repeat(len(timesteps), 1)
    encoded = generator.sample(timesteps, torch.zeros_like(timesteps), goal_norm.normalize(goals),
                               seed=NOISE_SEED, batch_size=1600)
    decoded = state_norm.denormalize(encoded)
    if generator.state_representation == SINGLE_FRAME_TEMPORAL:
        project_frames(decoded, TASK)
        observations = torch.cat((decoded, decoded, goals), dim=-1)
    else:
        observations = reconstruct_observations(decoded, goals, timesteps, TASK,
                                                state_representation=generator.state_representation)
    # Rows are independently sampled. No relative-motion or chronological event feature is computed here.
    features = relational_features(observations.numpy()).astype(np.float32)
    policy, metadata = GeneralPolicy.load(policy_path, expected_policy_type="deterministic")
    if metadata["stage"] != stage or policy.task_order != tuple(cfg["tasks"]):
        raise ValueError(f"Unexpected FM-run policy at stage {stage}")
    old = source["results"][TASK]
    test = protocol["evaluation"]
    trace = trace_arrays(test["episodes"])
    measured = rollout_task(policy, TASK, 0, protocol["environments"][TASK], test["seed"], test["episodes"],
                            trace=partial(capture_state, trace))
    error = check_parity(measured, old)
    record = run_record(("fm-policy", cfg["seed"], stage), complete_trace(trace), old["ordered_task_hashes"])
    return record, features, timesteps.numpy(), dict(stage=stage, goal=goals[0].tolist(),
                generator_sha256=report["generator_sha256"], policy_sha256=report["policy_sha256"],
                matched_return_max_error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Fresh output directory name")
    parser.add_argument("--phase-run", default="hammer-phase-forgetting")
    parser.add_argument("--fm-run", default="cw5-relative-30-seed0")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(1)
    output = run_path(args.run)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    source_dir = run_path(args.phase_run)
    source = json.loads((source_dir / "protocol.json").read_text())
    policy_dir = run_path("cw5-weighted-episodic")
    if Path(source["source_run"]).resolve() != policy_dir.resolve():
        raise ValueError("Expected the archived cw5-weighted-episodic rollout source")
    policy_run = json.loads((policy_dir / "protocol.json").read_text())
    fm_run = run_path(args.fm_run)
    fm_cfg = json.loads((fm_run / "config.json").read_text())
    config = yaml.safe_load((PROJECT / "config.yaml").read_text())
    protocol = json.loads(read_verified(PROJECT / config["evaluation_protocol"], policy_run["environment_protocol_sha256"]))
    if (fm_cfg["evaluation_protocol_sha256"] != policy_run["environment_protocol_sha256"]
            or fm_cfg["dataset_manifest_sha256"] != policy_run["data_manifest_sha256"]
            or fm_cfg["tasks"] != policy_run["tasks"] or fm_cfg["stages"] != 5):
        raise ValueError("FM and episodic runs require matching data, tasks and evaluation protocol")
    output.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(sample_checkpoint, fm_run, fm_cfg, stage, protocol) for stage in range(5)]
        expert, train, held, provenance = expert_traces(policy_run, source)
        features = relational_features(expert["observations"], temporal=True)
        if not np.allclose(features[:, 0, 7], 0, atol=1e-6):
            raise ValueError("Expert reset nail geometry differs")
        times = event_times(expert)
        windows = phase_windows(times, expert["success_flags"])
        curves = align(features, windows)
        mean, sd = fit_reference(curves[train])
        limits = class_limits(curves[train])
        behavior = cached_behavior(source_dir, policy_dir)
        for stage, job in enumerate(jobs):
            record, gen_rows, gen_steps, metadata = job.result()
            behavior.append(record)
            if stage == 0:
                generated_goal = metadata["goal"]
            elif metadata["goal"] != generated_goal:
                raise ValueError("FM stages use different physical sampling goals")
            write_json(output / f"fm-stage-{stage}.json", metadata)
            np.savez_compressed(output / f"generated-states-{stage}.npz", features=gen_rows, conditioning_timestep=gen_steps)
            print(f"Verified FM stage {stage} policy and sampled {len(gen_rows)} independent states", flush=True)
    np.savez_compressed(output / "expert-reference.npz", features=features, curves=curves, mean=mean, sd=sd,
                        train_ids=train, validation_ids=held, times=times, limits=limits,
                        feature_names=FEATURES, phase_names=PHASES, scale_floor=SCALE_FLOOR, **windows)
    np.savez_compressed(output / "policy-relations.npz", method=[r["key"][0] for r in behavior],
                        seed=[r["key"][1] for r in behavior], stage=[r["key"][2] for r in behavior],
                        features=np.stack([r["features"] for r in behavior]), first_event_state=np.stack([r["times"] for r in behavior]),
                        configuration_sha256=np.stack([r["hashes"] for r in behavior]), feature_names=FEATURES,
                        success=np.stack([r["success"] for r in behavior]), final_success=np.stack([r["final_success"] for r in behavior]),
                        **{k: np.stack([r["windows"][k] for r in behavior]) for k in windows})
    write_json(output / "provenance.json", dict(expert=provenance, phase_run=str(source_dir), episodic_run=str(policy_dir),
        fm_run=str(fm_run), fm_representation=fm_cfg["state_representation"], fm_seed=fm_cfg["seed"],
        benchmark_protocol_sha256=policy_run["environment_protocol_sha256"], state_draws_per_timestep=DRAWS,
        common_fm_noise_seed=NOISE_SEED, knots=KNOTS, independent_generated_rows=True))
    from relational_skill_report import report

    report(output, source_dir, PHASES, FEATURES)
    print(output, flush=True)


if __name__ == "__main__":
    main()
