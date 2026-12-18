import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from artifacts import PROJECT, file_hash
from data import (
    GOAL_RELATIVE_MIXED_RESIDUAL, HORIZON, MIXED_RESIDUAL, SINGLE_FRAME_TEMPORAL, Normalizer, encode_observations,
    encode_state_pairs, read_current_task, reconstruct_observations, replay_allocation, replay_split,
)
from evaluate import success_matrix
from flow_matching import FlowMatching, fit_flow_matching
from policy import BOUNDARY, BalancedReplaySampler, GeneralPolicy, StochasticGeneralPolicy, censored_action_nll, relabel_actions
import train


TASKS = ["hammer-v3", "push-wall-v3"]


def make_archive(root, task, *, invalid_action=False, lost_success=False):
    current = np.zeros((3, HORIZON, 18), dtype=np.float32)
    current[..., 0] = np.arange(HORIZON, dtype=np.float32) * 0.001
    current[..., 1] = np.arange(3, dtype=np.float32)[:, None] * 0.05
    current[..., 3] = 0.25
    current[..., 10] = 1
    if task == "hammer-v3":
        current[..., 17] = 1
    history = np.concatenate((current[:, :1], current[:, :-1]), axis=1)
    goals = np.broadcast_to(np.arange(3, dtype=np.float32)[:, None, None] * 0.1, (3, HORIZON, 3))
    observations = np.concatenate((current, history, goals), axis=-1)
    actions = np.full((3, HORIZON, 4), 0.2, dtype=np.float32)
    if invalid_action:
        actions[0, 0, 0] = 1.01
    archive = root / f"{task}.npz"
    success = np.ones((3, HORIZON), bool)
    success[0, -1] = not lost_success
    np.savez(archive, task=task, observations=observations, actions=actions,
             success=success, episode_success=success.any(1), final_step_success=success[:, -1],
             first_success_timestep=success.argmax(1), config_ids=[f"{task}-{i}" for i in range(3)])
    report = root / f"{task}.json"
    packed = np.concatenate((observations, actions), axis=-1)
    source = dict(
        kind="sac_expert", deterministic=True, **json.loads((PROJECT / "experts.json").read_text())[task],
        trajectory_sha256=[hashlib.sha256(episode.tobytes()).hexdigest() for episode in packed],
        collection_configurations=[
            dict(reset_seed=i, task_data_sha256=f"{task}-{i}", split="train" if i < 2 else "validation")
            for i in range(3)
        ],
    )
    report.write_text(json.dumps(dict(task=task, sources={task: source},
                                     splits={task: dict(train_ids=[1, 0], validation_ids=[2])})))
    return dict(archive=archive.name, sha256=file_hash(archive), report=report.name, report_sha256=file_hash(report))


class FMReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        outputs = PROJECT / "outputs"
        outputs.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="test-", dir=outputs)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_balanced_replay_preserves_epoch_and_tail(self):
        ids = torch.arange(5).repeat_interleave(torch.tensor([1200] * 4 + [32000]))
        sampler = BalancedReplaySampler(ids, 4, 17)
        rows = list(sampler)
        self.assertEqual(rows, list(BalancedReplaySampler(ids, 4, 17)))
        self.assertNotEqual(rows, list(sampler))
        self.assertEqual(len(rows), len(ids))
        batches = ids[rows].split(256)
        self.assertEqual((len(batches), len(batches[-1])), (144, 192))
        for batch in batches:
            self.assertEqual((batch == 4).sum().item(), len(batch) // 2)
        self.assertEqual(len(set(rows[::2])), 18400)
        self.assertEqual(len(set(rows[1::2])), 4800)

    def test_dataset_shape_split_and_action_bounds(self):
        entry = make_archive(self.root, TASKS[0])
        observations, actions, split, bank = read_current_task(self.root, TASKS[0], entry)
        self.assertEqual(observations.shape, (3, 200, 39))
        self.assertEqual(actions.shape, (3, 200, 4))
        self.assertEqual(split, ([1, 0], [2]))
        self.assertEqual(bank["config_ids"], ["hammer-v3-1", "hammer-v3-0"])
        torch.testing.assert_close(torch.tensor(bank["goals"]), observations[[1, 0], 0, 36:])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            read_current_task(self.root, TASKS[0], {**entry, "sha256": "wrong"})
        entry = make_archive(self.root, TASKS[0], lost_success=True)
        with self.assertRaisesRegex(ValueError, "final-step"):
            read_current_task(self.root, TASKS[0], entry)
        entry = make_archive(self.root, TASKS[0], invalid_action=True)
        with self.assertRaisesRegex(ValueError, "outside"):
            read_current_task(self.root, TASKS[0], entry)

    def test_normalization_and_reconstruction(self):
        states = torch.ones(3, 36)
        states[:, :3] = 2
        states[:, 3] = -1
        states[:, 21] = 2
        states[:, 18:21] = 0.5
        states[:, 29:32] = 0.5
        encoded = encode_state_pairs(states)
        torch.testing.assert_close(encoded[:, 18:21], torch.full((3, 3), 1.5))
        torch.testing.assert_close(encoded[:, 25:29], states[:, 25:29])
        normalizer = Normalizer.fit(encoded[:2])
        torch.testing.assert_close(normalizer.scale, torch.full((36,), 0.001))
        normalized = normalizer.normalize(encoded)
        torch.testing.assert_close(normalizer.denormalize(normalized), encoded)
        goals, steps = torch.randn(3, 3), torch.tensor([0, 1, 199])
        for task, padding in (("hammer-v3", 18), ("push-wall-v3", 11), ("stick-pull-v3", 14)):
            observations = reconstruct_observations(encoded, goals, steps, task)
            torch.testing.assert_close(observations[0, :18], observations[0, 18:36])
            torch.testing.assert_close(observations[1:, 18:21], states[1:, 18:21])
            torch.testing.assert_close(observations[:, 36:], goals)
            frames = observations[:, :36].reshape(3, 2, 18)
            torch.testing.assert_close(torch.linalg.vector_norm(frames[..., 7:11], dim=-1), torch.ones(3, 2))
            self.assertTrue((frames[..., padding:] == 0).all())
            self.assertTrue((frames[..., 3] >= 0).all() and (frames[..., 3] <= 1).all())
            if task == "stick-pull-v3":
                torch.testing.assert_close(observations[1:, 29:32], states[1:, 29:32])
        encoded[:, 7:11] = 0
        with self.assertRaisesRegex(FloatingPointError, "quaternion"):
            reconstruct_observations(encoded, goals, steps, "hammer-v3")

    def test_goal_relative_round_trip_and_translation_invariance(self):
        tasks = ["hammer-v3", "push-wall-v3", "faucet-close-v3", "push-back-v3", "stick-pull-v3"]
        task_ids = torch.arange(len(tasks)).repeat(2)
        steps = torch.tensor([0] * len(tasks) + [1, 25, 50, 100, 199])
        rng = torch.Generator().manual_seed(11)
        frames = torch.rand(len(steps), 2, 18, generator=rng)
        goals = torch.rand(len(steps), 3, generator=rng)
        frames[:, 0, 7:11] = torch.tensor([0., 0., 0., 1.])
        frames[:, 1, 7:11] = torch.tensor([-1., 0., 0., 0.])
        frames[..., 14:18] = torch.tensor([0., 1., 0., 0.])
        frames[task_ids == 0, 0, 11:14] = 0
        frames[task_ids == 4, 0, 11:14] = goals[task_ids == 4]
        for task_id, padding in enumerate((18, 11, 11, 11, 14)):
            frames[task_ids == task_id, :, padding:] = 0
        frames[steps == 0, 1] = frames[steps == 0, 0]
        observations = torch.cat((frames.flatten(1), goals), dim=1)
        absolute = encode_state_pairs(observations[:, :36])
        torch.testing.assert_close(
            encode_observations(observations, task_ids, tasks, state_representation=MIXED_RESIDUAL),
            absolute, rtol=0, atol=0,
        )
        kwargs = dict(state_representation=GOAL_RELATIVE_MIXED_RESIDUAL)
        relative = encode_observations(observations, task_ids, tasks, **kwargs)
        self.assertEqual(relative.shape, (len(steps), 36))
        torch.testing.assert_close(relative[:, 18:], absolute[:, 18:], rtol=0, atol=0)
        for indices in (slice(3, 4), slice(7, 11), slice(14, 18)):
            torch.testing.assert_close(relative[:, indices], absolute[:, indices], rtol=0, atol=0)

        translated = frames.clone()
        shift = torch.tensor([-0.5, 0.25, 1.25])
        for task_id, task in enumerate(tasks):
            rows = task_ids == task_id
            for position in (slice(0, 3), slice(4, 7)):
                torch.testing.assert_close(relative[rows, position], frames[rows, 0, position] - goals[rows])
                translated[rows, :, position] += shift
            if task in ("hammer-v3", "stick-pull-v3"):
                torch.testing.assert_close(relative[rows, 11:14], frames[rows, 0, 11:14] - goals[rows])
                translated[rows, :, 11:14] += shift
            else:
                self.assertEqual(relative[rows, 11:18].count_nonzero().item(), 0)
            samples = relative[rows].clone()
            samples[steps[rows] == 0, 18] += 0.25
            reconstructed = reconstruct_observations(samples, goals[rows], steps[rows], task, **kwargs)
            self.assertEqual(reconstructed.shape, (int(rows.sum()), 39))
            torch.testing.assert_close(reconstructed, observations[rows], atol=2e-7, rtol=0)

        shifted_observations = torch.cat((translated.flatten(1), goals + shift), dim=1)
        torch.testing.assert_close(encode_observations(shifted_observations, task_ids, tasks, **kwargs),
                                   relative, atol=2e-7, rtol=0)

    def test_checkpoint_representation_compatibility(self):
        goals = Normalizer.fit(torch.zeros(2, 3))
        metadata = dict(task_order=TASKS, stage=0, training_conditions={
            TASKS[0]: dict(goals=[[0., 0., 0.]], config_ids=["config"]),
        })
        for representation, other in ((MIXED_RESIDUAL, GOAL_RELATIVE_MIXED_RESIDUAL),
                                      (GOAL_RELATIVE_MIXED_RESIDUAL, MIXED_RESIDUAL),
                                      (SINGLE_FRAME_TEMPORAL, MIXED_RESIDUAL)):
            path = self.root / f"{representation}.pt"
            model = FlowMatching(2, state_representation=representation)
            width = 18 if representation == SINGLE_FRAME_TEMPORAL else 36
            states = Normalizer.fit(torch.zeros(2, width))
            model.save(path, states, goals, metadata)
            restored, _, _, _ = FlowMatching.load(path, expected_state_representation=representation)
            self.assertEqual(restored.state_representation, representation)
            self.assertEqual(restored.generated_dim, width)
            with self.assertRaisesRegex(ValueError, "expected"):
                FlowMatching.load(path, expected_state_representation=other)

            old_path = self.root / f"{representation}_without_tag.pt"
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(payload.pop("generated_dim"), width)
            torch.save(payload, old_path)
            if representation == SINGLE_FRAME_TEMPORAL:
                with self.assertRaisesRegex(ValueError, "generated_dim"):
                    FlowMatching.load(old_path)
                payload["generated_dim"] = 18
                payload["state_mean"] = torch.zeros(36)
                torch.save(payload, old_path)
                with self.assertRaisesRegex(ValueError, "normalization"):
                    FlowMatching.load(old_path)
                continue
            self.assertEqual(FlowMatching.load(old_path)[0].generated_dim, 36)
            self.assertEqual(payload.pop("state_representation"), representation)
            torch.save(payload, old_path)
            if representation == MIXED_RESIDUAL:
                self.assertEqual(FlowMatching.load(old_path)[0].state_representation, MIXED_RESIDUAL)
            else:
                with self.assertRaisesRegex(ValueError, "disagrees with its kind"):
                    FlowMatching.load(old_path)

    def test_presets_differ_only_in_representation(self):
        absolute = train.load_config(PROJECT / "config.yaml")
        relative = train.load_config(PROJECT / "config.goal-relative.yaml")
        single = train.load_config(PROJECT / "config.single-frame.yaml")
        self.assertEqual(absolute.pop("state_representation"), MIXED_RESIDUAL)
        self.assertEqual(relative.pop("state_representation"), GOAL_RELATIVE_MIXED_RESIDUAL)
        self.assertEqual(single.pop("state_representation"), SINGLE_FRAME_TEMPORAL)
        self.assertEqual(absolute, relative)
        self.assertEqual(absolute, single)
        settings = yaml.safe_load((PROJECT / "config.yaml").read_text())
        path = self.root / "invalid.yaml"
        path.write_text(yaml.safe_dump(dict(**settings, state_representation="relative")))
        with self.assertRaisesRegex(ValueError, "Unknown state_representation"):
            train.load_config(path)

    def test_flow_fit_sampling_and_conditions(self):
        torch.manual_seed(7)
        model = FlowMatching(2, integration_steps=3, state_representation=GOAL_RELATIVE_MIXED_RESIDUAL)
        states = torch.randn(8, 36)
        steps, ids, goals = torch.arange(8), torch.arange(8) % 2, torch.randn(8, 3)
        split = states, steps, ids, goals
        report = fit_flow_matching(model, split, split, epochs=2, batch_size=4, learning_rate=0.001, seed=3)
        self.assertEqual(report["actual_gradient_updates"], 4)
        self.assertEqual(report["validation_loss"], min(row["validation_loss"] for row in report["history"]))
        call_conditions = []

        def capture(_, args):
            call_conditions.append((args[1].clone(), *(x.clone() for x in args[2:])))

        with model.velocity_model.register_forward_pre_hook(capture):
            samples = model.sample(steps, ids, goals, seed=6, batch_size=4)
        self.assertEqual(samples.shape, (8, 36))
        self.assertEqual(len(call_conditions), 6)
        for i, (clock, *conditions) in enumerate(call_conditions):
            torch.testing.assert_close(clock, torch.full((4,), i % 3 / 3))
            batch = slice(i // 3 * 4, i // 3 * 4 + 4)
            for received, expected in zip(conditions, (steps, ids, goals)):
                torch.testing.assert_close(received, expected[batch])
        torch.testing.assert_close(samples, model.sample(steps, ids, goals, seed=6, batch_size=4))
        for altered in ((steps + 1, ids, goals), (steps, 1 - ids, goals), (steps, ids, goals + 1)):
            self.assertFalse(torch.allclose(samples, model.sample(*altered, seed=6, batch_size=4)))
        with self.assertRaisesRegex(ValueError, "task ID"):
            model.sample(steps, ids + 2, goals, seed=6, batch_size=4)

    def test_single_frame_sampling_and_history(self):
        steps = torch.arange(HORIZON).repeat(2)
        goals = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]).repeat_interleave(HORIZON, dim=0)
        mode = dict(state_representation=SINGLE_FRAME_TEMPORAL)
        fm = FlowMatching(2, integration_steps=2, **mode)
        sample = fm.sample(steps, torch.zeros_like(steps), goals, seed=12, batch_size=128)
        self.assertEqual(sample.shape, (2 * HORIZON, 18))
        sample[::2, 3] = 2
        sample[1::2, 3] = -1
        sample[0, 7:11] = torch.tensor([-2., 0., 0., 0.])
        for task, padding in (("hammer-v3", 18), ("push-wall-v3", 11), ("stick-pull-v3", 14)):
            observations = reconstruct_observations(sample, goals, steps, task, **mode)
            self.assertEqual(observations.shape, (2 * HORIZON, 39))
            self.assertTrue(torch.equal(observations[:, 36:], goals))
            groups = observations.reshape(2, HORIZON, 39)
            self.assertTrue(torch.equal(groups[:, 0, :18], groups[:, 0, 18:36]))
            self.assertTrue(torch.equal(groups[:, :-1, :18], groups[:, 1:, 18:36]))
            self.assertFalse(torch.equal(groups[0, -1, :18], groups[1, 0, 18:36]))
            self.assertEqual(observations[:, padding:18].count_nonzero().item(), 0)
            self.assertTrue(torch.equal(observations[::2, 3], torch.ones(HORIZON)))
            self.assertTrue(torch.equal(observations[1::2, 3], torch.zeros(HORIZON)))
            self.assertTrue(torch.equal(observations[0, 7:11], torch.tensor([-1., 0., 0., 0.])))
            torch.testing.assert_close(observations[:, 7:11].norm(dim=1), torch.ones(2 * HORIZON))
            if task == "hammer-v3":
                torch.testing.assert_close(observations[:, 14:18].norm(dim=1), torch.ones(2 * HORIZON))
        with self.assertRaisesRegex(ValueError, "timestep order"):
            reconstruct_observations(sample, goals, steps.roll(1), "hammer-v3", **mode)
        invalid_goals = goals.clone()
        invalid_goals[1] = invalid_goals[-1]
        with self.assertRaisesRegex(ValueError, "constant physical goal"):
            reconstruct_observations(sample, invalid_goals, steps, "hammer-v3", **mode)
        with self.assertRaisesRegex(ValueError, "18D"):
            reconstruct_observations(torch.zeros(len(steps), 36), goals, steps, "hammer-v3", **mode)

    def test_frozen_policy_action_relabeling(self):
        policy = GeneralPolicy(TASKS)
        with torch.no_grad():
            for i, head in enumerate(policy.mean_heads):
                head.weight.zero_()
                head.bias.fill_(0.5 if i else -0.5)
        observations, ids = torch.zeros(4, 39), torch.tensor([1, 0, 1, 0])
        with self.assertRaisesRegex(ValueError, "frozen"):
            relabel_actions(policy, observations, ids)
        policy.eval().requires_grad_(False)
        labels = relabel_actions(policy, observations, ids)
        self.assertFalse(labels.requires_grad)
        self.assertEqual(labels.shape, (4, 4))
        self.assertTrue((labels[::2] > 0).all() and (labels[1::2] < 0).all())
        before = labels.clone()
        with torch.no_grad():
            policy.mean_heads[0].bias.zero_()
        torch.testing.assert_close(labels, before)

    def test_gaussian_policy_initialization_and_checkpoint_compatibility(self):
        torch.manual_seed(0)
        reference = GeneralPolicy(TASKS)
        flow = FlowMatching(len(TASKS), 10)
        torch.manual_seed(0)
        stochastic = StochasticGeneralPolicy(TASKS)
        other_flow = FlowMatching(len(TASKS), 10)
        observations, ids = torch.randn(4, 39), torch.tensor([1, 0, 1, 0])
        for key, tensor in reference.state_dict().items():
            self.assertTrue(tensor.equal(stochastic.state_dict()[key]), key)
        for key, tensor in flow.state_dict().items():
            self.assertTrue(tensor.equal(other_flow.state_dict()[key]), key)
        self.assertTrue(reference(observations, ids).equal(stochastic(observations, ids)))
        for model in (reference, stochastic):
            path = self.root / f"{model.policy_type}.pt"
            model.save(path, {"stage": 0})
            loaded, metadata = GeneralPolicy.load(path, expected_policy_type=model.policy_type)
            self.assertEqual(metadata["stage"], 0)
            self.assertTrue(loaded(observations, ids).equal(model(observations, ids)))
            for key, tensor in model.state_dict().items():
                self.assertTrue(tensor.equal(loaded.state_dict()[key]), key)
            other_type = stochastic.policy_type if model is reference else reference.policy_type
            with self.assertRaisesRegex(ValueError, "Expected"):
                GeneralPolicy.load(path, expected_policy_type=other_type)

    def test_gaussian_task_routing_std_clamp_and_inference(self):
        policy = StochasticGeneralPolicy(TASKS)
        obs, ids = torch.zeros(4, 39), torch.tensor([1, 0, 1, 0])
        with torch.no_grad():
            for index in range(len(TASKS)):
                policy.mean_heads[index].weight.zero_()
                policy.mean_heads[index].bias.fill_(0.5 if index else -0.5)
        mean, log_std = policy.distribution(obs, ids)
        self.assertEqual((mean.shape, log_std.shape), ((4, 4), (4, 4)))
        torch.testing.assert_close(log_std, torch.full((4, 4), -2.0))
        with torch.no_grad():
            policy.log_std_heads[0].bias.fill_(-20)
            policy.log_std_heads[1].bias.fill_(20)
        mean, log_std = policy.distribution(obs, ids)
        self.assertTrue((mean[::2] == 0.5).all() and (mean[1::2] == -0.5).all())
        self.assertTrue((log_std[::2] == 2).all() and (log_std[1::2] == -5).all())
        self.assertTrue((log_std.exp() > 0).all())
        np.testing.assert_allclose(policy.act(obs[0].numpy(), 1), mean[0].detach().tanh().numpy(), atol=1e-7)
        with self.assertRaisesRegex(ValueError, "seeded"):
            policy.act(obs[0].numpy(), 1, mode="stochastic")
        policy.eval().requires_grad_(False)
        labels = relabel_actions(policy, obs, ids, action_seed=11)
        self.assertTrue((labels.abs() <= 1).all())
        self.assertTrue(labels.equal(relabel_actions(policy, obs, ids, action_seed=11)))
        self.assertFalse(labels.equal(relabel_actions(policy, obs, ids, action_seed=12)))

    def test_censored_likelihood_and_gradients(self):
        actions = torch.tensor([[0.0, 0.5, 1.0, -1.0], [1.0, -1.0, BOUNDARY, -BOUNDARY]], dtype=torch.float64)
        mean = torch.tensor([[0., 0., 0., 0.], [-20., 20., -20., 20.]], dtype=torch.float64, requires_grad=True)
        log_std = torch.tensor([[0.] * 4, [-5.] * 4], dtype=torch.float64, requires_grad=True)
        losses = censored_action_nll(mean, log_std, actions)
        expected = (math.log(2 * math.pi) + 0.5 * math.atanh(0.5)**2 + math.log(0.75)
                    - 2 * math.log(0.5 * math.erfc(math.atanh(BOUNDARY) / math.sqrt(2))))
        self.assertAlmostEqual(losses[0].item(), expected, places=10)
        self.assertTrue(torch.isfinite(losses).all())
        losses.mean().backward()
        self.assertTrue(torch.isfinite(mean.grad).all() and torch.isfinite(log_std.grad).all())
        self.assertTrue((mean.grad[1, ::2] < 0).all() and (mean.grad[1, 1::2] > 0).all())

    def test_allocation_and_metrics(self):
        self.assertEqual([replay_allocation(k, 30, per_task=True) for k in range(5)],
                         [[], [30], [30, 30], [30, 30, 30], [30, 30, 30, 30]])
        self.assertEqual([replay_allocation(k, 30) for k in range(5)],
                         [[], [30], [15, 15], [10, 10, 10], [8, 8, 7, 7]])
        self.assertEqual(replay_allocation(4, 2), [1, 1, 0, 0])
        self.assertEqual(replay_split(1, 0), ([0], []))
        training, validation = replay_split(30, 1000)
        self.assertEqual((len(training), len(validation)), (24, 6))
        self.assertEqual(sorted(training + validation), list(range(30)))
        reports = [
            dict(stage=0, results={TASKS[0]: dict(episode_success_rate=0.5)}),
            dict(stage=1, results={TASKS[0]: dict(episode_success_rate=0.75),
                                   TASKS[1]: dict(episode_success_rate=0.25)}),
        ]
        matrix = success_matrix(TASKS, reports, 2)
        self.assertEqual(matrix["R"], [[0.5, None], [0.75, 0.25]])
        self.assertEqual(matrix["metrics_by_stage"]["1"], dict(average_performance=0.5, forgetting=-0.125,
                                                               forgetting_historical_only=-0.25))

    def test_two_stage_checkpoints_without_historical_data(self):
        for preset, representation in (("config.single-frame.yaml", SINGLE_FRAME_TEMPORAL),
                                       ("config.stochastic-policy.yaml", MIXED_RESIDUAL)):
            with self.subTest(preset=preset):
                root = self.root / preset
                root.mkdir()
                cfg = train.load_config(PROJECT / preset, smoke=True)
                self.check_isolated_training(root, cfg, representation)

    def test_real_per_task_keeps_the_same_expert_rows_across_stages_and_widths(self):
        tasks = [*TASKS, "faucet-close-v3"]
        entries = {task: make_archive(self.root, task) for task in tasks}
        cfg = train.load_config(PROJECT / "config.yaml", smoke=True)
        cfg.update(tasks=tasks, stages=3, current_budget=3, replay_budget=3, data_root=str(self.root),
                   real_replay=True, real_per_task=True)
        cfg.pop("generator")
        reference = None
        for width in (256, 512):
            root = self.root / str(width)
            root.mkdir()
            cfg["bc"]["hidden_dim"] = width
            with (patch.object(train, "FlowMatching", side_effect=AssertionError),
                  patch.object(train, "relabel_actions", side_effect=AssertionError),
                  patch.object(train, "fit_bc", wraps=train.fit_bc) as fit):
                reports = list(train.train_stages(cfg, entries, root))
            self.assertFalse(list(root.rglob("generator.pt")))
            self.assertFalse(list(root.rglob("replay_*.npz")))
            original = {}
            for stage, report in enumerate(reports):
                original[tasks[stage]] = report["splits"][tasks[stage]]
                self.assertEqual(report["splits"], original)
                self.assertEqual(report["historical_allocation"], dict.fromkeys(tasks[:stage], 3))
                for partition, count in ((1, 400), (2, 200)):
                    obs, actions, ids = fit.call_args_list[stage].args[partition]
                    self.assertTrue(torch.equal(ids, torch.arange(stage + 1).repeat_interleave(count)))
                    for index, previous in enumerate(fit.call_args_list[:stage]):
                        rows = ids == index
                        earlier = previous.args[partition]
                        self.assertTrue(obs[rows].equal(earlier[0][earlier[2] == index]))
                        self.assertTrue(actions[rows].equal(earlier[1][earlier[2] == index]))
            policy, _ = GeneralPolicy.load(root / f"stage_2_{tasks[2]}/policy.pt")
            self.assertEqual([layer.out_features for layer in policy.shared_network
                              if isinstance(layer, torch.nn.Linear)], [width] * 4)
            comparison = (original, [report["bc"]["actual_gradient_updates"] for report in reports])
            if reference is not None:
                self.assertEqual(reference, comparison)
            reference = comparison

    def check_isolated_training(self, root, cfg, representation):
        entries = {task: make_archive(root, task) for task in TASKS}
        cfg.update(tasks=TASKS, current_budget=3, replay_budget=2, data_root=str(root))
        first = root / f"stage_0_{TASKS[0]}"
        second = root / f"stage_1_{TASKS[1]}"
        events = []

        def record(name, function):
            def call(*args, **kwargs):
                events.append(name)
                return function(*args, **kwargs)
            return call

        with (patch.object(train, "read_current_task", wraps=read_current_task) as read,
              patch.object(train, "relabel_actions", side_effect=record("label", relabel_actions)),
              patch.object(train, "fit_bc", side_effect=record("bc", train.fit_bc)),
              patch.object(train, "fit_flow_matching", side_effect=record("fm", fit_flow_matching)) as fm_fit):
            stages = train.train_stages(cfg, entries, root)
            stage_zero = next(stages)
            self.assertEqual(stage_zero["historical_allocation"], {})
            self.assertFalse(list(first.glob("replay_*.npz")))
            for key in ("archive", "report"):
                (root / entries[TASKS[0]][key]).unlink()
            stage_one = next(stages)
            self.assertEqual(list(stages), [])
        self.assertEqual([call.args[1] for call in read.call_args_list], TASKS)
        self.assertEqual(events, ["bc", "fm", "label", "bc", "fm"])
        width = 18 if representation == SINGLE_FRAME_TEMPORAL else 36
        self.assertEqual([(fit.args[1][0].shape, fit.args[2][0].shape) for fit in fm_fit.call_args_list],
                         [((400, width), (200, width)), ((600, width), (400, width))])
        self.assertEqual((stage_zero["training_samples"], stage_one["training_samples"]), (400, 600))
        self.assertEqual(stage_one["replay"][TASKS[0]]["teacher_checkpoint_sha256"], file_hash(first / "policy.pt"))
        teacher, metadata = GeneralPolicy.load(first / "policy.pt")
        self.assertEqual(metadata["stage"], 0)
        model, state_norm, goal_norm, metadata = FlowMatching.load(
            first / "generator.pt", expected_state_representation=representation,
        )
        teacher.requires_grad_(False)
        action_seed = stage_one["replay"][TASKS[0]].get("action_seed")
        self.assertEqual(action_seed, 1_001_000 if "policy" in cfg else None)
        expected, _ = train.generate_replay(
            model, (state_norm, goal_norm), teacher, TASKS[0], 0, metadata["training_conditions"][TASKS[0]],
            2, 101000, 1600, action_seed=action_seed,
        )
        with np.load(second / "replay_0.npz", allow_pickle=False) as replay:
            for field, tensor in expected.items():
                np.testing.assert_array_equal(replay[field], tensor.numpy())
            self.assertTrue((replay["task_ids"] == 0).all())
        self.assertEqual(FlowMatching.load(second / "generator.pt")[3]["stage"], 1)
        self.assertEqual(GeneralPolicy.load(second / "policy.pt")[1]["stage"], 1)
        if "policy" in cfg:
            bc = stage_one["bc"]
            self.assertEqual(bc["validation_loss"], min(row["validation_loss"] for row in bc["history"]))
            self.assertAlmostEqual(bc["validation_loss"],
                                   (bc["partitions"]["validation"]["current"]["mse"]
                                    + bc["partitions"]["validation"]["replay"]["mse"]) / 2, places=7)


if __name__ == "__main__":
    unittest.main()
