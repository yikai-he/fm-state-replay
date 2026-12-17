import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from action_label_drift import action_phases, direction_statistics, drift_table, relabel_repair, verify_runs
from policy import GeneralPolicy
from relational_skill import phase_windows


class ActionLabelDriftTests(unittest.TestCase):
    def test_fixed_real_states_are_relabelled_with_hammer_head(self):
        teacher = GeneralPolicy(("hammer-v3", "stick-pull-v3"))
        with torch.no_grad():
            for parameter in teacher.parameters():
                parameter.zero_()
            teacher.mean_heads[0].bias.fill_(torch.atanh(torch.tensor(.5)))
        teacher.eval().requires_grad_(False)
        obs = np.zeros((4, 39), dtype=np.float32)
        actions = np.zeros((4, 4), dtype=np.float32)
        ids = np.array([0, 0, 0, 1])
        slots = np.array([2, 0])
        anchors = dict(observations=np.full((2, 39), 2., dtype=np.float32),
                       actions=np.full((2, 4), -.5, dtype=np.float32))
        state_only, state_action, labels = relabel_repair((obs, actions, ids), slots, anchors, teacher)
        np.testing.assert_array_equal(labels, .5)
        np.testing.assert_array_equal(state_only[0], state_action[0])
        np.testing.assert_array_equal(state_only[0][slots], anchors["observations"])
        np.testing.assert_array_equal(state_action[1][slots], -.5)
        np.testing.assert_array_equal(state_only[1][slots], labels)
        np.testing.assert_array_equal(state_only[1][[1, 3]], 0)
        np.testing.assert_array_equal(obs, 0)
        np.testing.assert_array_equal(actions, 0)
        rows, summary = direction_statistics(labels, anchors["actions"])
        self.assertEqual(summary["action_mse"], 1.)
        self.assertEqual(summary["squared_l2"], 4.)
        self.assertEqual(summary["cartesian_negative_cosine"], 2)
        self.assertEqual([row["opposite_sign"] for row in rows], [2, 2, 2, 2])
        with self.assertRaises(ValueError):
            relabel_repair((obs, actions, ids), np.array([2, 3]), anchors, teacher)

    def test_expert_growth_and_fixed_input_drift_use_different_references(self):
        windows = phase_windows(np.array([[1, 2, 3, 4]]), np.array([[False, False, False, True, True]]))
        labels = action_phases(windows, 5)
        np.testing.assert_array_equal(labels, [[0, 1, 2, 2, 3]])
        expert = np.zeros((1, 5, 4))
        prior = np.full_like(expert, .5)
        later = np.full_like(expert, .25)
        stages = np.stack((prior, later))
        comparison = drift_table(expert, stages, labels, stages[:, 0], labels[0])
        stage0, stage1 = comparison[0], comparison[4]
        self.assertEqual(stage0["expert_error_l2"], 1.)
        self.assertEqual(stage0["policy_drift_l2"], 0.)
        self.assertEqual(stage1["expert_growth_l2"], -.75)
        self.assertEqual(stage1["expert_growth_gripper"], -.1875)
        self.assertEqual(stage1["policy_drift_l2"], .25)
        self.assertEqual(stage1["generated_label_drift_x"], .0625)

    def test_archived_evaluation_must_share_ordered_configuration_bank(self):
        task = "hammer-v3"
        episode = dict(configuration_index=0, configuration_sha256="hash", reset_seed=41000, episode_length=200)
        expected = dict(ordered_task_hashes=["hash"], per_episode=[episode] * 50)
        actual = {**expected, "per_episode": [{**episode, "reset_seed": 2}] * 50}
        original = [None] * 4 + [dict(results={task: expected})]
        protocol = dict(tasks=[task], environments={task: dict(ordered_task_hashes=["hash"])})
        fit = dict(policy_sha256="policy", actual_gradient_updates=3800, total_sample_visits=960000,
                   history=[dict(epoch=1, validation_loss=.1)] * 100, best_epoch=1, method="fm-baseline", seed=4)
        evaluated = dict(policy_sha256="policy", results={task: actual})
        with patch("action_label_drift.load_json", side_effect=[fit, evaluated]), patch(
                "action_label_drift.file_hash", return_value="policy"):
            with self.assertRaisesRegex(ValueError, "evaluation bank"):
                verify_runs({"fm-baseline": Path("archive")}, protocol, original)


if __name__ == "__main__":
    unittest.main()
