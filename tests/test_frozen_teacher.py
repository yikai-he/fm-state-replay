import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from frozen_teacher import relabel_hammer_training, teacher_differences
from phase_repair import FROZEN_TEACHER, SEEDS, paired_jobs
from policy import GeneralPolicy


class FrozenTeacherTests(unittest.TestCase):
    def test_native_teacher_head_relabels_only_hammer_training_rows(self):
        teacher = GeneralPolicy(("stick-pull-v3", "hammer-v3"), hidden_dim=512)
        with torch.no_grad():
            for parameter in teacher.parameters():
                parameter.zero_()
            teacher.mean_heads[0].bias.fill_(-20)
            teacher.mean_heads[1].bias.copy_(torch.tensor([20., -20., 0., torch.atanh(torch.tensor(.5))]))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.pt"
            teacher.save(path, {"stage": 0})
            saved, metadata = GeneralPolicy.load(path, expected_policy_type="deterministic")
        self.assertEqual(metadata["stage"], 0)
        obs = np.arange(4 * 39, dtype=np.float32).reshape(4, 39)
        actions = np.full((4, 4), -.25, dtype=np.float32)
        ids = np.array([3, 0, 4, 0])
        validation = (obs[:1].copy(), actions[:1].copy(), ids[:1].copy())
        repaired, hammer_rows = relabel_hammer_training((obs, actions, ids), saved.requires_grad_(False), hammer_id=0)
        np.testing.assert_array_equal(hammer_rows, [1, 3])
        self.assertIs(repaired[0], obs)
        self.assertIs(repaired[2], ids)
        np.testing.assert_array_equal(repaired[1][hammer_rows], [[1., -1., 0., .5]] * 2)
        np.testing.assert_array_equal(repaired[1][[0, 2]], actions[[0, 2]])
        np.testing.assert_array_equal(actions, -.25)
        np.testing.assert_array_equal(validation[1], -.25)
        self.assertTrue(np.isfinite(repaired[1]).all() and (np.abs(repaired[1]) <= 1).all())

    def test_teacher_difference_by_phase_ignores_zero_norms_and_keeps_unknown(self):
        frozen = np.array([[1., 0, 0, 1], [0, 0, 0, .5], [0, 1, 0, 0]])
        moving = np.array([[-1., 0, 0, 1], [0, 0, 0, 0], [0, 1, 0, 0]])
        approach, *_, unknown = teacher_differences(frozen, moving, np.array([0, 0, 4]), np.array([.3, .7, np.nan]))
        self.assertEqual(approach["count"], 2)
        self.assertEqual(approach["xyz_cosine_valid"], 1)
        self.assertEqual(approach["xyz_cosine_mean"], -1.)
        self.assertEqual(approach["l2"], 2.125)
        self.assertEqual(approach["gripper"], .125)
        self.assertEqual(approach["median_state_d"], .5)
        self.assertEqual(unknown["count"], 1)
        self.assertEqual(unknown["xyz_cosine_mean"], 1.)
        self.assertIsNone(unknown["median_state_d"])

    def test_only_three_frozen_jobs_share_original_seeds(self):
        jobs = paired_jobs((FROZEN_TEACHER,))
        self.assertEqual(len(jobs), 3)
        self.assertEqual([method for method, _ in jobs], [FROZEN_TEACHER] * 3)
        self.assertEqual(tuple(seed for _, seed in jobs), SEEDS)
        self.assertEqual(tuple(seed for method, seed in paired_jobs() if method == "fm-baseline"), SEEDS)


if __name__ == "__main__":
    unittest.main()
