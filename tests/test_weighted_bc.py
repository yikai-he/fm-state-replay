from copy import deepcopy
import unittest

import numpy as np
import torch

from policy import GeneralPolicy, fit_bc
from weighted_bc import percentile_weights, post_success_mask, training_weights


class WeightedBCTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_post_success_starts_after_success_action(self):
        post = post_success_mask([0, 2, -1, 3], 4)
        np.testing.assert_array_equal(post.tolist(), [[False, True, True, True], [False, False, False, True],
                                                       [False] * 4, [False] * 4])

    def test_rank_weights_align_and_shuffle_within_episodes(self):
        diff = np.array([[np.nan, 0, 1, 2, 1, 4], [np.nan, 2, 4, 2, 4, 5]])
        ape = np.array([[np.nan] * 4 + [2, 4], [np.nan] * 4 + [3, 5]])
        ranks = percentile_weights(np.array([0, 1, 1, 2, np.nan]))
        np.testing.assert_allclose(ranks, [0.4, 1, 1, 1.6, 1])
        post = post_success_mask([2, 4], 6)
        weights = training_weights(diff, ape, post, seed=0)
        self.assertEqual(weights.shape, (5, 2, 6))
        np.testing.assert_allclose(weights.mean(axis=(1, 2)), 1.0, atol=1e-7)
        np.testing.assert_array_equal(weights[0], np.ones((2, 6)))
        self.assertAlmostEqual(float(weights[1, 0, 3] / weights[1, 0, 2]), 0.25)
        np.testing.assert_array_equal(weights[2, :, :1], 1)
        np.testing.assert_array_equal(weights[3, :, :4], 1)
        np.testing.assert_array_equal(np.sort(weights[3], axis=1), np.sort(weights[4], axis=1))
        self.assertFalse(np.array_equal(weights[3], weights[4]))

    def test_weighted_update_and_unweighted_checkpoint_metric(self):
        torch.manual_seed(6)
        policy = GeneralPolicy(["hammer-v3"])
        reference = deepcopy(policy)
        obs = torch.rand(8, 39)
        actions = 2 * torch.rand(8, 4) - 1
        ids = torch.zeros(8, dtype=torch.long)
        weights = torch.linspace(0.4, 1.6, steps=8)
        validation = (obs.flip(0), actions, ids)
        trainer = torch.optim.Adam(reference.parameters(), lr=1e-3)
        expected_loss = ((reference(obs, ids) - actions).square().mean(dim=-1) * weights).mean()
        expected_loss.backward()
        trainer.step()

        report = fit_bc(policy, (obs, actions, ids), validation, epochs=1, batch_size=8,
                        learning_rate=1e-3, seed=0, sample_weights=weights)
        self.assertEqual(report["actual_gradient_updates"], 1)
        torch.testing.assert_close(policy(obs, ids), reference(obs, ids), rtol=1e-5, atol=1e-6)
        val_obs, val_actions, val_ids = validation
        self.assertAlmostEqual(report["validation_loss"], (policy(val_obs, val_ids) - val_actions).square().mean().item())
        with self.assertRaisesRegex(ValueError, "mean one"):
            fit_bc(policy, (obs, actions, ids), validation, epochs=1, batch_size=8,
                   learning_rate=1e-3, seed=0, sample_weights=weights * 2)


if __name__ == "__main__":
    unittest.main()
