from copy import deepcopy
import unittest

import numpy as np
import torch

from continual_weighted_replay import CAPACITY, HORIZON, retain, training_batches
from policy import GeneralPolicy, fit_bc


def episodes(task):
    obs = np.full((CAPACITY, HORIZON, 39), task, dtype=np.float32)
    actions = np.zeros((CAPACITY, HORIZON, 4), dtype=np.float32)
    scores = np.broadcast_to(np.linspace(0, 1, HORIZON, dtype=np.float32), actions.shape[:2]).copy()
    return dict(obs=obs, actions=actions, episode=np.arange(CAPACITY),
                first_success=np.full(CAPACITY, 39), difference=scores, ape=scores.copy())


class ContinualReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_evicted_episodes_cannot_reenter_memory(self):
        memory = {}
        for stage, count in enumerate((24, 12, 8, 6)):
            updated = retain(memory, episodes(stage), stage, seed=3)
            self.assertEqual([len(packet["episode"]) for packet in updated.values()], [count] * (stage + 1))
            for task, packet in memory.items():
                self.assertLessEqual(set(updated[task]["episode"]), set(packet["episode"]))
            memory = updated

    def test_stage_weights_preserve_current_and_shuffle_each_retained_phase(self):
        memory = retain({}, episodes(0), 0, seed=1)
        memory = retain(memory, episodes(1), 1, seed=1)
        current = episodes(2)
        replay, weights, no_replay, shares = training_batches((current["obs"], current["actions"]), memory, 2, 1)
        self.assertEqual(weights.shape, (5, 2 * CAPACITY * HORIZON))
        np.testing.assert_array_equal(no_replay[2], np.full(len(replay[2]), 2))
        np.testing.assert_array_equal(weights[:, replay[2] == 2], 1)
        for task in range(2):
            rows = replay[2] == task
            np.testing.assert_allclose(weights[:, rows].mean(axis=1), 1, atol=1e-7)
            ape = weights[3, rows].reshape(-1, HORIZON)
            shuffled = weights[4, rows].reshape(-1, HORIZON)
            for phase in (slice(None, 40), slice(40, None)):
                np.testing.assert_array_equal(np.sort(ape[:, phase], axis=1), np.sort(shuffled[:, phase], axis=1))
            self.assertFalse(np.array_equal(ape, shuffled))
            self.assertEqual(shares[task][3], shares[task][4])

    def test_fixed_update_mode_keeps_the_last_policy(self):
        torch.manual_seed(7)
        policy = GeneralPolicy(["hammer-v3"])
        expected = deepcopy(policy)
        obs, actions = torch.rand(12, 39), torch.rand(12, 4)
        ids = torch.zeros(12, dtype=torch.long)
        optimizer = torch.optim.Adam(expected.parameters(), lr=1e-3)
        for _ in range(3):
            optimizer.zero_grad()
            (expected(obs, ids) - actions).square().mean().backward()
            optimizer.step()
        report = fit_bc(policy, (obs, actions, ids), (obs, actions, ids), epochs=3,
                        batch_size=12, learning_rate=1e-3, seed=0, keep_last=True)
        self.assertEqual(report["actual_gradient_updates"], 3)
        self.assertEqual([r["epoch"] for r in report["history"]], [3])
        torch.testing.assert_close(policy(obs, ids), expected(obs, ids), atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
