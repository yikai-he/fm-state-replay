import unittest

import numpy as np

from data import ACTION_DIM, HORIZON, OBSERVATION_DIM
from phase_repair import METHODS, SEEDS, anchor_pool, paired_jobs, repair_plan, replace_pairs
from relational_skill import FEATURES, UNKNOWN


class PhaseRepairTests(unittest.TestCase):
    def test_equal_budgets_phase_matching_and_isolation(self):
        labels = np.repeat(np.arange(5), [93, 76, 71, 844, 116])
        pool = np.repeat(np.arange(4), 80)
        plan, budget, _ = repair_plan(labels, pool, 48, 0)
        train = (np.zeros((1400, OBSERVATION_DIM), dtype=np.float32),
                 np.zeros((1400, ACTION_DIM), dtype=np.float32),
                 np.repeat([0, 4], [1200, 200]))
        for method, (slots, ids) in plan.items():
            with self.subTest(method=method):
                n = 0 if method == METHODS[0] else budget
                self.assertEqual(len(set(slots)), n)
                self.assertEqual(len(set(ids)), n)
                self.assertTrue((labels[slots] < UNKNOWN).all())
                np.testing.assert_array_equal(labels[slots], pool[ids])
                obs = np.repeat((ids[:, None] + 1), OBSERVATION_DIM, axis=1)
                actions = np.full((len(ids), ACTION_DIM), 0.125)
                repaired = replace_pairs(train, slots, dict(observations=obs, actions=actions))
                np.testing.assert_array_equal(repaired[0][slots], obs)
                np.testing.assert_array_equal(repaired[1][slots], actions)
                keep = np.ones(1400, dtype=bool)
                keep[slots] = False
                np.testing.assert_array_equal(repaired[0][keep], train[0][keep])
                np.testing.assert_array_equal(repaired[1][keep], train[1][keep])
                np.testing.assert_array_equal(repaired[2], train[2])
        np.testing.assert_array_equal(np.bincount(labels[plan["random"][0]], minlength=5), [4, 3, 3, 38, 0])
        np.testing.assert_array_equal(labels[plan["tool-use"][0]], 2)
        np.testing.assert_array_equal(labels[plan["maintenance"][0]], 3)
        with self.assertRaises(ValueError):
            replace_pairs(train, [1200], dict(observations=np.zeros((1, OBSERVATION_DIM)),
                                             actions=np.zeros((1, ACTION_DIM))))

    def test_budget_drops_for_limited_distinct_anchors(self):
        labels = np.repeat(np.arange(5), 10)
        plan, budget, capacities = repair_plan(labels, np.repeat(np.arange(4), [4, 4, 3, 9]), 48, 0)
        self.assertEqual(budget, 3)
        self.assertEqual(capacities[2], budget)
        self.assertEqual(len(set(plan["tool-use"][1])), budget)
        with self.assertRaises(ValueError):
            repair_plan(labels, np.repeat(np.arange(4), [4, 4, 0, 9]), 48, 0)

    def test_anchors_are_original_pairs_from_training_physical_windows(self):
        obs = np.zeros((3, HORIZON, OBSERVATION_DIM), dtype=np.float32)
        obs[..., 7] = 1  # Identity Hammer rotation.
        obs[..., 11] = .16
        obs[..., 37] = .10
        obs[:, :4, 3] = [.1, .2, .3, .4]
        obs[2, 1, 3] = .3  # Outside the physical phase even though the geometry matches another phase.
        actions = np.arange(3 * HORIZON * ACTION_DIM).reshape(3, HORIZON, ACTION_DIM).astype(np.float32)
        mean = np.zeros((4, 20, len(FEATURES)))
        mean[..., 8] = np.arange(1, 5)[:, None] / 10
        start = np.tile(np.arange(4), (3, 1))
        reference = dict(train_ids=[2, 0], validation_ids=[1], valid=np.ones((3, 4), dtype=bool),
                         start=start, stop=start + 1, mean=mean, sd=np.zeros_like(mean), limits=np.full(4, .5))
        pool = anchor_pool(obs, actions, ([2, 0], [1]), reference)
        np.testing.assert_array_equal(pool["episode_id"], [2, 2, 2, 0, 0, 0, 0])
        np.testing.assert_array_equal(pool["phase"], [0, 2, 3, 0, 1, 2, 3])
        source = (pool["episode_id"], pool["timestep"])
        np.testing.assert_array_equal(pool["observations"], obs[source])
        np.testing.assert_array_equal(pool["actions"], actions[source])

    def test_original_seed_first_and_each_method_uses_same_three_seeds(self):
        jobs = paired_jobs()
        self.assertEqual(jobs[0], ("fm-baseline", 4))
        self.assertEqual(len(jobs), len(set(jobs)))
        for method in METHODS:
            self.assertEqual(tuple(seed for name, seed in jobs if name == method), SEEDS)


if __name__ == "__main__":
    unittest.main()
