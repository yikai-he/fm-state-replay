from copy import deepcopy
import unittest

import numpy as np
import torch

from phase_frozen_teacher import ARMS, LOCAL, patch_actions, recovery_rows, selection_indices
from phase_repair import SEEDS, paired_jobs
from policy import GeneralPolicy, fit_bc


class PhaseFrozenTeacherTests(unittest.TestCase):
    def test_selected_rows_share_budget_and_preserve_unselected_pairs(self):
        labels = np.repeat(np.arange(5), [93, 76, 71, 844, 116])
        differences = np.zeros(len(labels))
        differences[-116:] = 1  # High-drift admits Unknown and breaks ties by training order.
        plan = selection_indices(labels, differences, SEEDS[0])
        np.testing.assert_array_equal(plan[LOCAL[1]], np.r_[np.arange(53), np.arange(1084, 1200)])
        np.testing.assert_array_equal(plan[LOCAL[2]], np.arange(169))
        np.testing.assert_array_equal(plan[LOCAL[0]], selection_indices(labels, differences, SEEDS[0])[LOCAL[0]])
        self.assertFalse(np.array_equal(plan[LOCAL[0]], selection_indices(labels, differences, SEEDS[-1])[LOCAL[0]]))
        train = (np.zeros((1400, 39), np.float32), np.zeros((1400, 4), np.float32),
                 np.r_[np.zeros(1200, dtype=int), np.ones(200, dtype=int)])
        frozen = np.linspace(.1, .9, 1200, dtype=np.float32)[:, None].repeat(4, axis=1)
        for chosen in plan.values():
            self.assertEqual(len(set(chosen)), 169)
            repaired = patch_actions(train, np.arange(1200), frozen, chosen)
            self.assertIs(repaired[0], train[0])
            self.assertIs(repaired[2], train[2])
            np.testing.assert_array_equal(np.flatnonzero(repaired[1].any(axis=1)), chosen)
            np.testing.assert_array_equal(repaired[1][chosen], frozen[chosen])
        np.testing.assert_array_equal(train[1], 0.)

    def test_fixed_checkpoint_is_captured_before_restoring_validation_winner(self):
        torch.set_num_threads(1)
        policy = GeneralPolicy(["hammer-v3"])
        with torch.no_grad():
            for parameter in policy.parameters():
                parameter.zero_()
        final_policy = deepcopy(policy)
        obs = torch.zeros(4, 39)
        ids = torch.zeros(4, dtype=torch.long)
        train = (obs, torch.full((4, 4), .8), ids)
        validation = (obs, torch.full((4, 4), -.8), ids)
        settings = dict(epochs=3, batch_size=4, learning_rate=.1, seed=4)
        snapshots = []
        report = fit_bc(policy, train, validation, **settings,
                        save_final=lambda model: snapshots.append(deepcopy(model.state_dict())))
        last_report = fit_bc(final_policy, train, validation, **settings, keep_last=True)
        self.assertEqual(report["best_epoch"], 1)
        self.assertEqual(report["actual_gradient_updates"], last_report["actual_gradient_updates"])
        self.assertEqual(len(snapshots), 1)
        for key, tensor in final_policy.state_dict().items():
            torch.testing.assert_close(snapshots[0][key], tensor, atol=0, rtol=0)
        self.assertFalse(torch.equal(policy.mean_heads[0].bias, snapshots[0]["mean_heads.0.bias"]))

    def test_recovery_pairs_by_seed_and_omits_nonpositive_global_gain(self):
        rates = dict(zip(ARMS, ((.7, .8, .9), (.8, .8, .8), *[(.75, .9, .88)] * 3), strict=True))
        overall = [dict(method=method, seed=seed, **{"hammer-v3": rates[method][SEEDS.index(seed)]})
                   for method, seed in reversed(paired_jobs(ARMS))]
        self.assertEqual(len(overall), 15)
        rows = [r for r in recovery_rows(overall) if r["method"] == LOCAL[0]]
        self.assertEqual([r["seed"] for r in rows], list(SEEDS))
        self.assertAlmostEqual(rows[0]["recovery_ratio"], .5)
        self.assertIsNone(rows[1]["recovery_ratio"])
        self.assertIsNone(rows[2]["recovery_ratio"])
        self.assertEqual(rows[2]["status"], "global_gain_nonpositive")


if __name__ == "__main__":
    unittest.main()
