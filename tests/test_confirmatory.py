from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from artifacts import file_hash, write_json
from confirmatory import acquisition_teacher, selection_indices
from confirmatory_phases import FAUCET, HAMMER, PUSH, object_windows
from confirmatory_report import nested_summaries
from data import CONTRACT
from phase_frozen_teacher import LOCAL
from phase_repair import SEEDS
from policy import GeneralPolicy, relabel_actions
from relational_skill import UNKNOWN


class ConfirmatoryTests(unittest.TestCase):
    def test_equal_budget_and_shared_nonunknown_pool(self):
        labels = np.repeat([0, 1, 2, UNKNOWN], [2, 6, 6, 6])
        difference = np.r_[9., 9., 6., 6., 1., 1., 1., 1., np.zeros(6), np.full(6, 100.)]
        selected, means = selection_indices(labels, difference, 3, 100)
        self.assertEqual(means, [9., 16 / 6, 0.])
        self.assertEqual(len(selected[LOCAL[0]]), 3)  # 15% of all 20 rows, not of 14 candidates.
        np.testing.assert_array_equal(selected[LOCAL[1]], [0, 1, 2])
        self.assertLess(selected[LOCAL[2]][-1], 8)
        np.testing.assert_array_equal(selected[LOCAL[2]][:2], [0, 1])
        for rows in selected.values():
            self.assertEqual(len(set(rows)), 3)
            self.assertTrue((labels[rows] != UNKNOWN).all())
        with self.assertRaisesRegex(ValueError, "known snapshots"):
            selection_indices(np.full(20, UNKNOWN), difference, 3, 100)

    def test_acquisition_teacher_uses_its_own_task_head_and_stage(self):
        tasks = [HAMMER, PUSH, FAUCET]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / f"stage_1_{PUSH}"
            path.mkdir()
            policy = GeneralPolicy([PUSH, HAMMER, FAUCET])
            with torch.no_grad():
                for parameter in policy.parameters():
                    parameter.zero_()
                policy.mean_heads[0].bias.fill_(torch.atanh(torch.tensor(.5)))
                policy.mean_heads[1].bias.fill_(torch.atanh(torch.tensor(-.5)))
            checkpoint = path / "policy.pt"
            policy.save(checkpoint, dict(stage=1, data_contract=CONTRACT))
            write_json(path / "report.json", dict(policy_sha256=file_hash(checkpoint)))
            teacher, _ = acquisition_teacher(Path(tmp), {"tasks": tasks}, 1)
            ids = torch.full((2,), teacher.task_order.index(PUSH), dtype=torch.long)
            np.testing.assert_array_equal(relabel_actions(teacher, torch.zeros(2, 39), ids).numpy(), .5)

    def test_motion_phase_and_maintenance_use_state_events(self):
        obs = np.zeros((2, 6, 39))
        obs[:, 2:, 4] = .025
        flags = np.array([[False, False, True, True, True], [False, False, True, False, True]])
        windows = object_windows(obs, flags)
        np.testing.assert_array_equal(windows["start"], [[0, 2, 3], [0, 2, 3]])
        np.testing.assert_array_equal(windows["complete"], [[True, True, True], [True, True, False]])
        self.assertTrue(windows["at_risk"][:, -1].all())

    def test_run_means_are_the_independent_units_and_seed0_is_separate(self):
        rows = [dict(fm_seed=fm, seed=s, task=PUSH, value=v + .1 * (s - 5))
                for fm, v in ((0, .9), (1, .2), (2, .6), (3, .7)) for s in SEEDS]
        per_run, pooled = nested_summaries(rows, ("value",), ("task",))
        self.assertEqual(len(per_run), 4)
        confirm, exploratory = pooled
        self.assertEqual(confirm["n_fm"], 3)
        self.assertAlmostEqual(confirm["mean"], .5)
        self.assertAlmostEqual(confirm["std"], np.std([.2, .6, .7], ddof=1))
        self.assertEqual(exploratory["n_fm"], 1)
        self.assertAlmostEqual(exploratory["mean"], .9)
        self.assertIsNone(exploratory["std"])


if __name__ == "__main__":
    unittest.main()
