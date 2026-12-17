import unittest

import numpy as np

from relational_skill import (FEATURES, SCALE_FLOOR, STATIC, UNKNOWN, align, classify, deviation, fit_reference,
                              phase_windows, relational_features)


class RelationalSkillTests(unittest.TestCase):
    def test_native_entity_slots_quaternion_and_relative_motion(self):
        obs = np.zeros((2, 39))
        obs[:, :3] = [1.0, 2.0, 0.1]
        obs[:, 3] = 0.5
        obs[:, 4:7] = [[1.1, 2.0, 0.05], [1.13, 2.0, 0.05]]
        obs[:, 7:11] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
        obs[:, 11:14] = [1.1, 2.2, 0.11]
        obs[:, 36:] = [1.1, 2.27, 0.11]
        obs[:, 18:36] = 1234
        f = relational_features(obs, temporal=True)
        np.testing.assert_allclose(f[0, :STATIC], [0.1, 0, -0.05, 0, 0.04, 0.06, 0.05, 0.03, 0.5], atol=1e-10)
        np.testing.assert_allclose(f[:, STATIC:], [[0, 0], [0.03, 0.03]])
        obs[..., 7:11] *= -1
        for start in (0, 4, 11, 36):
            obs[..., start:start + 2] += [2, 3]
        np.testing.assert_allclose(relational_features(obs, temporal=True), f, atol=1e-10)

    def test_completed_alignment_and_missing_phase_are_distinct(self):
        times = np.array([[1, 2, 3, 5], [1, 3, -1, -1], [1, 4, 3, 5], [1, 2, 3, 5]])
        flags = np.array([[0, 0, 0, 0, 1, 1, 1], [0] * 7, [0, 0, 0, 0, 1, 1, 1],
                          [0, 0, 0, 0, 1, 0, 1]], dtype=bool)
        phases = phase_windows(times, flags)
        self.assertEqual(phases["status"][1, 2], "unfinished")
        self.assertEqual(phases["status"][2, 2], "out_of_order")
        self.assertEqual(phases["status"][3, 3], "unfinished")
        values = np.broadcast_to(np.arange(8)[None, :, None], (4, 8, len(FEATURES)))
        aligned = align(values, phases, knots=3)
        np.testing.assert_allclose(aligned[0, 2, :, 0], [2, 3.5, 5])
        self.assertTrue(np.isnan(aligned[1, 2]).all())
        self.assertTrue(np.isnan(aligned[2, 2]).all())
        self.assertTrue(np.isnan(aligned[3, 3]).all())

    def test_reference_sample_spread_and_floored_residual(self):
        zero = np.zeros((4, 3, len(FEATURES)))
        mean, sd = fit_reference(np.stack([zero, zero + 2]))
        np.testing.assert_allclose(mean, 1)
        np.testing.assert_allclose(sd, np.sqrt(2))
        distance, features, coverage = deviation(np.stack([zero + SCALE_FLOOR, zero + np.nan]), zero, zero)
        np.testing.assert_allclose(distance[0], 1)
        np.testing.assert_allclose(features[0], 1)
        np.testing.assert_allclose(coverage[0], 1)
        self.assertTrue(np.isnan(distance[1]).all() and np.isnan(coverage[1]).all())

    def test_snapshot_classifier_rejects_ambiguous_and_distant_rows(self):
        template = np.zeros((4, 2, len(FEATURES)))
        template[:, :, 0] = np.arange(4)[:, None] * 0.1
        rows = np.zeros((3, STATIC))
        rows[:, 0] = [0.1, 0.05, 1.0]
        labels, dist, residual = classify(rows, template, np.zeros_like(template), np.full(4, 3.0))
        np.testing.assert_array_equal(labels, [1, UNKNOWN, UNKNOWN])
        self.assertEqual(dist[0], 0)
        self.assertTrue(np.isnan(residual[1:]).all())


if __name__ == "__main__":
    unittest.main()
