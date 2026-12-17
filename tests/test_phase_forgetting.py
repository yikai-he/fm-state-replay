import unittest

import numpy as np

from phase_forgetting import (check_parity, event_times, expert_action_phases, failure_categories,
                              phase_counts)


class PhaseForgettingTests(unittest.TestCase):
    def test_event_clock_and_open_loop_boundaries(self):
        distance = np.array([[0.08, 0.026, 0.02, 0.02, 0.07, 0.07, 0.07]])
        hammer = np.zeros((1, 7, 3))
        hammer[0, :, 2] = [0.0, 0.034, 0.046, 0.053, 0.055, 0.051, 0.05]
        nail = np.zeros_like(hammer)
        nail[0, :, 1] = [0.64, 0.64, 0.648, 0.655, 0.70, 0.74, 0.74]
        trace = dict(handle_distance=distance, hammer_position=hammer, nail_position=nail,
                     success_flags=np.array([[False, False, False, False, True, True]]))
        times = event_times(trace)
        np.testing.assert_array_equal(times, [[1, 2, 3, 5]])
        np.testing.assert_array_equal(expert_action_phases(times, 6), [[0, 1, 2, 3, 3, 4]])

    def test_completion_and_ordered_conditionals_use_different_denominators(self):
        times = np.array([[2, 4, 8, 8], [2, 4, -1, -1], [2, -1, 7, 9], [2, 1, -1, -1],
                          [-1, -1, -1, -1]])
        completed, numerator, denominator = phase_counts(times)
        np.testing.assert_array_equal(completed, [4, 3, 2, 2])
        np.testing.assert_array_equal(numerator, [4, 2, 1, 1])
        np.testing.assert_array_equal(denominator, [5, 4, 2, 1])
        np.testing.assert_array_equal(failure_categories(times), [6, 2, 5, 4, 0])
        self.assertEqual(phase_counts(np.full((2, 4), -1))[2].tolist(), [2, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "milestones in order"):
            expert_action_phases(times, 10)

    def test_benchmark_parity_checks_each_configuration(self):
        row = dict(configuration_index=0, configuration_sha256="config", reset_seed=41000, episode_length=200,
                   episode_success=True, final_step_success=False, episode_return=123.4)
        expected = dict(ordered_task_hashes=["config"], per_episode=[row])
        actual = dict(ordered_task_hashes=["config"], per_episode=[dict(row)])
        self.assertEqual(check_parity(actual, expected), 0)
        actual["per_episode"][0]["episode_return"] += 0.01
        with self.assertRaisesRegex(ValueError, "configuration 0"):
            check_parity(actual, expected)


if __name__ == "__main__":
    unittest.main()
