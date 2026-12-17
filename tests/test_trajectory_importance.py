import unittest

import numpy as np
import torch

from hammer_perturbations import bounded_action, rollout
from trajectory_importance import action_difference, action_histories, prediction_error


class TrajectoryImportanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_action_scores_and_history_keep_episode_boundaries(self):
        actions = np.zeros((2, 4, 4), dtype=np.float32)
        actions[0, :, 0] = [0, 0.3, 0.3, 0.1]
        actions[0, 1:, 1] = 0.4
        actions[1, :, 0] = [-1, -0.5, 0, 0.5]
        diff = action_difference(actions)
        self.assertTrue(np.isnan(diff[:, 0]).all())
        np.testing.assert_allclose(diff[:, 1:], [[0.5, 0, 0.2], [0.5, 0.5, 0.5]])
        windows, target = action_histories(torch.from_numpy(actions), history=2)
        self.assertEqual(windows.shape, (2, 2, 8))
        np.testing.assert_array_equal(windows[:, 0].reshape(2, 2, 4), actions[:, :2])
        np.testing.assert_array_equal(windows[:, 1].reshape(2, 2, 4), actions[:, 1:3])
        np.testing.assert_array_equal(target, actions[:, 2:])

    def test_ape_uses_only_training_episodes_and_past_actions(self):
        actions = torch.rand((3, 8, 4), generator=torch.Generator().manual_seed(7))
        folds = [[0], [1], [2]]
        kwargs = dict(history=2, epochs=2, seed=3)
        pred, error = prediction_error(actions, folds, [1, 2], **kwargs)
        self.assertEqual(error.shape, (3, 8))
        self.assertTrue(np.isnan(error[:, :2]).all())
        np.testing.assert_allclose(error[:, 2:], np.square(pred[:, 2:] - actions.numpy()[:, 2:]).sum(-1))
        altered = actions.clone()
        altered[0, -1] = -1
        changed, changed_error = prediction_error(altered, folds, [1, 2], **kwargs)
        np.testing.assert_array_equal(pred, changed)
        self.assertNotEqual(error[0, -1], changed_error[0, -1])

    def test_one_bounded_perturbation_then_feedback(self):
        class FakeEnv:
            def __init__(self, reward_function_version):
                self.actions = []

            def set_task(self, task):
                pass

            def seed(self, seed):
                pass

            def reset(self, seed):
                self.obs = np.zeros(39)
                return self.obs.copy(), {}

            def step(self, action):
                self.actions.append(action[0])
                self.obs[0] += action[0]
                return self.obs.copy(), 0, False, len(self.actions) == self.max_path_length, {
                    "success": len(self.actions) >= 4}

            def close(self):
                observed.append(self.actions)

        def predict(obs, deterministic):
            return np.array([0.75 if obs[0] < 1.65 else 0.25, 0, 0, 0], dtype=np.float32), None

        observed = []
        clean = rollout(FakeEnv, None, 0, predict)
        delta = np.array([0.5, -0.1, 0, 0])
        self.assertEqual(bounded_action(np.array([0.75, -1, 0, 0]), delta).tolist(), [1, -1, 0, 0])
        success, applied = rollout(FakeEnv, None, 0, predict, clean=clean, timestep=1, delta=delta)
        self.assertEqual(success, 3)
        np.testing.assert_allclose(applied, [0.25, -0.1, 0, 0])
        self.assertEqual(observed[0][:4], [0.75, 0.75, 0.75, 0.25])
        self.assertEqual(observed[1], [0.75, 1.0, 0.25, 0.25])


if __name__ == "__main__":
    unittest.main()
