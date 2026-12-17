from contextlib import redirect_stdout
from importlib.metadata import PackageNotFoundError, version
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import torch

from artifacts import PROJECT, file_hash
from data import CONTRACT
import evaluate
from policy import StochasticGeneralPolicy
import train


PROTOCOL = json.loads((PROJECT / "evaluation.json").read_text())


def has_simulator():
    try:
        return all(version(name) == pin for name, pin in PROTOCOL["runtime"].items())
    except PackageNotFoundError:
        return False


class EvaluationTests(unittest.TestCase):
    def test_worker_count_respects_quota_affinity_and_episode_count(self):
        with (patch.object(evaluate.os, "sched_getaffinity", create=True, return_value=set(range(8))),
              patch.object(Path, "read_text", return_value="200000 100000") as quota):
            self.assertEqual(evaluate.worker_count(0, 50), 2)
            self.assertEqual(evaluate.worker_count(3, 50), 3)
            self.assertEqual(evaluate.worker_count(4, 1), 1)
            quota.return_value = "max 100000"
            self.assertEqual(evaluate.worker_count(0, 50), 4)
            evaluate.os.sched_getaffinity.return_value = {0}
            self.assertEqual(evaluate.worker_count(0, 50), 1)
        with self.assertRaises(ValueError):
            evaluate.worker_count(-1, 50)

    def test_env_reused_across_policies_and_closed_on_error(self):
        with (patch.object(evaluate, "_task_environment") as make_env,
              patch.object(evaluate, "_load_policy", side_effect=["old", "new"]) as load,
              patch.object(evaluate, "_rollout_episodes", side_effect=[[], [], ValueError("reset")]) as roll):
            make_env.return_value.__enter__.return_value = ("env", "bank")
            with self.assertRaisesRegex(ValueError, "reset"), evaluate.RolloutPool(1) as pool:
                for stage in (0, 0, 1):
                    pool.local.rollout((stage,), "hammer-v3", 0, {}, 81000, range(1), None)
            make_env.assert_called_once()
            make_env.return_value.__exit__.assert_called_once()
            self.assertEqual(load.call_args_list, [call(0), call(1)])
            self.assertEqual([c.args[2] for c in roll.call_args_list], ["old", "old", "new"])

    def test_one_evaluator_forwards_each_matrix_and_stops_on_missing_ack(self):
        args = SimpleNamespace(run="test", eval_python="python", eval_workers=2)
        log = StringIO()
        with patch.object(train.subprocess, "Popen") as popen, redirect_stdout(log):
            proc = popen.return_value.__enter__.return_value
            proc.stdout = iter(["matrix 0\n", "STAGE_DONE 0\n", "matrix 1\n"])
            proc.stdin = StringIO()
            proc.wait.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "stage 1"), train.stage_evaluator(args) as submit:
                submit(0)
                self.assertEqual(log.getvalue(), "matrix 0\n")
                submit(1)
            popen.assert_called_once()
            self.assertEqual(proc.stdin.getvalue(), "0\n1\n")
            self.assertIn("--stage-stream", popen.call_args.args[0])

    @unittest.skipUnless(has_simulator(), "requires the pinned CPU simulator")
    def test_uneven_process_split_matches_stochastic_rollout(self):
        tasks = tuple(PROTOCOL["tasks"])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            policy = StochasticGeneralPolicy(tasks).eval()
        spec = PROTOCOL["environments"][tasks[0]]
        seed = PROTOCOL["evaluation"]["seed"]
        expected = evaluate.rollout_task(policy, tasks[0], 0, spec, seed, 3, action_seed_base=123)
        with TemporaryDirectory() as work, evaluate.RolloutPool(2) as pool:
            path = Path(work) / "policy.pt"
            policy.save(path, {"stage": 0, "data_contract": CONTRACT})
            checkpoint = (path, file_hash(path), policy.policy_type, tasks, 0, "stochastic")
            actual = pool.evaluate(checkpoint, tasks[0], 0, spec, seed, 3, 123)
            self.assertEqual(actual, expected)
            self.assertEqual([row["action_seed"] for row in actual["per_episode"]], [123, 124, 125])
