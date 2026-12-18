from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import torch
import yaml

from colab import session

PROJECT = session.ROOT


class ColabSessionTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name) / "repo"
        self.root.mkdir()
        for name in ("config.yaml", "evaluation.json"):
            (self.root / name).write_bytes((session.ROOT / name).read_bytes())
        root_patch = patch.object(session, "ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def test_evaluator_installs_protocol_pins_and_reuses_python(self):
        with patch.object(session.subprocess, "run") as run:
            python = session.prepare_evaluator()
            commands = [call.args[0] for call in run.call_args_list]
            self.assertIn("3.12", next(cmd for cmd in commands if "venv" in cmd))
            install = next(cmd for cmd in commands if "--torch-backend" in cmd)
            self.assertEqual(install[install.index("--python") + 1], python)
            self.assertIn("torch==2.9.1+cpu", install)
            for name, pin in json.loads((self.root / "evaluation.json").read_text())["runtime"].items():
                self.assertIn(f"{name}=={pin}", install)
            for executable in (python, Path(install[0])):
                executable.parent.mkdir(parents=True, exist_ok=True)
                executable.touch()
            run.reset_mock()
            self.assertEqual(session.prepare_evaluator(), python)
            self.assertFalse(any("venv" in call.args[0] for call in run.call_args_list))

    def test_real_notebook_uses_only_the_real_launcher(self):
        notebook = json.loads((PROJECT / "colab/GitHub_GPU.ipynb").read_text())
        form = "".join(notebook["cells"][-1]["source"])
        fm, real = Mock(), Mock()
        namespace = dict(session={"run_gpu": fm})
        with redirect_stdout(StringIO()):
            exec(form, namespace)
            form = form.replace("RUN_FULL = False", "RUN_FULL = True")
            with self.assertRaisesRegex(RuntimeError, "未加载真实轨迹"):
                exec(form, namespace)
            namespace["session"]["run_real_policies"] = real
            exec(form.replace("EVAL_WORKERS = 0", "EVAL_WORKERS = 2"), namespace)
            real.assert_called_once_with(widths=(256, 512), episodes_per_task=100, seed=0, eval_workers=2)
            smoke = form.replace("RUN_FULL = True", "RUN_FULL = False").replace("RUN_SMOKE = False", "RUN_SMOKE = True")
            smoke = smoke.replace("EPISODES_PER_TASK = 100", "EPISODES_PER_TASK = 30")
            exec(smoke.replace('POLICIES = "4x256 + 4x512"', 'POLICIES = "4x512"'), namespace)
            real.assert_called_with(widths=(512,), episodes_per_task=30, seed=0, smoke=True, eval_workers=0)
            fm.assert_not_called()

    def test_fm_notebooks_block_an_old_offline_launcher(self):
        for name in ("GitHub_GPU_FM.ipynb", "GitHub_GPU_seed1.ipynb"):
            notebook = json.loads((PROJECT / "colab" / name).read_text())
            form = "".join(notebook["cells"][-1]["source"]).replace("RUN_FULL = False", "RUN_FULL = True")
            run = Mock(return_value=self.root)
            namespace = dict(session={"run_gpu": run}, json=json)
            with self.subTest(notebook=name), redirect_stdout(StringIO()):
                with self.assertRaisesRegex(RuntimeError, "未加载逐阶段评估"):
                    exec(form, namespace)
                run.assert_not_called()
                namespace["session"]["prepare_evaluator"] = Mock()
                exec(form.replace("EVAL_WORKERS = 0", "EVAL_WORKERS = 2"), namespace)
                if name == "GitHub_GPU_FM.ipynb":
                    run.assert_called_once_with(seed=1, eval_workers=2)
                    with self.assertRaisesRegex(ValueError, "EVAL_WORKERS"):
                        exec(form.replace("EVAL_WORKERS = 0", "EVAL_WORKERS = -1"), namespace)
                else:
                    run.assert_called_once_with(seed=1)

    def test_real_width_pair_checks_splits_and_downloads_one_zip(self):
        colab = Mock()
        commands = []

        def fake_training(cmd, **kwargs):
            commands.append(cmd)
            self.assertIn("--real-per-task", cmd)
            self.assertNotIn("--fm-per-task", cmd)
            self.assertNotIn("--real-replay", cmd)
            self.assertEqual(cmd[cmd.index("--seed") + 1], "3")
            width = int(cmd[cmd.index("--policy-width") + 1])
            out = self.root / "outputs" / cmd[cmd.index("--run") + 1]
            self.assertIn(f"100-4x{width}-seed3", out.name)
            preset = yaml.safe_load((self.root / cmd[cmd.index("--config") + 1]).read_text())
            self.assertEqual((preset["current_budget"], preset["replay_budget"]), (100, 100))
            (out / "evaluation").mkdir(parents=True)
            cfg = dict(real_per_task=True, real_replay=True, bc=dict(hidden_dim=width),
                       tasks=["a", "b"], stages=2, seed=3, current_budget=100, replay_budget=100)
            (out / "config.json").write_text(json.dumps(cfg))
            (out / "complete.json").write_text("{}")
            for stage, task in enumerate(cfg["tasks"]):
                folder = out / f"stage_{stage}_{task}"
                folder.mkdir()
                split = dict(train_ids=list(range(80)), validation_ids=list(range(80, 100)))
                report = dict(real_replay=True, replay={"a": dict(source="sac_episodes", units=100)} if stage else {},
                              splits=dict.fromkeys(cfg["tasks"][:stage + 1], split),
                              bc=dict(actual_gradient_updates=stage + 1))
                (folder / "report.json").write_text(json.dumps(report))
            rate = 0.8 if width == 256 else 0.9
            matrix = dict(tasks=cfg["tasks"], R=[[1.0, None], [rate, 1.0]],
                          metrics_by_stage={"1": dict(average_performance=(1 + rate) / 2, forgetting=(1 - rate) / 2)})
            (out / "evaluation/success-matrix.json").write_text(json.dumps(matrix))
            proc = Mock(stdout=[], wait=Mock(return_value=0))
            return nullcontext(proc)

        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "get_device_name", return_value="test"),
              patch.object(session.subprocess, "check_output", side_effect=["abcdefgh", ""] * 2),
              patch.object(session, "prepare_evaluator", return_value="python"),
              patch.object(session.subprocess, "Popen", side_effect=fake_training),
              patch.dict(sys.modules, {"google.colab": colab}), redirect_stdout(StringIO())):
            runs = session.run_real_policies(seed=3, episodes_per_task=100)
            self.assertEqual(len(commands), 2)
            self.assertEqual(list(runs), [256, 512])
            colab.files.download.assert_called_once()
            with ZipFile(colab.files.download.call_args.args[0]) as archive:
                comparison = json.loads(archive.read("comparison.json"))
                self.assertEqual(comparison["episodes_per_task"], 100)
                self.assertEqual(set(comparison["policies"]), {"256", "512"})
                self.assertAlmostEqual(comparison["ap_512_minus_256_percentage_points"], 5)
                for run in runs.values():
                    self.assertIn(f"outputs/{run.name}/evaluation/success-matrix.json", archive.namelist())
            config = runs[512] / "config.json"
            config.write_text(json.dumps({**json.loads(config.read_text()), "seed": 4}))
            with self.assertRaisesRegex(ValueError, "不一致"):
                session.compare_real_runs(runs)

    def test_stopping_colab_targets_the_training_process_group(self):
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "get_device_name", return_value="test"),
              patch.object(session.subprocess, "check_output", side_effect=["abcdefgh", ""]),
              patch.object(session, "prepare_evaluator", return_value="python"),
              patch.object(session.subprocess, "Popen") as popen,
              patch.object(session.os, "killpg") as stop, redirect_stdout(StringIO())):
            proc = popen.return_value.__enter__.return_value
            proc.stdout.__iter__.side_effect = KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                session.run_gpu(eval_workers=2)
            self.assertTrue(popen.call_args.kwargs["start_new_session"])
            stop.assert_called_once_with(proc.pid, signal.SIGTERM)

    def test_run_streams_matrices_and_downloads_evaluation(self):
        evaluator = self.root / ".venv-colab-eval/bin/python"
        colab = Mock()
        for smoke in (True, False):
            output = StringIO()
            with (self.subTest(smoke=smoke), patch.object(torch.cuda, "is_available", return_value=True),
                  patch.object(torch.cuda, "get_device_name", return_value="test"),
                  patch.object(session.subprocess, "check_output", side_effect=["abcdefgh", ""]),
                  patch.object(session, "prepare_evaluator", return_value=evaluator),
                  patch.object(session.subprocess, "Popen") as popen,
                  patch.dict(sys.modules, {"google.colab": colab}), redirect_stdout(output)):
                def lines():
                    cmd = popen.call_args.args[0]
                    self.assertNotIn("--offline", cmd)
                    self.assertEqual(cmd[cmd.index("--eval-python") + 1], str(evaluator))
                    self.assertEqual(cmd[cmd.index("--seed") + 1], "7")
                    if smoke:
                        self.assertNotIn("--eval-workers", cmd)  # Compatible with the pinned notebook.
                    else:
                        self.assertEqual(cmd[cmd.index("--eval-workers") + 1], "2")
                    self.assertIn("--fm-per-task", cmd)
                    self.assertEqual("--smoke" in cmd, smoke)
                    out = self.root / "outputs" / cmd[cmd.index("--run") + 1]
                    (out / "evaluation").mkdir(parents=True)
                    for stage in range(2 if smoke else 5):
                        yield f"R matrix — stage {stage}\n"
                        self.assertIn(f"R matrix — stage {stage}", output.getvalue())
                        (out / "evaluation" / f"stage-{stage}.json").write_text("{}")
                    matrix = dict(tasks=["hammer-v3", "push-wall-v3"], R=[[1.0, None], [0.98, 0.72]])
                    (out / "evaluation/success-matrix.json").write_text(json.dumps(matrix))
                    (out / "complete.json").write_text("{}")

                proc = popen.return_value.__enter__.return_value
                proc.stdout = lines()
                proc.wait.return_value = 0
                result = session.run_gpu(seed=7, smoke=smoke, eval_workers=0 if smoke else 2)
                self.assertIn("已启用逐阶段评估", output.getvalue())
                self.assertIn("最终成功率 hammer-v3 98.0%  push-wall-v3 72.0%", output.getvalue())
                if smoke:
                    colab.files.download.assert_not_called()
                else:
                    colab.files.download.assert_called_once()
                    with ZipFile(colab.files.download.call_args.args[0]) as zipfile:
                        names = zipfile.namelist()
                        for file in ("stage-0.json", "stage-4.json", "success-matrix.json"):
                            self.assertIn(f"outputs/{result.name}/evaluation/{file}", names)
