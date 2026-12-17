from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import torch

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

    def test_notebooks_block_an_old_offline_launcher(self):
        for name in ("GitHub_GPU.ipynb", "GitHub_GPU_seed1.ipynb"):
            notebook = json.loads((PROJECT / "colab" / name).read_text())
            form = "".join(notebook["cells"][-1]["source"]).replace("RUN_FULL = False", "RUN_FULL = True")
            run = Mock(return_value=self.root)
            namespace = dict(session={"run_gpu": run}, json=json)
            with self.subTest(notebook=name), redirect_stdout(StringIO()):
                with self.assertRaisesRegex(RuntimeError, "未加载逐阶段评估"):
                    exec(form, namespace)
                run.assert_not_called()
                namespace["session"]["prepare_evaluator"] = Mock()
                exec(form, namespace)
                run.assert_called_once_with(seed=1)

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
                result = session.run_gpu(seed=7, smoke=smoke)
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
