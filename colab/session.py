"""Colab helpers reloaded by the notebook's Git sync cell."""

from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATA = "expert-trajectories"
DATA_SHA256 = "b33b6518f79740f81a8e1bbd995ac3896988488dab8b5cf2fec27b0239c1b6c8"


def prepare_data(archive=None):
    """Reuse the local library, or import the private CW5 archive once per runtime."""
    target = ROOT / DATA
    if not target.exists():
        if archive is None:
            from google.colab import files
            uploaded = files.upload()
            if len(uploaded) != 1:
                raise ValueError("Select only cw5-data.zip")
            archive = next(iter(uploaded))
        archive = Path(archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != DATA_SHA256:
            raise ValueError("Expected the matching cw5-data.zip")
        with tempfile.TemporaryDirectory(dir=ROOT) as temp, ZipFile(archive) as z:
            z.extractall(temp)
            (Path(temp) / DATA).rename(target)
    manifest = json.loads((target / "datasets.json").read_text())
    for task, entry in manifest["tasks"].items():
        for key, digest in (("archive", "sha256"), ("report", "report_sha256")):
            if hashlib.sha256((target / entry[key]).read_bytes()).hexdigest() != entry[digest]:
                raise ValueError(f"Invalid {task} {key}")
    print("CW5 data ready", target)


def prepare_evaluator():
    """Keep the benchmark's Python and NumPy separate from Colab's GPU environment."""
    tools = ROOT / ".venv-colab-tools"
    uv = tools / "bin" / "uv"
    env = ROOT / ".venv-colab-eval"
    python = env / "bin" / "python"
    packages = json.loads((ROOT / "evaluation.json").read_text())["runtime"]
    print("Preparing CPU evaluation environment (Python 3.12, MetaWorld, MuJoCo)...", flush=True)
    if not uv.is_file():
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps",
                        "--target", str(tools), "uv==0.9.18"], check=True)
    if not python.is_file():
        subprocess.run([uv, "venv", "--python", "3.12", env], check=True)
    # This also checks the cached environment when the notebook is reused for another seed.
    subprocess.run([uv, "pip", "install", "--quiet", "--python", python, "--torch-backend", "cpu",
                    "torch==2.9.1+cpu", *(f"{name}=={pin}" for name, pin in packages.items())], check=True)
    subprocess.run([python, "-B", "-c", "import evaluate, gymnasium, metaworld, mujoco, scipy"],
                   cwd=ROOT, check=True)
    return python


def run_gpu(*, seed=0, smoke=False, eval_workers=0):
    import torch
    import yaml
    from importlib.metadata import version

    if type(eval_workers) is not int or eval_workers < 0:
        raise ValueError("EVAL_WORKERS 必须是非负整数。")
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=ROOT):
        raise RuntimeError("Tracked files have local edits. Commit or reconcile them before training.")
    eval_python = prepare_evaluator()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg["device"] = "cuda"
    (ROOT / ".colab-gpu.yaml").write_text(yaml.safe_dump(cfg))
    prefix = "smoke" if smoke else "cw5-expert-fm-per-task"
    name = f"{prefix}-seed{seed}-{commit[:8]}-{time.time_ns()}"
    out = ROOT / "outputs" / name
    runtime = dict(commit=commit, gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                   **{key: version(key) for key in ("torch", "numpy", "scipy", "torchdiffeq")})
    print(runtime, "\n", out, flush=True)
    print("已启用逐阶段评估，每个 Stage 结束后打印任务成功率和累计 R 矩阵。", flush=True)
    # train.py waits for evaluate.py to print the cumulative R matrix before advancing.
    cmd = [sys.executable, "-Bu", "train.py", "--config", ".colab-gpu.yaml", "--run", name,
           "--seed", str(seed), "--fm-per-task", "--eval-python", str(eval_python)]
    # The pinned 8b4681b3 notebook loads this helper with its original serial train.py.
    if eval_workers:
        cmd.extend(["--eval-workers", str(eval_workers)])
    if smoke:
        cmd.append("--smoke")
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, start_new_session=True) as proc:
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
            status = proc.wait()
        except BaseException:
            # Stopping the Colab cell must also stop the evaluator and its CPU workers.
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            raise
        if status:
            raise subprocess.CalledProcessError(status, cmd)
    (out / "gpu-runtime.json").write_text(json.dumps(runtime, indent=2))
    print((out / "complete.json").read_text())
    matrix_path = out / "evaluation" / "success-matrix.json"
    matrix = json.loads(matrix_path.read_text())
    final = zip(matrix["tasks"], matrix["R"][-1], strict=True)
    print("最终成功率", "  ".join(f"{task} {rate:.1%}" for task, rate in final), flush=True)
    print("Saved R matrix", matrix_path, flush=True)
    if not smoke:
        from google.colab import files
        path = shutil.make_archive(str(ROOT.parent / name), "zip", ROOT, "outputs/" + name)
        files.download(path)
    return out
