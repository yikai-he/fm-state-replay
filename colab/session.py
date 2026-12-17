"""Colab helpers reloaded by the notebook's Git sync cell."""

import hashlib
import json
from pathlib import Path
import shutil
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


def run_gpu(*, seed=0, smoke=False):
    import torch
    import yaml
    from importlib.metadata import version

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=ROOT):
        raise RuntimeError("Tracked files have local edits. Commit or reconcile them before training.")
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg["device"] = "cuda"
    (ROOT / ".colab-gpu.yaml").write_text(yaml.safe_dump(cfg))
    prefix = "smoke" if smoke else "cw5-expert-fm-per-task"
    name = f"{prefix}-seed{seed}-{commit[:8]}-{time.time_ns()}"
    out = ROOT / "outputs" / name
    runtime = dict(commit=commit, gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                   **{key: version(key) for key in ("torch", "numpy", "scipy", "torchdiffeq")})
    print(runtime, "\n", out, flush=True)
    cmd = [sys.executable, "-Bu", "train.py", "--config", ".colab-gpu.yaml", "--run", name,
           "--seed", str(seed), "--fm-per-task", "--offline"]
    if smoke:
        cmd.append("--smoke")
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
            status = proc.wait()
        except BaseException:
            proc.kill()
            raise
        if status:
            raise subprocess.CalledProcessError(status, cmd)
    (out / "gpu-runtime.json").write_text(json.dumps(runtime, indent=2))
    print((out / "complete.json").read_text())
    if not smoke:
        from google.colab import files
        path = shutil.make_archive(str(ROOT.parent / name), "zip", ROOT, "outputs/" + name)
        print("../continual-learning/.venv/bin/python -B evaluate.py --run", name)
        files.download(path)
    return out
