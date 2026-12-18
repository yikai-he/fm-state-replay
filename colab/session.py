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
from zipfile import ZIP_DEFLATED, ZipFile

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


def run_gpu(*, seed=0, smoke=False, eval_workers=0, real_policy_width=None, episodes_per_task=30):
    """Keep the original FM invocation for existing notebooks. Real runs are bundled together below."""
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
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    packages = ["torch", "numpy", "scipy"]
    if real_policy_width is None:
        prefix = "smoke" if smoke else "cw5-expert-fm-per-task"
        replay = ["--fm-per-task"]
        packages.append("torchdiffeq")
    else:
        if type(episodes_per_task) is not int or not 2 <= episodes_per_task <= 200:
            raise ValueError("每任务轨迹总数必须是 2 到 200 之间的整数。")
        if "policy" in cfg:
            raise ValueError("对照实验需要确定性策略。")
        cfg["current_budget"] = cfg["replay_budget"] = episodes_per_task
        prefix = ("smoke" if smoke else "cw5-expert") + f"-real-per-task-{episodes_per_task}-4x{real_policy_width}"
        replay = ["--real-per-task", "--policy-width", str(real_policy_width)]
    eval_python = prepare_evaluator()
    cfg["device"] = "cuda"
    (ROOT / ".colab-gpu.yaml").write_text(yaml.safe_dump(cfg))
    name = f"{prefix}-seed{seed}-{commit[:8]}-{time.time_ns()}"
    out = ROOT / "outputs" / name
    runtime = dict(commit=commit, gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                   **{key: version(key) for key in packages})
    print(runtime, "\n", out, flush=True)
    print("已启用逐阶段评估，每个 Stage 结束后打印任务成功率和累计 R 矩阵。", flush=True)
    # train.py waits for evaluate.py to print the cumulative R matrix before advancing.
    cmd = [sys.executable, "-Bu", "train.py", "--config", ".colab-gpu.yaml", "--run", name,
           "--seed", str(seed), *replay, "--eval-python", str(eval_python)]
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
    if not smoke and real_policy_width is None:
        from google.colab import files
        path = shutil.make_archive(str(ROOT.parent / name), "zip", ROOT, "outputs/" + name)
        files.download(path)
    return out


def compare_real_runs(runs):
    """Check that the policy width is the only setting that differs between runs."""
    reference = None
    results = {}
    for width, out in runs.items():
        cfg = json.loads((out / "config.json").read_text())
        if (not cfg.get("real_per_task") or not cfg.get("real_replay") or "generator" in cfg
                or cfg["bc"].pop("hidden_dim") != width):
            raise ValueError(f"Unexpected real policy configuration in {out}")
        count = cfg["current_budget"]
        if cfg["replay_budget"] != count:
            raise ValueError("每个旧任务应保留首次抽取的全部轨迹。")
        nval = max(1, round(count * 0.2))
        splits, updates = {}, []
        for stage, task in enumerate(cfg["tasks"][:cfg["stages"]]):
            report = json.loads((out / f"stage_{stage}_{task}/report.json").read_text())
            splits[task] = report["splits"][task]
            if (report["splits"] != splits or not report.get("real_replay")
                    or len(splits[task]["train_ids"]) != count - nval or len(splits[task]["validation_ids"]) != nval
                    or set(report["replay"]) != set(cfg["tasks"][:stage])
                    or any(row["source"] != "sac_episodes" or row["units"] != count
                           for row in report["replay"].values())):
                raise ValueError(f"Real trajectories changed at stage {stage} in {out}")
            updates.append(report["bc"]["actual_gradient_updates"])
        if reference is not None and reference != (cfg, splits, updates):
            raise ValueError("两组设置、轨迹划分或更新次数不一致，已停止比较。")
        reference = (cfg, splits, updates)
        matrix = json.loads((out / "evaluation/success-matrix.json").read_text())
        metrics = matrix["metrics_by_stage"][str(cfg["stages"] - 1)]
        results[width] = dict(run=out.name, **metrics,
                              final_success=dict(zip(matrix["tasks"], matrix["R"][-1], strict=True)))
        print(f"4×{width}  最终 AP {metrics['average_performance']:.1%}  遗忘率 {metrics['forgetting']:.1%}")
    summary = dict(policies=results)
    if len(results) == 2:
        delta = 100 * (results[512]["average_performance"] - results[256]["average_performance"])
        summary["ap_512_minus_256_percentage_points"] = delta
        print(f"最终 AP 差值（512 − 256）{delta:+.2f} 个百分点")
    return summary


def run_real_policies(*, widths=(256, 512), episodes_per_task=30, seed=0, smoke=False, eval_workers=0):
    """Train each width from scratch with the same real SAC episodes and evaluation bank."""
    if widths not in ((256,), (512,), (256, 512)):
        raise ValueError("请选择 4×256、4×512 或两者对照。")
    runs = {width: run_gpu(seed=seed, smoke=smoke, eval_workers=eval_workers,
                           real_policy_width=width, episodes_per_task=episodes_per_task)
            for width in widths}
    summary = compare_real_runs(runs)
    if not smoke:
        from google.colab import files
        label = "-".join(f"4x{w}" for w in widths)
        path = ROOT.parent / f"cw5-real-per-task-{episodes_per_task}-{label}-seed{seed}-{time.time_ns()}.zip"
        with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
            archive.writestr("comparison.json", json.dumps(dict(seed=seed, episodes_per_task=episodes_per_task, **summary), indent=2))
            for out in runs.values():
                for file in out.rglob("*"):
                    if file.is_file():
                        archive.write(file, file.relative_to(ROOT))
        print("实验结果", path)
        files.download(str(path))
    return runs
