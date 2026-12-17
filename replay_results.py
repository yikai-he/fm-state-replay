"""Summarize the continual replay benchmark with the project's signed forgetting metrics."""

import json

import numpy as np

from artifacts import write_json
from evaluate import success_matrix
from weighted_bc import write_csv

LABELS = ("No replay", "Uniform", "Post-success", "Action difference", "APE", "Phase-shuffled APE")
COLORS = ("#667583", "#2166a5", "#b56421", "#168477", "#7041a0", "#b44159")
FINAL_METRICS = ("average_performance", "forgetting", "forgetting_historical_only", "current_success",
                 "mean_acquisition_success", "mean_episode_return", "bc_seconds", "memory_rows", "memory_array_bytes")
STAGE_METRICS = ("average_performance", "forgetting", "forgetting_historical_only", "current_success",
                 "mean_episode_return", "bc_seconds", "current_rows", "replay_rows", "memory_rows", "memory_array_bytes")


def mean_sd(values):
    values = [value for value in values if value is not None]
    return (dict(mean=float(np.mean(values)), std=float(np.std(values, ddof=1))) if len(values) > 1
            else dict(mean=values[0] if values else None, std=None))


def statistics(rows, metrics):
    return {metric: mean_sd([row[metric] for row in rows]) for metric in metrics}


def flat_stats(summary):
    return {f"{m}_{stat}": value for m, stats in summary.items() for stat, value in stats.items()}


def plot_results(output, tasks, methods, stage_summary, task_summary, final):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    task_labels = [task.removesuffix("-v3").replace("-", " ").title() for task in tasks]
    x = np.arange(len(tasks))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for method, label, color in zip(methods, LABELS, COLORS, strict=True):
        series = [row for row in stage_summary if row["method"] == method]
        means = 100 * np.array([row["average_performance_mean"] for row in series])
        sd = 100 * np.array([row["average_performance_std"] for row in series])
        ax.plot(x, means, marker="o", color=color, label=label)
        ax.fill_between(x, means - sd, means + sd, color=color, alpha=0.07)
    ax.set_xticks(x, task_labels)
    ax.set_ylabel("Average performance (%)")
    ax.set_xlabel("New task at each stage")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncols=2, frameon=False, loc="lower left")
    fig.savefig(output / "stage-average-performance.png", dpi=160)
    plt.close(fig)

    end = [row for row in task_summary if row["stage"] == len(tasks) - 1]
    values = np.array([row["success_rate_mean"] for row in end]).reshape(len(methods), len(tasks)) * 100
    errors = np.array([row["success_rate_std"] for row in end]).reshape(values.shape) * 100
    fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    color = ax.imshow(values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for (row, col), score in np.ndenumerate(values):
        ax.text(col, row, f"{score:.1f} ± {errors[row, col]:.1f}", ha="center", va="center",
                color="white" if score > 58 else "#122b3d", fontsize=9)
    ax.set_xticks(x, task_labels)
    ax.set_yticks(np.arange(len(methods)), LABELS)
    ax.set_title("Final success by task (%)", loc="left")
    fig.colorbar(color, ax=ax, shrink=0.85)
    fig.savefig(output / "final-task-success.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained", sharey=True)
    y = np.arange(len(methods))
    for ax, metric, name in zip(axes, ("average_performance", "forgetting"),
                                ("Average performance (%)", "Signed average forgetting (pp)"), strict=True):
        means = [100 * final[method][metric]["mean"] for method in methods]
        sd = [100 * final[method][metric]["std"] for method in methods]
        ax.barh(y, means, xerr=sd, color=COLORS, alpha=0.84, capsize=3)
        ax.set_yticks(y, LABELS)
        ax.set_xlabel(name)
        ax.axvline(0, color="#52636f", linewidth=0.8)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.suptitle("Final Sawyer performance and forgetting | Mean ± sample SD")
    fig.savefig(output / "final-performance-forgetting.png", dpi=160)
    plt.close(fig)


def summarize(output, tasks, methods, seeds):
    # Import here so spawned training/evaluation workers never load the reporting module.
    from continual_weighted_replay import checkpoint

    n = len(tasks)
    stage_runs, task_runs, finals, matrices = [], [], [], {}
    memories = [json.loads((output / f"memory-{stage}.json").read_text()) for stage in range(n)]
    for method in methods:
        matrices[method] = {}
        for seed in seeds:
            paths = [checkpoint(output, method, seed, stage) for stage in range(n)]
            evaluations = [json.loads(path.with_name("evaluation.json").read_text()) for path in paths]
            matrix = success_matrix(tasks, evaluations, n)
            rates = matrix["R"]
            matrices[method][str(seed)] = matrix
            total_bc_seconds = 0.0
            for stage, (path, evaluation) in enumerate(zip(paths, evaluations, strict=True)):
                fit = json.loads(path.with_name("fit.json").read_text())
                total_bc_seconds += fit["bc_seconds"]
                retained = memories[stage][str(seed)]["after_fit"] if method != "no-replay" else dict(rows=0, array_bytes=0)
                returns = []
                for i, task in enumerate(tasks[:stage + 1]):
                    result = evaluation["results"][task]
                    returns.append(result["mean_episode_return"])
                    task_runs.append(dict(method=method, seed=seed, stage=stage, task=task,
                                          success_rate=rates[stage][i], mean_episode_return=returns[-1],
                                          forgetting=rates[i][i] - rates[stage][i]))
                row = dict(method=method, seed=seed, stage=stage, new_task=tasks[stage],
                           current_success=rates[stage][stage], mean_episode_return=float(np.mean(returns)),
                           **matrix["metrics_by_stage"][str(stage)], bc_seconds=fit["bc_seconds"],
                           current_rows=fit["current_rows"], replay_rows=fit["replay_rows"], memory_rows=retained["rows"],
                           memory_array_bytes=retained["array_bytes"], updates=fit["updates"])
                stage_runs.append(row)
            finals.append(dict(row, bc_seconds=total_bc_seconds,
                               mean_acquisition_success=float(np.mean([rates[i][i] for i in range(n)]))))

    stage_summary, task_summary, final = [], [], {}
    for method in methods:
        final[method] = statistics([r for r in finals if r["method"] == method], FINAL_METRICS)
        for stage, new_task in enumerate(tasks):
            stage_rows = [r for r in stage_runs if r["method"] == method and r["stage"] == stage]
            stage_summary.append(dict(method=method, stage=stage, new_task=new_task,
                                      **flat_stats(statistics(stage_rows, STAGE_METRICS))))
            for task in tasks[:stage + 1]:
                task_rows = [r for r in task_runs if r["method"] == method and r["stage"] == stage and r["task"] == task]
                task_summary.append(dict(method=method, stage=stage, task=task, **flat_stats(statistics(
                    task_rows, ("success_rate", "forgetting", "mean_episode_return")))))
    write_csv(output / "stage-runs.csv", stage_runs)
    write_csv(output / "stage-results.csv", stage_summary)
    write_csv(output / "stage-task-results.csv", task_summary)
    write_csv(output / "final-results.csv", [dict(method=m, **flat_stats(final[m])) for m in methods])
    pairs = {}
    for other in ("uniform", "post-success", "action-difference", "phase-shuffled-ape"):
        left = [r for r in finals if r["method"] == "ape"]
        right = [r for r in finals if r["method"] == other]
        pairs[other] = {m: [100 * (a[m] - b[m]) for a, b in zip(left, right, strict=True)]
                        for m in ("average_performance", "forgetting", "forgetting_historical_only", "current_success",
                                  "mean_acquisition_success")}
    by_cell = {(row["method"], row["stage"], row["task"]): row for row in task_summary}
    seed_summary_matrices = {
        method: {stat: [[by_cell[method, stage, task][f"success_rate_{stat}"] if i <= stage else None
                         for i, task in enumerate(tasks)] for stage in range(n)] for stat in ("mean", "std")}
        for method in methods
    }
    write_json(output / "results.json", dict(tasks=tasks, seeds=seeds, final=final, seed_matrices=matrices,
                                             seed_summary_matrices=seed_summary_matrices,
                                             paired_ape_minus_other_pp=pairs))
    plot_results(output, tasks, methods, stage_summary, task_summary, final)
