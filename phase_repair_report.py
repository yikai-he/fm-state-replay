"""Tables and figures for the paired Stage 4 repair runs."""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from artifacts import write_json
from phase_repair import EVENTS, METHODS, SEEDS, STAGE, load_json
from relational_skill import PHASES
from replay_results import mean_sd
from weighted_bc import write_csv

LABELS = ("FM Baseline", "Random Repair", "Tool-use Repair", "Maintenance Repair")
COLORS = ("#566478", "#419ab2", "#cc7449", "#6e8d55")
EVENT_LABELS = ("Approach", "Lift proxy", "Nail advancement", "Tool use", "Maintenance")


def tidy_stats(rows, metrics, *, by):
    indices = sorted(set(tuple(row[k] for k in by) for row in rows))
    result = []
    for group in indices:
        subset = [row for row in rows if tuple(row[k] for k in by) == group]
        for key in metrics:
            values = [row[key] for row in subset]
            result.append(dict(zip(by, group), metric=key, n=sum(v is not None for v in values), **mean_sd(values)))
    return result


def paired_rows(rows, metrics, *, by=(), references=METHODS[:2], methods=None):
    index = {(row["method"], row["seed"], *(row[k] for k in by)): row for row in rows}
    pairs = []
    for row in rows:
        if methods is not None and row["method"] not in methods:
            continue
        group = {k: row[k] for k in by}
        for reference in references:
            if reference == row["method"] or row["method"] == METHODS[0]:
                continue
            other = index[(reference, row["seed"], *group.values())]
            pairs.append(dict(method=row["method"], reference=reference, seed=row["seed"], **group, **{
                key: row[key] - other[key] if row[key] is not None and other[key] is not None else None
                for key in metrics}))
    return pairs


def finish_figure(fig, output, filename):
    fig.savefig(output / filename, dpi=175, bbox_inches="tight")
    plt.close(fig)


def overall_plot(output, rows, hammer, *, arms=None, current=None, filename="overall.png"):
    if arms is None:
        arms = tuple(zip(METHODS, ("FM", "Random", "Tool", "Maint."), COLORS, strict=True))
    metrics = ["average_performance", "forgetting", hammer]
    titles = ["Final average performance", "Average forgetting", "Hammer success"]
    if current is None:
        fig, axes = plt.subplots(1, 3, figsize=(10, 4), layout="constrained")
    else:
        fig, axes = plt.subplots(2, 2, figsize=(8.5, 6), layout="constrained")
        metrics.append(current)
        titles.append("Stick Pull success")
    for ax, metric, title in zip(axes.flat, metrics, titles, strict=True):
        for x, (method, _, color) in enumerate(arms):
            values = [100 * row[metric] for row in rows if row["method"] == method]
            stats = mean_sd(values)
            ax.bar(x, stats["mean"], color=color, alpha=.8, yerr=stats["std"], capsize=3)
            ax.scatter(x + np.linspace(-.11, .11, len(values)), values, s=12, color="#1e252f", zorder=3)
        ax.set(title=title, ylabel="Percent" if metric != "forgetting" else "Percentage points",
               xticks=range(len(arms)), xticklabels=[label for _, label, _ in arms])
        ax.grid(axis="y", alpha=.2)
    finish_figure(fig, output, filename)


def phase_plot(output, rows, *, arms=None):
    if arms is None:
        arms = tuple(zip(METHODS, LABELS, COLORS, strict=True))
    fig, ax = plt.subplots(figsize=(9, 4.1), layout="constrained")
    width = .8 / len(arms)
    for i, (method, label, color) in enumerate(arms):
        grouped = [[100 * row["completion_rate"] for row in rows if row["method"] == method and row["phase"] == phase]
                   for phase in EVENTS]
        ax.bar(np.arange(len(EVENTS)) + (i - (len(arms) - 1) / 2) * width, np.mean(grouped, axis=1), width,
               yerr=np.std(grouped, axis=1, ddof=1), capsize=2, label=label, color=color)
    ax.set(xticks=range(len(EVENTS)), xticklabels=EVENT_LABELS, ylabel="Completion (%)", ylim=(0, 110))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=len(arms), frameon=False)
    ax.grid(axis="y", alpha=.2)
    finish_figure(fig, output, "hammer-phases.png")


def replay_plot(output):
    with (output / "replay-quality.csv").open(newline="") as stream:
        quality = {(r["method"], r["phase"]): r for r in csv.DictReader(stream)}
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.8, 3.8), layout="constrained")
    width = .19
    for ax, metric, title in zip(axes, ("median_d", "p90_d"), ("Median D", "90th percentile D"), strict=True):
        for j, method in enumerate(METHODS):
            ax.bar(np.arange(len(PHASES)) + (j - 1.5) * width,
                   [float(quality[method, phase][metric]) for phase in PHASES], width,
                   color=COLORS[j], label=LABELS[j])
        ax.set(title=title, xticks=range(len(PHASES)), xticklabels=("Approach", "Lift proxy", "Tool use", "Maintenance"))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Snapshot relational deviation")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    finish_figure(fig, output, "replay-quality.png")


def paired_examples(output, evaluations, hammer):
    random, tool = METHODS[1:3]
    matches = {}
    for seed in SEEDS:
        left, right = [evaluations[method, seed]["results"][hammer]["per_episode"] for method in (random, tool)]
        for a, b in zip(left, right, strict=True):
            key = (a["configuration_index"], a["configuration_sha256"], a["reset_seed"])
            if key != (b["configuration_index"], b["configuration_sha256"], b["reset_seed"]):
                raise ValueError("Plot requires paired environment configurations and reset seeds")
            outcome = (a["episode_success"], b["episode_success"])
            matches.setdefault(outcome, dict(seed=seed, configuration_index=key[0], configuration_sha256=key[1],
                                              reset_seed=key[2], random_success=outcome[0], tool_success=outcome[1]))
    # First in (seed, configuration) order for each of the two opposite outcomes, with shared cases as fallbacks.
    cases = [matches[key] for key in ((False, True), (True, False), (False, False), (True, True)) if key in matches][:2]
    write_json(output / "paired-examples.json", dict(
        methods=(random, tool), cases=cases,
        selection="Take the first pair in seed and configuration order within each outcome. "
                  "Keep up to two cases, prioritizing tool-only success, random-only success, shared failure, then shared success."))
    fig, axes = plt.subplots(3, len(cases), figsize=(4.5 * len(cases), 6.4), squeeze=False,
                             sharex=True, sharey="row", layout="constrained")
    for col, case in enumerate(cases):
        seed, i = case["seed"], case["configuration_index"]
        for j, method in enumerate((random, tool)):
            with np.load(output / method / str(seed) / "hammer-rollouts.npz") as trace:
                nail = trace["nail_position"][i, :, 1]
                times = trace["times"][i]
                for row, y in enumerate((trace["handle_distance"][i], trace["hammer_position"][i, :, 2], nail - nail[0])):
                    ax = axes[row, col]
                    line, = ax.plot(trace["state_timestep"], 100 * y, color=COLORS[j + 1], label=LABELS[j + 1])
                    for phase, marker in enumerate(("o", "^", "s", "*")):
                        if times[phase] >= 0:
                            ax.scatter(times[phase], 100 * y[times[phase]], marker=marker, s=26, color=line.get_color())
        axes[0, col].set_title(f"Seed {seed}, configuration {i}\nRandom {'✓' if case['random_success'] else '✗'}"
                               f"  ·  Tool {'✓' if case['tool_success'] else '✗'}", fontsize=10)
        axes[-1, col].set_xlabel("State timestep")
    for row, name in enumerate(("TCP–handle distance (cm)", "Hammer height (cm)", "Nail travel (cm)")):
        axes[row, 0].set_ylabel(name)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False,
               title="○ approach   △ lift   □ nail advancement   ★ first success")
    finish_figure(fig, output, "paired-examples.png")


def collect_results(locations, tasks):
    overall, phases, evaluations = [], [], {}
    for method, root in locations.items():
        for seed in SEEDS:
            directory = root / method / str(seed)
            evaluation = load_json(directory / "evaluation.json")
            fit = load_json(directory / "fit.json")
            evaluations[method, seed] = evaluation
            metrics = evaluation["matrix"]["metrics_by_stage"][str(STAGE)]
            by_task = evaluation["results"]
            overall.append(dict(method=method, seed=seed, **metrics,
                                **{task: by_task[task]["episode_success_rate"] for task in tasks},
                                mean_episode_return=float(np.mean([by_task[task]["mean_episode_return"] for task in tasks])),
                                **{f"return_{task}": by_task[task]["mean_episode_return"] for task in tasks},
                                hammer_final_step_success_rate=by_task[tasks[0]]["final_step_success_rate"],
                                hammer_success_dropout=evaluation["hammer_success_dropout"],
                                unordered_hammer=evaluation["unordered_hammer"],
                                fit_seconds=fit["seconds"], best_epoch=fit["best_epoch"],
                                validation_mse=fit["validation_loss"]))
            phases.extend(dict(method=method, seed=seed, phase=phase, **row)
                          for phase, row in evaluation["phases"].items())
    return overall, phases, evaluations


def write_comparison(output, overall, phases, *, references=METHODS[:2], methods=None):
    for key, rows, by, metric_start in (("overall", overall, ("method",), 2),
                                        ("hammer-phases", phases, ("method", "phase"), 3)):
        metrics = list(rows[0])[metric_start:]
        pairs = paired_rows(rows, metrics, by=by[1:], references=references, methods=methods)
        write_csv(output / f"{key}-by-seed.csv", rows)
        write_csv(output / f"{key}-summary.csv", tidy_stats(rows, metrics, by=by))
        write_csv(output / f"{key}-paired-deltas.csv", pairs)
        write_csv(output / f"{key}-paired-summary.csv", tidy_stats(pairs, metrics, by=(*by, "reference")))


def summarize(output, tasks):
    overall, phases, evaluations = collect_results(dict.fromkeys(METHODS, output), tasks)
    write_comparison(output, overall, phases)
    overall_plot(output, overall, tasks[0])
    phase_plot(output, phases)
    replay_plot(output)
    paired_examples(output, evaluations, tasks[0])
