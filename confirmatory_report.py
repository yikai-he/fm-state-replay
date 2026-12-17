"""Keep consolidation seeds nested inside independent FM runs in the confirmatory report."""

import csv

import numpy as np

from phase_frozen_teacher import ARMS, COLORS, LABELS, LOCAL
from phase_repair import FROZEN_TEACHER, SEEDS, STAGE, load_json
from replay_results import mean_sd
from weighted_bc import write_csv

BASELINE = ARMS[0]
RELATIONAL = LOCAL[-1]


def read(path, numbers):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row.update({name: float(row[name]) if row[name] else None for name in numbers})
    return rows


def nested_summaries(rows, metrics, keys):
    """First summarize BC seeds within each FM run, then summarize only run means."""
    groups = {}
    for row in rows:
        key = (row["fm_seed"], *(row[k] for k in keys))
        groups.setdefault(key, []).append(row)
    per_run, pooled = [], {}
    for (fm_seed, *group), samples in sorted(groups.items()):
        if sorted(row["seed"] for row in samples) != list(SEEDS):
            raise ValueError(f"{fm_seed} {group}: three paired BC seeds are required")
        for metric in metrics:
            values = [row[metric] for row in samples]
            row = dict(fm_seed=fm_seed, **dict(zip(keys, group)), metric=metric,
                       n_bc=sum(v is not None for v in values), **mean_sd(values))
            per_run.append(row)
            pooled.setdefault((fm_seed == 0, *group, metric), []).append(row["mean"])
    combined = [dict(cohort="exploratory" if exploratory else "confirmatory", **dict(zip(keys, group)),
                     metric=metric, n_fm=sum(v is not None for v in values), **mean_sd(values))
                for (exploratory, *group, metric), values in sorted(pooled.items())]
    return per_run, combined


def paired_results(rows, metrics):
    index = {(r["fm_seed"], r["task"], r["method"], r["seed"]): r for r in rows}
    pairs = []
    for row in rows:
        if row["method"] == BASELINE:
            continue
        references = (BASELINE, FROZEN_TEACHER, *LOCAL[:-1]) if row["method"] == RELATIONAL else (BASELINE,)
        for method in references:
            prior = index[row["fm_seed"], row["task"], method, row["seed"]]
            pairs.append({**{k: row[k] for k in ("fm_seed", "task", "method", "seed")}, "reference": method,
                          **{k: row[k] - prior[k] for k in metrics}})
    return pairs


def collect(output, sources):
    from confirmatory import root_for

    overall, phases, expert, selections, groups, costs = [], [], [], [], [], []
    for run in sources:
        root = output / run
        protocol = load_json(root / "protocol.json")
        fm = protocol["fm_seed"]
        for task in protocol["tasks"]:
            for method in ARMS:
                for seed in SEEDS:
                    path = root_for(root, task if method != BASELINE else None) / method / str(seed)
                    result = load_json(path / "evaluation.json")
                    matrix = result["matrix"]
                    returns = np.mean([r["mean_episode_return"] for r in result["results"].values()])
                    rates = {name: r["episode_success_rate"] for name, r in result["results"].items()}
                    keys = dict(fm_seed=fm, task=task, method=method, seed=seed)
                    overall.append(dict(**keys, target_success=rates[task], mean_episode_return=float(returns),
                                        **matrix["metrics_by_stage"][str(STAGE)], **rates))
                    phases.extend(dict(**keys, phase=name, **row) for name, row in result["phases"][task].items())
                    if method != BASELINE or task == protocol["tasks"][0]:
                        fit_path = path / "fit.json"
                        if fit_path.exists():
                            seconds = load_json(fit_path)["seconds"]
                        else:
                            from confirmatory import archived_baseline
                            seconds = load_json(archived_baseline(seed) / "fit.json")["seconds"]
                        costs.append(dict(**{**keys, "task": task if method != BASELINE else "shared"},
                                          fit_seconds=seconds, reused=method == BASELINE and fm == 0))
        expert.extend(dict(fm_seed=fm, **row) for row in read(root / "expert-error.csv", ("seed", "rows", "l2", "x", "y", "z", "gripper")))
        selections.extend(dict(fm_seed=fm, **row) for row in read(root / "selected.csv",
                          ("seed", "relabeled", "difference_coverage", "intersection", "jaccard", "l2", "x", "y", "z", "gripper")))
        groups.extend(dict(fm_seed=fm, **row) for row in read(root / "selected-phases.csv",
                      ("seed", "count", "share", "selected", "mean_difference", "median_d")))
    return overall, phases, expert, selections, groups, costs


def plot_results(output, stats, pairs, selected, groups):
    from confirmatory_phases import PHASE_NAMES
    from phase_repair_report import finish_figure, plt

    cohort = "confirmatory" if any(r["cohort"] == "confirmatory" for r in stats) else "exploratory"
    tasks = tuple(dict.fromkeys(r["task"] for r in stats if r["cohort"] == cohort))
    task_names = {"hammer-v3": "Hammer", "push-wall-v3": "Push Wall", "faucet-close-v3": "Faucet Close"}
    index = {(r["task"], r["method"], r["metric"]): r for r in stats if r["cohort"] == cohort}
    deltas = {(r["task"], r["method"], r["metric"]): r for r in pairs
              if r["cohort"] == cohort and r["reference"] == BASELINE}
    # Exploratory plots have one FM run. Their bars show its mean with no cross-run error bar.
    for filename, tiles, title in (
        ("target-success.png", ((index, "target_success", "Target success (%)"),
                                (deltas, "target_success", "Paired gain vs Moving (pp)")), "Target task retention"),
        ("continual-performance.png", ((index, "average_performance", "Final AP (%)"),
                                       (index, "forgetting_historical_only", "Historical forgetting (pp)")),
         "Overall CW5 performance"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 4), layout="constrained")
        for ax, (source, metric, y_label) in zip(axes, tiles, strict=True):
            for i, method in enumerate(ARMS):
                samples = [source.get((task, method, metric), dict(mean=0., std=None)) for task in tasks]
                ax.bar(np.arange(len(tasks)) + (i - 2) * .155, [100 * r["mean"] for r in samples], width=.155,
                       yerr=[100 * (r["std"] or 0.) for r in samples], capsize=2, color=COLORS[i], label=LABELS[i])
            ax.set(xticks=range(len(tasks)), xticklabels=[task_names[task] for task in tasks], ylabel=y_label)
            ax.axhline(0, color="0.5", linewidth=.7)
            ax.grid(axis="y", alpha=.2)
        fig.suptitle(f"{title} · {cohort}")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False)
        finish_figure(fig, output, filename)
    include = lambda row: (row["fm_seed"] == 0) == (cohort == "exploratory")
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.6 * len(tasks), 4.1), squeeze=False, layout="constrained")
    for ax, task in zip(axes[0], tasks, strict=True):
        bands = (*PHASE_NAMES[task], "unknown")
        bottoms = np.zeros(2)
        for phase, color in zip(bands, COLORS):
            counts = np.asarray([np.mean([r["selected"] for r in groups if include(r) and r["task"] == task
                                          and r["method"] == method and r["phase"] == phase]) for method in LOCAL[1:]])
            ax.bar(range(2), counts, bottom=bottoms, color=color, label=phase.replace("_", " "))
            bottoms += counts
        coverage = [np.mean([r["difference_coverage"] for r in selected if include(r) and r["task"] == task
                             and r["method"] == method]) for method in LOCAL[1:]]
        ax.set(title=task_names[task], xticks=range(2),
               xticklabels=[f"{label}\n{100 * value:.1f}%" for label, value in zip(LABELS[-2:], coverage, strict=True)],
               ylim=(0, max(bottoms) * 1.07))
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), fontsize=8, ncol=2, frameon=False)
    axes[0, 0].set_ylabel("Selected samples")
    fig.supxlabel("Percentages report total squared teacher difference covered", fontsize=9)
    finish_figure(fig, output, "selection-distribution.png")


def report(output, sources):
    overall, phases, expert, selections, groups, costs = collect(output, sources)
    metrics = tuple(overall[0])[4:]
    paired = paired_results(overall, metrics)
    combined_tables = {}
    for name, rows, columns, keys in (
        ("performance", overall, metrics, ("task", "method")),
        ("paired", paired, metrics, ("task", "method", "reference")),
        ("phases", phases, ("completion", "conditional", "median_d"), ("task", "method", "phase")),
        ("expert-error", expert, ("l2", "x", "y", "z", "gripper"), ("task", "method", "phase")),
        ("selection", selections, ("difference_coverage", "intersection", "jaccard", "l2"), ("task", "method")),
    ):
        write_csv(output / f"{name}-by-seed.csv", rows)
        per_run, combined = nested_summaries(rows, columns, keys)
        write_csv(output / f"{name}-per-fm-run.csv", per_run)
        write_csv(output / f"{name}-across-fm-runs.csv", combined)
        combined_tables[name] = combined
    write_csv(output / "selection-phases-by-seed.csv", groups)
    write_csv(output / "consolidation-costs.csv", costs)
    if any(row["cohort"] == "confirmatory" for row in combined_tables["performance"]):
        plot_results(output, combined_tables["performance"], combined_tables["paired"], selections, groups)
