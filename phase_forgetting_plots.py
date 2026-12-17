"""Plots for the closed-loop Hammer phase analysis and paired examples."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from artifacts import write_json
from phase_forgetting import ACTION_PHASES, ADVANCE_M, LIFT_M, EVENTS, METHODS, OUTCOMES
from replay_results import mean_sd

LABELS = ("No replay", "Uniform", "APE", "Phase-shuffled APE")
COLORS = ("#667583", "#2166a5", "#7041a0", "#b44159")
PHASE_LABELS = ("Approach", "Lift proxy", "Nail advancement", "Success", "Post-success")
PHASE_COLORS = ("#677682", "#8c679b", "#098879", "#b85123")
STAGES = np.arange(5)


def stage_line(ax, means, deviations, label, color):
    means = np.asarray(means, dtype=float)
    deviations = np.asarray(deviations, dtype=float)
    ax.plot(STAGES, means, color=color, marker="o", ms=4, label=label)
    ax.fill_between(STAGES, means - deviations, means + deviations, color=color, alpha=0.1, linewidth=0)
    ax.set_xticks(STAGES)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["right", "top"]].set_visible(False)


def phase_rates(output, rates, conditional):
    events = EVENTS[1:] if conditional else EVENTS
    name = "conditional_rate" if conditional else "completion_rate"
    rows, cols = (1, 3) if conditional else (2, 2)
    fig, grid = plt.subplots(rows, cols, figsize=(10, 4 if conditional else 6.4), sharex=True, sharey=True,
                            layout="constrained")
    axes = grid.ravel()
    for event, ax in zip(events, axes, strict=True):
        i = EVENTS.index(event)
        for method, label, color in zip(METHODS, LABELS, COLORS, strict=True):
            series = [r for r in rates if r["method"] == method and r["event"] == event]
            y = [None if r[f"{name}_mean"] is None else 100 * r[f"{name}_mean"] for r in series]
            sd = [None if r[f"{name}_std"] is None else 100 * r[f"{name}_std"] for r in series]
            stage_line(ax, y, sd, label, color)
        ax.set_title(f"{PHASE_LABELS[i]} given {PHASE_LABELS[i - 1].lower()}" if conditional else PHASE_LABELS[i],
                     loc="left", fontsize=11, fontweight="bold")
        ax.set_ylim(-3, 104)
    fig.supxlabel("Continual learning stage")
    fig.supylabel("Conditional completion (%)" if conditional else "Event completion (%)")
    title = "Ordered phase transitions" if conditional else "Hammer phase completion"
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", frameon=False, ncols=4)
    axes[0].annotate(title, (0, 1.15), xycoords="axes fraction", fontsize=11, fontweight="bold")
    fig.savefig(output / ("conditional-phase-success.png" if conditional else "phase-completion.png"), dpi=160)
    plt.close(fig)


def failure_plot(output, failures):
    final = [r for r in failures if r["stage"] == 4]
    order = OUTCOMES[:5]
    labels = (*PHASE_LABELS[:4], "Missing or out-of-order precursor")
    palette = ("#406889", "#9573ae", "#2c927f", "#bb6638", "#a83453")
    fig, ax = plt.subplots(figsize=(8.8, 3.8), layout="constrained")
    y = np.arange(len(METHODS))
    left = np.zeros(len(METHODS))
    for name, label, color in zip(order, labels, palette, strict=True):
        counts = np.array([r[name] for r in final])
        ax.barh(y, counts, left=left, label=label, color=color, height=0.57)
        for row, count in enumerate(counts):
            if count >= 7:
                ax.text(left[row] + count / 2, row, str(count), color="white", ha="center", va="center", fontsize=9)
        left += counts
    for row, count in enumerate(left):
        ax.text(count + 2, row, f"{int(count)}/{final[row]['episodes']}", va="center", fontsize=9)
    ax.set(yticks=y, yticklabels=LABELS, xlim=(0, max(155, max(left) + 22)),
           xlabel="Failed rollouts across 3 seeds", title="Final failure distribution")
    ax.invert_yaxis()
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.16), frameon=False, ncols=3, fontsize=8)
    fig.savefig(output / "final-failure-distribution.png", dpi=160)
    plt.close(fig)


def action_growth(output, errors):
    fig, grid = plt.subplots(2, 3, figsize=(11, 6), sharex=True, layout="constrained")
    axes = grid.ravel()
    for i, phase in enumerate(ACTION_PHASES):
        ax = axes[i]
        for method, label, color in zip(METHODS, LABELS, COLORS, strict=True):
            series = [mean_sd([r["mse_growth"] for r in errors if r["method"] == method
                               and r["stage"] == stage and r["phase"] == phase]) for stage in STAGES]
            stage_line(ax, [1000 * p["mean"] for p in series], [1000 * p["std"] for p in series], label, color)
        ax.axhline(0, color="#7c8790", lw=0.6)
        ax.set_yscale("symlog", linthresh=5)
        ax.set_ylim(-20, 2000)
        ax.set_yticks([-10, 0, 10, 100, 1000], labels=["−10", "0", "10", "100", "1000"])
        ax.set_title(PHASE_LABELS[i], loc="left", fontsize=11, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles, labels, loc="center", frameon=False)
    axes[-1].axis("off")
    fig.supxlabel("Continual learning stage")
    fig.supylabel("Expert-state MSE change (×10⁻³, symmetric log scale)")
    fig.savefig(output / "phase-action-mse-growth.png", dpi=160)
    plt.close(fig)


def pick_pair(records, seeds):
    for methods in (METHODS[1:], METHODS):
        for seed in sorted(seeds):
            base = records["shared", seed, 0]["times"]
            for idx in np.flatnonzero(base[:, -1] >= 0):
                resolved = [method for method in methods if records[method, seed, 4]["times"][idx, -1] >= 0]
                failed = [method for method in methods if method not in resolved]
                if resolved and failed:
                    return seed, int(idx), resolved[0], failed[0]
    raise ValueError("No configuration was successful at acquisition and split by final outcome")


def example_plot(output, records, seeds, expert):
    seed, index, good, bad = pick_pair(records, seeds)
    keys = [("shared", seed, 0), (good, seed, 4), (bad, seed, 4)]
    fields = ("actions", "tcp_position", "hammer_position", "nail_position", "observations", "first_event_state")
    cases, identities = [], []
    for key in keys:
        with np.load(output / records[key]["path"], allow_pickle=False) as arrays:
            cases.append({name: arrays[name][index] for name in fields})
            identities.append((str(arrays["configuration_sha256"][index]), int(arrays["reset_seed"][index])))
    if len(set(identities)) != 1:
        raise ValueError("Paired example configurations differ")
    max_reset_gap = max(float(np.max(np.abs(case["observations"][0] - cases[0]["observations"][0]))) for case in cases)
    expert_row = int(expert["trajectory_id"].argmin())
    cases.append({name: expert[name][expert_row] for name in fields})
    with np.load(output / records[keys[-1]]["path"], allow_pickle=False) as arrays:
        prediction = arrays["expert_predicted_actions"][expert_row]
    condition = dict(zip(METHODS, LABELS, strict=True))
    titles = ("Shared stage 0", f"{condition[good]} stage 4\nSuccess", f"{condition[bad]} stage 4\nFailure",
              f"Held-out expert {expert['trajectory_id'][expert_row]}\nDashed lines show {condition[bad]} predictions")
    fig = plt.figure(figsize=(15, 8.5), layout="constrained")
    grid = fig.add_gridspec(5, 4, height_ratios=(0.13, 1, 1, 1, 1))
    legend_axis = fig.add_subplot(grid[0, :])
    legend_axis.axis("off")
    axes = grid[1:, :].subgridspec(4, 4).subplots(sharex=True, sharey="row")
    colors = ("#2166a5", "#168477", "#b56421", "#7041a0")
    state_t = expert["state_timestep"]
    action_t = expert["action_timestep"]
    for col, (trace, title) in enumerate(zip(cases, titles, strict=True)):
        axes[0, col].set_title(title, fontsize=10)
        for i, color in enumerate(colors):
            axes[0, col].plot(action_t, trace["actions"][:, i], color=color, lw=0.8)
            if col == 3:
                axes[0, col].plot(action_t, prediction[:, i], color=color, lw=0.7, linestyle="--", alpha=0.75)
        relative = 1000 * (trace["tcp_position"] - trace["hammer_position"])
        for i, color in enumerate(colors[:3]):
            axes[1, col].plot(state_t, relative[:, i], color=color, lw=1)
        axes[2, col].plot(state_t, 1000 * trace["hammer_position"][:, 2], color="#313e48")
        axes[2, col].axhline(1000 * LIFT_M, lw=0.8, color="#9ba5ae", ls=":")
        y = trace["nail_position"][:, 1]
        axes[3, col].plot(state_t, 1000 * (y - y[0]), color="#313e48")
        axes[3, col].axhline(1000 * ADVANCE_M, lw=0.8, color="#9ba5ae", ls=":")
        for axis in axes[:, col]:
            for t, color in zip(trace["first_event_state"], PHASE_COLORS, strict=True):
                if t >= 0:
                    axis.axvline(t, color=color, lw=1, ls="--", alpha=0.55)
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=0.16)
    for row, label in enumerate(("Action", "TCP − hammer (mm)", "Hammer height (mm)", "Nail travel (mm)")):
        axes[row, 0].set_ylabel(label)
    axes[-1, -1].set_xlim(0, state_t[-1])
    fig.supxlabel("Timestep")
    fig.suptitle(f"Matched benchmark configuration {index}, seed {seed} (first three columns) · Expert reset at right",
                 fontsize=12, fontweight="bold")
    styles = [Line2D([], [], color=color, label=label) for color, label in zip(colors, ("X", "Y", "Z", "Gripper"), strict=True)]
    styles += [Line2D([], [], color=color, label=label, linestyle="--")
               for color, label in zip(PHASE_COLORS, PHASE_LABELS[:4], strict=True)]
    legend_axis.legend(handles=styles, loc="center", ncols=8, frameon=False, fontsize=8)
    fig.savefig(output / "paired-trajectory-examples.png", dpi=160)
    plt.close(fig)
    write_json(output / "examples.json", dict(
        rule="First seed and bank index with shared success and differing final replay outcomes; method order breaks ties",
        seed=seed, configuration_index=index, configuration_sha256=identities[0][0], reset_seed=identities[0][1],
        success_method=good, failure_method=bad, benchmark_reset_max_observation_gap=max_reset_gap,
        expert_trajectory_id=int(expert["trajectory_id"][expert_row]), expert_overlay_method=bad))


def plot_all(output, records, seeds, expert, rates, failures, errors):
    phase_rates(output, rates, conditional=False)
    phase_rates(output, rates, conditional=True)
    failure_plot(output, failures)
    action_growth(output, errors)
    example_plot(output, records, seeds, expert)
