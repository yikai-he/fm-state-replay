"""Static, unsmoothed plots for the held-out temporal replay diagnostic."""

import numpy as np

COLORS = {"real": "#333333", "A": "#0072b2", "B": "#cc79a7", "C": "#d55e00", "expert": "#009e73"}
LABELS = {"real": "Real observations", "A": "A · Mixed residual", "B": "B · Shifted mixed residual",
          "C": "C · Single frame", "expert": "Real expert action"}


def plot_task(output, task, observations, actions, expert, metrics, draw_episode):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams["path.simplify"] = False
    rows = (0, len(observations["real"]) // 2, len(observations["real"]) - 1)
    selected = {"real": rows, **{key: [np.flatnonzero(draw_episode == i)[0] for i in rows] for key in ("A", "B", "C")}}
    slots = [("TCP", slice(0, 3)), ("Object 1", slice(4, 7))]
    if task in ("hammer-v3", "stick-pull-v3"):
        slots.append(("Nail" if task == "hammer-v3" else "Insertion site", slice(11, 14)))
    paths = ("real", "A", "C")
    path_labels = {**LABELS, "A": "A and B · Shared current frames"}
    indices = ("x", "y", "z")

    def save(fig, filename, title):
        fig.suptitle(f"{task} · {title}", fontsize=13)
        fig.savefig(output / filename, dpi=145)
        plt.close(fig)

    fig, grid = plt.subplots(len(slots), 3, figsize=(11.8, 3.2 * len(slots)), squeeze=False,
                             subplot_kw={"projection": "3d"}, layout="constrained")
    for row, (entity, span) in enumerate(slots):
        union = np.concatenate([observations[k][list(selected[k]), :, span].reshape(-1, 3) for k in paths])
        low, high = union.min(axis=0), union.max(axis=0)
        extent = np.maximum(high - low, 0.003)
        for column, key in enumerate(paths):
            ax = grid[row, column]
            for sample, tone in zip(selected[key], (0.85, 0.56, 0.32)):
                xyz = observations[key][sample, :, span]
                ax.plot(*xyz.T, color=COLORS[key], alpha=tone, lw=0.65, marker=".", ms=1.5)
            ax.set_title(f"{entity} · {path_labels[key]}", fontsize=10)
            ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)",
                   xlim=(low[0] - extent[0] * .06, high[0] + extent[0] * .06),
                   ylim=(low[1] - extent[1] * .06, high[1] + extent[1] * .06),
                   zlim=(low[2] - extent[2] * .06, high[2] + extent[2] * .06))
            ax.set_box_aspect(extent)
            ax.tick_params(labelsize=7)
    save(fig, "paths.png", "3D paths, three held-out conditions")

    fig, grid = plt.subplots(len(slots), 3, figsize=(12.2, 2.45 * len(slots) + .5),
                             squeeze=False, layout="constrained", sharex=True)
    for row, (entity, span) in enumerate(slots):
        for column, axis in enumerate(indices):
            ax = grid[row, column]
            for key in paths:
                for i, index in enumerate(selected[key]):
                    ax.plot(observations[key][index, :, span.start + column], color=COLORS[key],
                            lw=0.7, alpha=.62, label=path_labels[key] if i == 0 else None)
            ax.set_title(f"{entity} {axis}")
            ax.set_ylabel("Position (m)")
            ax.grid(alpha=.21)
    for ax in grid[-1]:
        ax.set_xlabel("Trajectory timestep")
    fig.legend(*grid[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=9)
    save(fig, "positions.png", "XYZ by timestep, raw samples")

    fig, grid = plt.subplots(5, 1, figsize=(10.8, 9.0), layout="constrained", sharex=True)
    for key in observations:
        for i, index in enumerate(selected[key]):
            grid[0].plot(observations[key][index, :, 3], color=COLORS[key], alpha=.6, lw=.7,
                         label=LABELS[key] if i == 0 else None)
    for component, ax in enumerate(grid[1:]):
        for key, values in {**actions, "expert": expert}.items():
            for i, index in enumerate(selected["real" if key == "expert" else key]):
                ax.plot(values[index, :, component], color=COLORS[key], alpha=.55, lw=.7,
                        ls="--" if key == "expert" else "-", label=LABELS[key] if i == 0 else None)
        ax.set_ylabel(("Action X", "Action Y", "Action Z", "Action gripper")[component])
        ax.set_ylim(-1.06, 1.06)
    grid[0].set_ylabel("Aperture")
    grid[-1].set_xlabel("Trajectory timestep")
    for ax in grid:
        ax.grid(alpha=.21)
    fig.legend(*grid[1].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=9)
    save(fig, "actions-aperture.png", "Aperture and four action components")

    titles = dict(tcp_jump_mm="TCP displacement (mm)", object1_jump_mm="Object 1 displacement (mm)",
                  object2_jump_mm="Object 2 displacement (mm)", aperture_jump="Aperture change",
                  object1_rotation_deg="Object 1 rotation (deg)", object2_rotation_deg="Object 2 rotation (deg)")
    gaps = dict(zip(titles, ("tcp_gap_mm", "object1_gap_mm", "object2_gap_mm", "aperture_abs",
                            "object1_gap_deg", "object2_gap_deg")))
    fields = [key for key in titles if key in metrics["real"]["adjacent"]]
    fig, grid = plt.subplots(3, len(fields), figsize=(2.65 * len(fields), 7.0), squeeze=False,
                             layout="constrained", sharey=True)
    for row, section in enumerate(("adjacent", "presented", "history_gap")):
        for column, field in enumerate(fields):
            ax = grid[row, column]
            key = gaps[field] if section == "history_gap" else field
            for arm, measurement in metrics.items():
                values = np.sort(measurement[section][key])
                ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post",
                        label=LABELS[arm], color=COLORS[arm], lw=1.2,
                        ls={"real": "-", "A": "--", "B": ":", "C": "-."}[arm])
                if values[-1] == 0:
                    ax.scatter([0], [1], color=COLORS[arm], s=17)
            ax.set_title(titles[field], fontsize=9)
            ax.set_xscale("symlog", linthresh=.001 if field == "aperture_jump" else .1)
            ax.set_xlim(left=0)
            ax.set_ylim(0, 1.04)
            ax.grid(alpha=.24)
        grid[row, 0].set_ylabel(("Adjacent-current CDF", "Presented-motion CDF", "History-gap CDF")[row])
    fig.legend(*grid[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4, fontsize=9)
    save(fig, "temporal-ecdf.png", "Motion and observation-history consistency")
