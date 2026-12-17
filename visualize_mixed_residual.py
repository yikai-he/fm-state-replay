"""Export the saved Variant A replay groups as standalone Plotly pages."""

import argparse
from base64 import b64encode
from html import escape
import json
from pathlib import Path
import re

import numpy as np
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

PROJECT = Path(__file__).resolve().parent
TASKS = {
    "hammer": ("Hammer", ("Hammer", "Nail")),
    "push-wall": ("Push Wall", ("Puck",)),
    "faucet-close": ("Faucet Close", ("Faucet handle",)),
    "push-back": ("Push Back", ("Object",)),
    "stick-pull": ("Stick Pull", ("Stick", "Insertion site")),
}
STEPS = 200
SOURCE = "Absolute mixed-residual FM-G · seed 0 · final Stage 4"
STYLE = """
body { margin: 0; color: #233440; background: #f5f7f8; font: 15px/1.5 Arial, sans-serif; }
main { max-width: 1440px; margin: auto; padding: 22px clamp(14px, 3vw, 42px) 36px; }
a { color: #146652; }
h1 { margin: 10px 0 3px; font-size: clamp(24px, 3.2vw, 38px); line-height: 1.16; }
p { margin: 2px 0 8px; }
small, .muted { color: #455e6c; }
figure { margin: 14px 0; padding: 0; background: white; border: 1px solid #dfe6ea; }
"""
ARCHIVE = (PROJECT.parent / "continual-learning/runs/sawyer-cw5-30-mixed-residual.6nzm6j9l/"
           "formal/experiment/run/stage_4_stick-pull-v3/report.json")


def pack(observations, actions):
    """Serialize physical observations and actions without rounding or re-encoding."""
    data = np.concatenate((observations, actions), axis=-1).astype("<f4", copy=False)
    return b64encode(data.tobytes()).decode("ascii")


def time_layout(entities):
    panels = [(f"xyz{i}", f"{name} XYZ (m)") for i, name in enumerate(entities)]
    panels += [("aperture", "Gripper aperture")]
    panels += [(f"action{i}", label) for i, label in
               enumerate(("Action X", "Action Y", "Action Z", "Gripper command"))]
    panels += [("cross", "Cross-frame displacement (mm)"),
               ("within", "Within-observation displacement (mm)"),
               ("gap", "Observation-history position error (mm)")]
    row_count = (len(panels) + 1) // 2
    specs = [[{}, {}] for _ in range(row_count)]
    if len(panels) % 2:
        specs[-1][-1] = None
    fig = make_subplots(rows=row_count, cols=2, specs=specs, shared_xaxes="all",
                        subplot_titles=[title for _, title in panels], horizontal_spacing=.105, vertical_spacing=.065)
    fig.update_xaxes(range=[0, STEPS - 1], showticklabels=True, title_standoff=5)
    for index, (key, _) in enumerate(panels):
        row, col = index // 2 + 1, index % 2 + 1
        if key.startswith("action"):
            fig.update_yaxes(range=[-1.06, 1.06], row=row, col=col)
        elif key == "aperture":
            fig.update_yaxes(range=[-.035, 1.035], row=row, col=col)
        elif key in ("cross", "within", "gap"):
            fig.update_yaxes(rangemode="tozero", row=row, col=col)
    fig.update_layout(template="plotly_white", height=216 * row_count, margin=dict(l=58, r=28, t=40, b=36),
                      font=dict(family="Arial, sans-serif", size=12, color="#233440"),
                      hovermode="x unified", showlegend=False, uirevision="time-series")
    return [key for key, _ in panels], fig.layout.to_plotly_json()


def load_task(diagnostics, slug, label, objects, metrics):
    task = f"{slug}-v3"
    source = diagnostics / task / "samples.npz"
    with np.load(source, allow_pickle=False) as archive:
        real, generated, expert, actions, goals, groups = (
            archive[key] for key in ("observations_real", "observations_A", "expert_actions",
                                     "frozen_actions_A", "goals", "draw_episode")
        )
    for obs, act in ((real, expert), (generated, actions)):
        if (obs.shape != (len(obs), STEPS, 39) or act.shape != (len(obs), STEPS, 4)
                or obs.dtype != np.float32 or act.dtype != np.float32
                or not np.isfinite(obs).all() or not np.isfinite(act).all()
                or (np.abs(act) > 1).any() or not np.array_equal(obs[:, 0, :18], obs[:, 0, 18:36])):
            raise ValueError(f"{task} has invalid observation or action arrays")
    if (goals.shape != (len(real), 3) or groups.shape != (len(generated),)
            or not np.issubdtype(groups.dtype, np.integer) or (groups < 0).any() or (groups >= len(real)).any()):
        raise ValueError(f"{task} has invalid goal or draw indexing")
    if (not np.all(real[..., 36:] == goals[:, None])
            or not np.all(generated[..., 36:] == goals[groups, None])
            or not np.array_equal(real[:, 1:, 18:36], real[:, :-1, :18])
            or np.array_equal(generated[:, 1:, 18:36], generated[:, :-1, :18])):
        raise ValueError(f"{task} must contain original saved Variant A history and goal-matched expert data")
    bank = metrics["banks"][task]
    episodes = [
        dict(source_id=source_id, config_id=config_id, goal=goals[i].tolist(),
             groups=np.flatnonzero(groups == i).tolist())
        for i, (source_id, config_id) in enumerate(zip(bank["source_episode_ids"], bank["configuration_ids"], strict=True))
    ]
    if len(episodes) != len(real) or any(len(row["groups"]) != metrics["draws_per_episode"] for row in episodes):
        raise ValueError(f"{task} diagnostic bank does not match the saved draws")
    entities = ["TCP", *objects]
    offsets = (0, 4, 11)[:len(entities)]
    domain = [array[..., frame + offset:frame + offset + 3].reshape(-1, 3)
              for array in (real, generated) for frame in (0, 18) for offset in offsets]
    domain = np.concatenate([*domain, goals])
    low, high = domain.min(axis=0), domain.max(axis=0)
    padding = np.maximum(.025, (high - low) * .08)
    ranges = np.stack((low - padding, high + padding), axis=1).tolist()
    panels, layout = time_layout(entities)
    return dict(task=task, title=label, task_id=list(TASKS).index(slug), steps=STEPS, entities=entities,
                offsets=offsets, episodes=episodes, generated_count=len(generated), ranges=ranges, source_seed=bank["noise_seed"],
                generator_sha256=metrics["checkpoints"]["A_generator"], policy_sha256=metrics["checkpoints"]["teacher"],
                source_archive=bank["source_archive"], panels=panels, time_layout=layout,
                real=pack(real, expert), generated=pack(generated, actions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path, default=PROJECT / "outputs/cw5-single-frame-30-seed0/diagnostics")
    args = parser.parse_args()
    diagnostics = args.diagnostics.resolve()
    target = diagnostics / "visualizations"
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    metrics = json.loads((diagnostics / "metrics.json").read_text())
    reference = json.loads(ARCHIVE.read_text())
    if (metrics["variants"]["A"] != "absolute 36D with sampled history"
            or metrics["checkpoints"]["A_generator"] != reference["generator_sha256"]
            or metrics["checkpoints"]["teacher"] != reference["policy_sha256"]
            or reference["stage"] != 4):
        raise ValueError("The diagnostic checkpoint lineage differs from formal seed-0 absolute FM-G")
    template = (PROJECT / "mixed_residual_viewer.html").read_text()
    bundle = get_plotlyjs()
    datasets = {slug: load_task(diagnostics, slug, label, objects, metrics)
                for slug, (label, objects) in TASKS.items()}
    target.mkdir(exist_ok=False)
    for slug, data in datasets.items():
        replacements = {
            "TITLE": escape(data["title"]), "STYLE": STYLE, "PLOTLY": bundle, "SOURCE": escape(SOURCE),
            "DATA": json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
        }
        page = re.sub(r"@@(TITLE|STYLE|PLOTLY|DATA|SOURCE)@@", lambda match: replacements[match[1]], template)
        (target / f"{slug}.html").write_text(page, encoding="utf-8")
    links = "\n".join(f'<li><a href="{slug}.html">{escape(label)}</a></li>' for slug, (label, _) in TASKS.items())
    (target / "index.html").write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sawyer CW5 · FM-G trajectories</title><style>{STYLE}
ul {{ padding: 0; max-width: 460px; list-style: none; }}
li a {{ display: block; padding: 12px 16px; border-bottom: 1px solid #dfe6ea; background: white; }}
</style>
<main><h1>Sawyer CW5 trajectories</h1><p>{escape(SOURCE)}</p>
<p>Explore 12 held-out expert episodes and 48 goal-matched Variant A pseudo-trajectories per task.</p>
<ul>{links}</ul></main></html>
""", encoding="utf-8")
    print(f"Saved {len(TASKS)} offline viewers and index in {target}")


if __name__ == "__main__":
    main()
