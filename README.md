# State-only Flow Matching replay

FM-G is an offline continual learner for Sawyer CW5. A conditioned Flow Matching model generates historical state pairs or single frames. The selected General Policy from the preceding stage assigns actions after reconstruction to native 39D observations.

## Colab quick start · real SAC policy-width comparison

[Open GitHub_GPU.ipynb in Colab](https://colab.research.google.com/github/yikai-he/fm-state-replay/blob/main/colab/GitHub_GPU.ipynb)

1. Reopen the link if you have the earlier FM notebook open. Select a GPU runtime and run the first code cell. It clones `main` or fast-forwards the existing checkout and reloads `colab/session.py`.
2. Provide the private `cw5-data.zip` in the data cell, either by uploading it or by setting `USE_DRIVE = True` with that file in MyDrive. The helper checks the expected ZIP hash. Data, SAC weights, historical experiments and the sibling project are external to this repository. For a different library, supply a compatible `expert-trajectories/` directory in the checkout before running the data cell.
3. Keep `POLICIES = "4x256 + 4x512"` to train both widths from scratch with the same `SEED` (default 0), or select one width. Enable `RUN_SMOKE` for a two-stage check or `RUN_FULL` for all five stages. With both enabled, the check runs first. Leave `EVAL_WORKERS = 0` for automatic CPU parallelism. To repeat with a different seed, change `SEED` and rerun the last cell.

On the first run the launcher uses uv to prepare a separate Python 3.12 environment with CPU PyTorch and the simulator versions from `evaluation.json`. Colab keeps its existing GPU training environment. After each stage, the selected policy runs on every learned task for 50 episodes per task (one in smoke mode). The notebook prints the cumulative R matrix, average performance and forgetting before training continues. The launcher checks the resolved settings, trajectory IDs and update counts across widths and reports the final AP difference in percentage points (512 minus 256). One full-run ZIP contains `comparison.json` and each run's selected policies, reports and evaluation matrices.

The [FM notebook](https://colab.research.google.com/github/yikai-he/fm-state-replay/blob/main/colab/GitHub_GPU_FM.ipynb) retains the earlier 30-group FM experiment. The [fixed revision notebook](colab/GitHub_GPU_seed1.ipynb) retains the serial evaluator at `8b4681b3`.

After pushing code changes to `main`, rerun the first code cell in the same runtime. It preserves local data and outputs. Start a fresh training run to use the new code. Reopen the notebook link for changes to notebook cells themselves.

## SAC expert trajectory library

All four presets read [expert-trajectories/datasets.json](expert-trajectories/datasets.json) and the frozen [stock evaluation bank](evaluation.json). Each task has 200 distinct H200 episodes, split into 160 training and 40 validation episodes. Every retained episode satisfies both `success.any()` and `success[-1]`. Temporary loss of success is allowed. Archives store all observations and successors, executed actions, rewards, success traces, zero-based first success and configuration IDs. Reports bind each archive to the deterministic SAC checkpoint in [experts.json](experts.json).

For FM training, `current_budget: 30` selects 24 of the 160 training episodes and 6 of the 40 validation episodes without replacement. The YAML `seed` and fixed CW5 task index determine the two permutations. BC and FM share the selected rows. Only selected training goals enter the replay bank. Each stage report records the original archive indices under `splits`. Set `current_budget: 200` to use the whole library. The separate `replay_budget: 30` is shared across all earlier tasks and contributes zero at stage 0.

Use `--seed 1` to override the YAML sampling and training seed. Leave the library fixed across runs. To build it once when `expert-trajectories/` is absent, run `OMP_NUM_THREADS=1 ../continual-learning/.venv/bin/python -B collect.py`. Collection verifies checkpoint hashes, loads only the deterministic actor path, and uses stock MetaWorld 3.1.1 MT1 batches of 50 from seed 71000, reset seed 72000 plus attempt index, and evaluation seed 81000. Each task stops at 200 accepted episodes or raises after 2,000 attempts. Training reads the verified dense archives without executing the actors.

## Historical reference

The source of record is the archived formal Sawyer CW5 30+30 run under [sawyer-cw5-30-mixed-residual.6nzm6j9l](../continual-learning/runs/sawyer-cw5-30-mixed-residual.6nzm6j9l/formal/). The verified [source archive](../continual-learning/runs/sawyer-cw5-30-mixed-residual.6nzm6j9l/formal/mixed-source.tar.gz) has SHA-256 `21e8368ab580bd95aef0f33095e7d86161ae80bfddab7ed0040452aed19c3764`. Its Git base is `3bc42b66b289a2de34a3f9127fb7171e3715858b`. The mixed-residual implementation is in the archived snapshot. The matched [research report](../continual-learning/research/motion_field_replay/motion_action/continual/MATCHED_REPORT.md) identifies this run as Global FM.

The reference entry point is `formal/source/train_continual.py`, with the stage loop in `src/continual/training.py` and the model in `src/continual/observation_flow_matching.py` in the same snapshot.

## State representations

The physical observation is `[c, p, g]`, with current state `c` (18D), previous state `p` (18D), and world goal `g` (3D). The two mixed-residual modes store `[u, h]` (36D). The history block uses `h[j] = c[j] - p[j]` for indices `0:7` and `11:14` (positions and aperture). Quaternion slots `7:11` and `14:18` store `h[j] = p[j]` in the simulator’s native component order.

- `mixed_residual` sets `u = c` and is the default in [config.yaml](config.yaml).
- `goal_relative_mixed_residual` sets `u[s] = c[s] - g` for valid XYZ slots `0:3`, `4:7`, and `11:14`. Aperture and quaternions retain their native values. [Goal-relative preset](config.goal-relative.yaml)
- `single_frame_temporal` generates only the absolute current frame `c` (18D). [Single-frame preset](config.single-frame.yaml)

After inverse-normalizing a mixed-residual sample, recover `c = u` in absolute mode or restore the shifted slots with `c[s] = u[s] + g` in goal-relative mode. Decode Euclidean history with `p[j] = c[j] - h[j]` and previous quaternions with `p[j] = h[j]`. Both transforms operate in physical coordinates. The same retained world goal supplies the normalized conditioning vector and the reconstruction offset.

Single-frame FM trains on the normalized current frame `x_t`. For flow time `s` and standard Gaussian noise `e`, it regresses the velocity `x_t - e` at `(1-s)e + s x_t` with MSE. Each replay group draws one independent noise vector per trajectory timestep, shares a physical goal, and samples all current frames with ten Euler steps. After inverse normalization and structural projection, let `c_t` be the projected frame. The policy observation is `[c_t, c_max(t-1,0), g]`, with the index scoped to the group. FM self-replay uses `c_t` only. Exact copied history enforces observation consistency. Adjacent draws can still exhibit large jumps.

| Sawyer task | Second XYZ slot | Second quaternion slot |
|---|---|---|
| Hammer | Nail position | Native rotation |
| Stick Pull | Insertion-site position | Zero padding |
| Push Wall, Faucet Close, Push Back | Zero padding | Zero padding |

All modes clip apertures, unit-normalize active rotations in native component order, zero inactive channels, and set `p = c` for reset rows. The General Policy receives the resulting physical `[c, p, g]`. Run metadata and generator checkpoints record `state_representation` and `generated_dim`. Each mode has a distinct checkpoint kind. Older 36D checkpoints can omit the dimensionality and absolute checkpoints can omit the mode. Callers can enforce the mode with `FlowMatching.load(path, expected_state_representation=...)`.

## Run

From this directory, the training and test environment needs Python 3.10+ and [requirements.txt](requirements.txt). For a clean CPU environment, install the CPU wheel first.

```bash
python3.12 -m venv .venv-train
.venv-train/bin/python -m pip install 'torch==2.9.1+cpu' --index-url https://download.pytorch.org/whl/cpu
.venv-train/bin/python -m pip install -r requirements.txt
.venv-train/bin/python -B -m unittest discover -s tests -v
```

Use the stock simulator in `../continual-learning/.venv` for evaluation. Use a fresh run name for each command.

```bash
# Two stages, one epoch per model, one stock benchmark configuration per cell
../continual-learning/.venv-cw5-cpu/bin/python -B train.py --run smoke --smoke \
  --eval-python ../continual-learning/.venv/bin/python

# Controlled comparison at seed 0 with evaluation after each saved stage
../continual-learning/.venv-cw5-cpu/bin/python -B train.py --config config.yaml --run cw5-absolute-seed0 \
  --eval-python ../continual-learning/.venv/bin/python
../continual-learning/.venv-cw5-cpu/bin/python -B train.py --config config.goal-relative.yaml --run cw5-relative-seed0 \
  --eval-python ../continual-learning/.venv/bin/python
OMP_NUM_THREADS=1 ../continual-learning/.venv-cw5-cpu/bin/python -B train.py \
  --config config.single-frame.yaml --run cw5-single-frame-30-seed0 \
  --eval-python ../continual-learning/.venv/bin/python

# Offline training and independent evaluation
../continual-learning/.venv-cw5-cpu/bin/python -B train.py --run cw5-offline --offline
../continual-learning/.venv/bin/python -B evaluate.py --run cw5-offline
```

`--config` accepts a single YAML file. Input paths resolve relative to that file. Training verifies each arriving SAC expert archive and its split report.

Both `train.py` and `evaluate.py` accept `--eval-workers N`. The default `0` uses up to four CPU workers based on available CPUs and the Linux cgroup v2 quota. Use `1` for serial evaluation or specify a larger count. Each task uses at most one worker per episode, so smoke mode always uses one. The log and each stage's evaluation JSON record the effective count.

The evaluator stays alive across stages. Each worker loads the selected CPU policy once per stage and reuses a verified MT1 environment for each task. Workers split the episodes of each task by index, preserving configuration order, reset seeds and stochastic action seeds. More workers increase memory usage. Separate invocations of `evaluate.py --stage` each start a new evaluator.

The default `device: cpu` works with a CPU-only PyTorch installation. Setting `device: cuda` enables the GPU path used by Colab. BC uses the same seeded sampler on both devices, gathers the shuffled rows once per epoch and keeps the final partial batch. CPU training retains the original per-head computation. CUDA batches combine only the active heads into one linear projection per output type. Absent heads receive no Adam update. Floating-point rounding can differ from earlier GPU runs. CUDA checks all batch losses together at the end of each epoch before checkpoint selection. Each stage's `report.json` records `bc_seconds` and `bc.actual_gradient_updates`.

Training shows live BC and FM progress bars with epoch counts, train and validation losses, elapsed time and estimated remaining time. Evaluation prints the cumulative R matrix and forgetting metrics after each stage. For an offline run, start a separate terminal here to follow completed stages. The watcher skips saved evaluations on restart and waits until the next training report appears. Stop it with Ctrl+C if training stops early.

```bash
../continual-learning/.venv/bin/python -B evaluate.py --run cw5-offline --watch
```

## FM replay with 30 groups per historical task

```bash
python -B train.py --config config.yaml --run cw5-expert-fm-30-per-task-seed0 \
  --seed 0 --fm-per-task --eval-python ../continual-learning/.venv/bin/python
```

With `--fm-per-task`, each arriving task uses 30 real SAC episodes. Every earlier task gets 30 freshly generated groups at each stage. The previous BC policy supplies their actions. Each group samples 200 timestep-conditioned states independently, with one reference goal per group drawn with replacement from that task's training goals. Each task contributes 24 training and 6 validation groups. Total groups grow from 30 to 150 over CW5, increasing the number of updates per epoch. Without the flag, FM shares the replay budget across all earlier tasks.

## Real trajectories · 100 episodes per task

The Colab form sets both budgets to `EPISODES_PER_TASK` (default 100). Set it to 30 to repeat the previous comparison. The following commands reproduce the 100-episode setup locally on CPU.

```bash
sed -e 's/^current_budget: 30$/current_budget: 100/' -e 's/^replay_budget: 30$/replay_budget: 100/' config.yaml > .colab-real-100.yaml
for width in 256 512
do
  python -B train.py --config .colab-real-100.yaml --seed 0 --real-per-task --policy-width "$width" \
    --run "cw5-expert-real-per-task-100-4x${width}-seed0" --eval-python ../continual-learning/.venv/bin/python
done
```

Each task contributes 100 real SAC expert episodes when it arrives. The same 80 training and 20 validation episodes stay in their original partitions at every later stage. The five stages therefore use 100, 200, 300, 400 and 500 episodes. At the final stage there are 80,000 training rows and 20,000 validation rows. Both inputs and actions come from the expert archive. The trainer skips FM, teacher relabeling and synthetic replay entirely.

The four shared hidden layers have width 256 (213,268 policy parameters) or 512 (819,732). Both policies keep the five task heads, first-layer LayerNorm, ReLU activations, action MSE, Adam at 0.001, batch size 256 and 100 epochs per stage. For each width the previous stage's best validation checkpoint initializes the next stage. The same seed controls trajectory selection and minibatch order across widths.

## Real trajectories · shared historical budget

```bash
python -B train.py --config config.yaml --run cw5-sac-final-real-30plus30-seed0 \
  --real-replay --eval-python ../continual-learning/.venv/bin/python
```

With `--real-replay`, BC receives stored SAC expert observations and executed actions for both arriving and historical tasks. The trainer skips the generator and teacher. The historical budget uses the same per-task quotas as FM. Each task retains prefixes of its seeded training and validation permutations separately, shrinking them as tasks arrive. Evicted episodes never return. With the default budgets, 24 historical episodes supply training rows and six supply validation rows across all old tasks. The archive indices in each stage report identify the exact retained trajectories. Equal episode counts compare training exposure, not storage costs.

### Balanced real replay (200 current + 30 shared)

```bash
python -B train.py --config config.real-200plus30.yaml \
  --run cw5-expert-real-balanced-200plus30-seed0 --seed 0 \
  --real-replay --balanced-replay --eval-python ../continual-learning/.venv/bin/python
```

Stage 0 follows the original training procedure. Later epochs draw 18,400 current transitions and 18,400 historical transitions. The sampler shuffles the two pools separately each epoch and repeats the pooled historical data in shuffled passes. Each full batch contains 128 rows from each pool, and the final batch contains 96 from each. The 144 updates per epoch, retained trajectories, validation set and checkpoint selection rule match the unbalanced run. Omit `--balanced-replay` for the original sampling procedure.

## Stage procedure

1. Read the arriving task’s real episodes and retain its training goals and configuration IDs. Stage zero uses those real episodes for both fits.
2. Allocate historical groups according to the selected shared or per-task budget. Draw one retained training goal with replacement per group. The previous generator uses independent Gaussian samples at the 200 fixed trajectory timesteps and ten Euler steps. Task, normalized goal and trajectory timestep stay fixed during integration.
3. Inverse-normalize the prediction, apply the representation’s decoder and structural projection, restore reset history and append the physical goal. The single-frame mode projects each current frame before copying history.
4. Freeze a copy of the preceding selected policy and label all replay observations with their historical task heads before either fit. Keep the labels fixed while fitting the stage. Use the sampled real split and hold out a seeded, rounded 20% of whole synthetic groups when at least two groups are available.
5. In the deterministic preset, fit the four-layer General Policy with bounded task-specific heads using unweighted action MSE. Re-encode real and projected replay states for FM and refit training-only per-feature state and goal statistics with a population standard-deviation floor of 0.001. FM uses states, goals, tasks and timesteps. The linear Gaussian-to-data objective regresses velocity with MSE and gradient norm clipping at 1.0.
6. Start both fits with fresh Adam optimizers and inherit the minimum-validation-loss weights. BC uses validation action MSE. FM uses four fixed seeded draws of the validation flow loss. At initialization, one Torch seed creates all policy heads before the generator, in reference order.
7. Save both selected checkpoints before starting the separate CPU benchmark process. The formal benchmark uses all 50 fixed configurations and 200 actions per learned-task cell. Success means success at any step. Average Performance is the mean learned-task success in the current row. Forgetting is the signed drop from task acquisition, averaged over all learned tasks and over history alone.

## Files and outputs

`train.py` contains the stage loop. `flow_matching.py`, `policy.py`, `data.py` and `evaluate.py` contain the two models, data pipeline and benchmark. `artifacts.py` handles file hashes and checkpoint I/O. Tests are in `tests/`.

Each fresh `outputs/<run>/` contains the resolved configuration, a protocol snapshot, stage reports, selected `policy.pt` and `generator.pt` checkpoints, and fixed replay arrays. Reports include split membership, seeds, losses, checkpoint and replay fingerprints, and fit, sampling and relabeling times. `evaluation/` contains per-episode rollout records, success rates and the final continual matrix.

The implementation reads real archives in place. Supported inputs are the Sawyer CW5 archive and benchmark contracts. Run creation starts at Stage 0. Generated current frames in a replay group are drawn independently conditional on the shared goal, task and individual timestep.

## Stochastic General Policy

[The stochastic preset](config.stochastic-policy.yaml) uses the absolute 36D mixed-residual FM and the same replay allocation, splits, optimizers and benchmark as [the deterministic preset](config.yaml). The 39D policy keeps the four width-256 layers, first-layer LayerNorm, ReLUs and task-routed mean heads. Each task also gets a linear four-output log-standard-deviation head. The stochastic policy has 218,408 trainable parameters, versus 213,268 for the deterministic policy. The initial log standard deviation of −2 and clamp limits of −5 and 2 are untuned choices. The new head weights are initialized to zero without advancing the shared initialization RNG.

The policy models independent latent Gaussian components with means `mu` and scales `s = exp(clamp(log_std))`. It reports the action median `tanh(mu)` or samples `tanh(mu + s * eps)`. For an interior target action `a`, the negative log-likelihood per component is `0.5*((atanh(a) - mu)/s)^2 + log(s) + 0.5*log(2*pi) + log(1 - a^2)`. For `abs(a) >= 0.9999`, it uses the appropriate Gaussian tail mass beyond `atanh(0.9999)` in latent space. The loss sums all four components and averages over the batch. The log-tail CDF is evaluated in float64. Checkpoint selection uses pooled deterministic validation action MSE with the original weighting. Training reports include separate current and replay metrics, target saturation, and latent scale and clamp statistics.

Each later stage loads the preceding selected stochastic policy as a frozen teacher. The action RNG seed is `1000000 + training_seed + 1000*stage + task_id`. Each generated observation receives one fixed action label before either model is updated. The FM fit still consumes states only. The evaluator's separate stochastic action seed is `2000000 + 10000*training_seed + 1000*task_id + episode_index`, with a new draw each environment step. Both inference modes use the same reset bank and selected checkpoints.

```bash
OMP_NUM_THREADS=1 ../continual-learning/.venv-cw5-cpu/bin/python -B train.py \
  --config config.stochastic-policy.yaml --run cw5-stochastic-policy-30-seed0 \
  --eval-python ../continual-learning/.venv/bin/python
OMP_NUM_THREADS=1 ../continual-learning/.venv/bin/python -B evaluate.py \
  --run cw5-stochastic-policy-30-seed0 --inference stochastic
OMP_NUM_THREADS=1 ../continual-learning/.venv/bin/python -B diagnose_stochastic.py \
  --run cw5-stochastic-policy-30-seed0
```

The offline diagnostics require Plotly. They compare archived and stochastic policy checkpoints on the same held-out expert observations and saved 36D Variant A observations. Their stage-by-stage metrics and standalone action viewers include empirical intervals from 64 diagnostic draws per observation. Those draws are separate from the single draw used to label each training row. Predicted scale describes the model's latent action distribution.

## Held-out temporal diagnostics

The evaluator-only comparison uses the final 36D absolute checkpoint (A), the exact same current frames with history copied from the preceding frame (B), and the final 18D checkpoint (C). A and B therefore differ only in what history the policy sees. The script selects 12 of the 40 validation trajectories per task. These also participate in model selection. It draws four groups per trajectory goal with matched task and timestep conditions and uses one frozen archived General Policy for all arms and the real observations. It saves raw frames, expert and teacher actions, displacement and rotation statistics, history gaps, marginal Wasserstein distances, and unsmoothed figures with sampled points. This requires SciPy and Matplotlib, both available in the existing evaluation environment.

```bash
MPLBACKEND=Agg OMP_NUM_THREADS=1 ../continual-learning/.venv/bin/python -B diagnose_temporal.py \
  --run cw5-single-frame-30-seed0 \
  --absolute-run outputs/cw5-absolute-seed0
```

Previous work used the same frame shift in archived episode-level DDPM and in 16-frame joint Flow Matching with keyframes. The structured 22D FM pilot jointly learned states and actions over full trajectories. The motion-field studies generated successors by recursive integration from retained resets. The inspected records contain no verified run of independently sampled, timestep-conditioned 18D Flow Matching combined with the frame shift. [Archived DDPM experiment](../continual-learning/runs/ddpm_relabeling_three_task_30plus30/state_only_policy_relabel/seed_0/config.json) · [Structured FM pilot](../continual-learning/runs/fm_structured_continual_pilot/RESULTS.md) · [Joint window study](../continual-learning/research/trajectory_inpainting/REPORT.md) · [Motion-field study](../continual-learning/research/motion_field_replay/continual/REPORT.md)

## Hammer trajectory importance

`trajectory_importance.py` reads the 200 SAC expert Sawyer Hammer demonstrations from the existing manifest and plots action changes and action prediction error (APE) alongside hammer height and nail travel. Following Wen et al., a small MLP predicts the current action from the four preceding actions and scores the squared L2 error in the original action units. The 40 validation episodes are scored by a model fitted on the 160 training episodes. Four additional fits score training episodes out of fold. [Keyframe-Focused Visual Imitation Learning](https://proceedings.mlr.press/v139/wen21d.html)

```bash
../continual-learning/.venv/bin/python -B trajectory_importance.py --run hammer-scores

../continual-learning/.venv/bin/python -B \
  trajectory_importance.py --run hammer-perturbations --perturb
```

The simulator experiment checks that a clean expert rollout reproduces each held-out trajectory. Every sampled timestep uses the same 12 uniform perturbation vectors with bound ±0.2 per action dimension. The perturbed command is clipped to the environment bounds, then the expert resumes closed-loop control. Success means the task succeeds at any step within 200 actions. Timesteps after first success contribute zero drop by construction. The resulting success drop estimates sensitivity to the sampled random errors under the SAC expert policy. SCRIM instead defines criticality using a worst-case value drop. [SCRIM paper](https://arxiv.org/abs/2610.17709) · [Project page](https://sia-lab-git.github.io/SCRIM/)

Each new `outputs/<run>/` contains full and zoomed PNGs plus `summary.json`. The axes in `scores.npz` use `trajectory_id` for the 200-episode archive, `source_trajectory_id` for the original collection attempt, and zero-based `timestep`. A score at `t` refers to action `a[t]`. Action Difference at reset and APE before four history actions are represented by `NaN`. When available, `perturbations.npz` adds scores on the sparse validation timestep grid, success timing, and requested and applied action deltas. First success at `t` is observed after executing `a[t]`. A success timestep of `-1` means failure within the horizon. Applied deltas are `NaN` for trials already successful before the sampled action.

## Hammer weighted behavior cloning

```bash
OMP_NUM_THREADS=1 ../continual-learning/.venv/bin/python -B weighted_bc.py \
  --run hammer-weighted-bc --ape-run hammer-trajectory-importance --workers 3
OMP_NUM_THREADS=1 ../continual-learning/.venv/bin/python -B weighted_bc.py \
  --run hammer-weighted-bc-small --small --workers 3
OMP_NUM_THREADS=1 ../continual-learning/.venv-cw5-cpu/bin/python -B -m unittest discover -s tests -v
```

The experiment reads the recorded success traces. It uses the 160/40 whole-episode split, reuses compatible out-of-fold APE scores and refits the predictor if the archived scores use a different split or are unavailable. Uniform, Post-success, Action Difference, APE and Shuffled APE share seeds 0–2, the General Policy architecture, raw observations with first-layer LayerNorm, and the BC optimizer settings from `config.yaml`. Each fit selects the earliest epoch with minimum unweighted validation action MSE before testing on the same 50 independent configurations.

Both score-based methods use training-set percentile ranks mapped to `[0.4, 1.6]` with average ranks for ties. Timesteps without a score start at weight 1. Post-success weighting applies a factor of 0.25 starting one step after first success. Training weights have mean 1 and multiply each sample's four-component MSE before averaging the batch. The shuffled control permutes APE weights inside each episode with the corresponding BC seed. Pre-success validation MSE includes the action that first achieves success. The output includes `expert-success.csv`, `training-weights.npz`, the selected policies, per-configuration rollouts, `results.csv` and `success-rates.png`.

The optional `--small` comparison uses six training episodes drawn once with seed 0. It refits APE by holding out two of the six at a time. Each BC epoch shuffles four copies of the six-episode sample set, keeping the same validation split and evaluation bank.

## Weighted episodic replay on Sawyer CW5

```bash
OMP_NUM_THREADS=1 ../continual-learning/.venv/bin/python -B \
  continual_weighted_replay.py --run cw5-weighted-episodic --workers 8
OMP_NUM_THREADS=1 ../continual-learning/.venv-cw5-cpu/bin/python -B -m unittest discover -s tests -v
```

The study uses the archived five-task Sawyer curriculum, seeds 0–2 and the existing [Experience Replay](../experience-replay/README.md) budget of 24 complete training episodes. A 4,800-row historical buffer is shared within each paired seed, with task quotas of `24`, `12/12`, `8/8/8`, and `6/6/6/6`. Uniform seeded eviction acts only on retained episodes and the arriving task. Each replay fit uses 32,000 current and 4,800 historical rows after acquisition. No Replay repeats 24 evenly spaced current episodes to match the batch schedule. Stage 0 is shared within each seed. Native observations and the first-layer LayerNorm match the original BC policy.

APE is computed out of fold while each training archive is available, with the 40 validation trajectories excluded from fitting. Historical task weights are normalized on the retained rows. Phase shuffling permutes normalized APE weights inside each retained episode's two phases and preserves both phase totals. Phase labels use the recorded success trace. No later stage needs an expert policy or a discarded demonstration. The final task is evaluated but has no later replay stage.

All saved stage policies are evaluated after training with the existing independent 50-configuration, 200-action benchmark. `stage-task-results.csv` reports success, return and signed per-task forgetting. Average Performance is the mean success of tasks learned so far. Average Forgetting is the mean acquisition-to-current success drop across those tasks, including the newest task's zero contribution. The historical-only mean is reported alongside it. `final-results.csv`, `stage-results.csv`, `results.json` and the three PNGs report seed summaries and paired comparisons. `memory-*.json` records retained episode IDs, array storage and phase weight shares. `--smoke` exercises the entry point with two stages, one epoch and one configuration per cell.

## Historical studies

The following studies refer to archived inputs, splits and checkpoints. Reproducing them requires the original source and data.

## Hammer phase-level forgetting

```bash
OMP_NUM_THREADS=1 ../continual-learning/.venv-cw5-eval/bin/python -B phase_forgetting.py \
  --source-run cw5-weighted-episodic --run hammer-phase-forgetting --workers 8
```

The post-hoc analysis replays the saved No Replay, Uniform, APE and Phase-preserving Shuffled APE policies on the original 50 Hammer configurations, reusing the three shared Stage 0 checkpoints. It verifies episode return, any-step success and final-step success against the archived evaluation for each configuration. `traces/` contains the reset observation and 200 successors, the 200 actions, rewards and success flags, the measured TCP, normalized gripper opening, and Hammer and nail positions. A state index of `k` means the state after action `k−1`, with reset at `k=0`.

Approach is TCP within 30 mm of the central ±70 mm handle axis segment, using the handle's 20 mm capsule radius and the v2 caging reach allowance of 10 mm. Lift Proxy starts at 45 mm world-frame Hammer height, above the roughly 35 mm pre-approach peak in the held-out demonstrations. Nail Advancement is 10 mm of travel from reset along the +Y slide, whose range is 100 mm. Task Success uses the v2 environment flag, which requires `NailSlideJoint > 0.09 m`. Lift Proxy measures elevation. Contact and sustained grasp are outside the measured events. The analysis preserves every first occurrence and separately counts missing precursors or reversed order. Same-state events are allowed in the ordered prefix.

`phase-rates.csv` gives pooled numerator and denominator, mean and sample SD across seeds, signed Stage 0 drops and completion-time quartiles among observed events. Conditional rates follow the valid first-event prefix and are marked `undefined` at a zero denominator. `failure-distribution.csv` separates out-of-order failures and successes from the earliest missing event in otherwise ordered traces. Open-loop MSE uses the six untouched validation trajectories. Their event labels come from verified playback of the recorded actions, and the checkpoint predicts on the original 39D expert inputs with the saved LayerNorm and Hammer head. The event-triggering action belongs to the preceding phase. Correlations compare signed completion drops and MSE growth over matched method–seed–stage cells, with a replay-only breakdown. The example uses the first seed and configuration with a successful shared policy and mixed final replay outcomes, using method order to break ties.

## Hammer relational skill reference

```bash
OMP_NUM_THREADS=1 ../continual-learning/.venv-cw5-eval/bin/python -B relational_skill.py \
  --phase-run hammer-phase-forgetting --fm-run cw5-relative-30-seed0 \
  --run hammer-relational-skill --workers 5
```

The study reuses the 2,550 verified Hammer policy rollouts and replays the logged expert actions to recover the existing physical phase events. Its shared snapshot representation uses the Hammer relative to the observation's hand-body position, the nail relative to the Hammer head center, Hammer height, nail +Y travel from the fixed reset offset and normalized gripper opening. The Hammer's native WXYZ rotation maps the local head offset into world coordinates. Verified temporal traces add the norms of the two relative-vector changes per step, with zero at reset. The feature extractor omits the previous observation block. True fingertip TCP and environment success are used for temporal event labels.

Reference windows are reset to approach, approach to lift, lift to success with observed nail advancement in order, and first success to horizon with continuous success. Positive-length completed windows are interpolated to 20 knots and fitted on the original 24 training episodes. The six held-out episodes check duration, deviation and pointwise band coverage. The per-channel scale floors are 10 mm for position, 0.05 for opening and 2 mm per step for motion. Behavior reports keep original durations, stage-wise completion, ordered conditional counts, first missing events, and the mean and median deviation changes on configurations with completed windows at both checkpoints. The held-out deviation envelope is the observed maximum of six episodes per phase.

The matched goal-relative FM analysis verifies five archived policy checkpoints against their original benchmark and samples 3,200 independent Hammer states per generator checkpoint with a common goal, conditioning-label grid and noise seed. Static classification uses the nearest phase prototype from the shared nine features. Hold-one-fitting-trajectory-out 95th-percentile distance limits and a 10% runner-up margin allow unknown states. The held-out confusion table checks this classifier. Generated reports compare conditional deviations, classification shares and feature ranges with expert snapshots. Snapshot class shares describe the sampled state distribution. Verified closed-loop executions supply phase completion and duration.

## Hammer phase-specific repair

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/fm-state-replay-matplotlib \
  ../continual-learning/.venv-cw5-cpu/bin/python -B phase_repair.py \
  --run hammer-phase-repair-repro --eval-python ../continual-learning/.venv-cw5-eval/bin/python \
  --train-workers 5 --eval-workers 6
```

The experiment reuses the Stage 4 replay archives from `outputs/cw5-relative-30-seed0` and verifies their frozen Stage 3 generator and labeling policy. The original seed 4 baseline is checked against the archived checkpoint and all 250 evaluation rollouts before fitting the remaining paired arms. Seeds 4–6 share the Stage 3 initialization, fresh Adam, 100 epochs and the earliest minimum-validation-MSE checkpoint rule. Each fit uses 9,600 training and 2,400 validation pairs. Evaluation uses the original 50 independent configurations per task. The first four acquisition rows stay fixed when computing signed forgetting, including Stick Pull's zero drop in Average Forgetting and excluding it in Historical Forgetting.

All three repair arms replace 48 of the 1,200 Hammer training pairs one for one. Random Repair uses largest-remainder allocation over originally accepted phases. Tool-use and Maintenance Repair use the entire budget in the named phase. Real pairs come from the original 24 training trajectories where the archived physical window and accepted snapshot class agree. The seed 0 repair selection is fixed across all fits. Unknowns, validation data and other tasks' rows are untouched. This is a retrospective oracle diagnostic using the archived expert data. The outlier cutoff for each phase is the previously reported held-out expert snapshot D p95, used only to describe replay quality.

`repair-audit.json` and `anchors-*.npz` record the original rows, anchor provenance and storage. `replay-quality.csv` reports phase share and static snapshot D. `overall-*.csv` and `hammer-phases-*.csv` include seed values, sample SDs and paired differences against FM Baseline and Random Repair. Hammer uses the existing 30 mm approach, 45 mm lift and 10 mm nail advancement thresholds. Tool use is environment success. Maintenance requires continuous success through the horizon after first success. Conditional rates require an ordered event prefix. Closed-loop D uses completed, ordered, positive-duration windows, with missing windows excluded and the number aligned reported. The four PNGs include matched rollouts chosen by the first seed and configuration in each available outcome category for Tool-use versus Random Repair. These repetitions measure BC variability for one archived FM run. Replacing real pairs changes both states and action labels.

## Hammer action-label drift and state-only repair

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/fm-state-replay-matplotlib \
  ../continual-learning/.venv-cw5-cpu/bin/python -B phase_repair.py --state-only \
  --run hammer-action-label-drift-repro --eval-python ../continual-learning/.venv-cw5-eval/bin/python \
  --train-workers 3 --eval-workers 3
```

The state-only branch uses the verified `hammer-phase-repair-48` anchor file and exact training row indices. It reconstructs both repair inputs, checks state and phase equality, and labels the same 48 observations with the original frozen Stage 3 Hammer head. Only this branch fits new policies, for seeds 4–6. The baseline, state-action and random fit and evaluation records come from the prior run. `state-only-audit.json` and `repaired-actions.npz` record the dataset digests and both action arrays. `repaired-action-components.csv` reports component MSE, signed bias and sign reversals. The Cartesian cosine uses the XYZ commands for state pairs with two nonzero translation vectors.

The original CPU training runtime scores six fixed held-out Hammer trajectories and all 1,600 states from the original Stage 4 Hammer replay packet with each Stage 0–4 policy. Expert Action Error is mean squared L2, with each component's MSE stored separately. Growth subtracts the Stage 0 expert error. Policy Action Drift and fixed-replay label drift compare outputs with Stage 0 on their respective fixed inputs. The expert input state time determines the physical window, so event-triggering actions stay in the preceding window. Unknown generated states stay in the prediction archive and are excluded from the named phase summaries.

`matched-state-action-behavior.csv` joins same-stage checkpoint metrics with the archived completion and generated probe data and records the preceding model used for replay. Stages 0–3 each supply replay for the following stage. Stage 4 predictions are diagnostic. `overall-*.csv` and `hammer-phases-*.csv` report seed values, sample SDs and paired differences. The three PNGs use those tables. This retrospective diagnostic keeps one FM run and the policy's existing LayerNorm and task heads. Comparing the two repairs holds the replay states fixed while changing the action label source.

## Hammer Frozen Teacher

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/fm-state-replay-matplotlib \
  ../continual-learning/.venv-cw5-cpu/bin/python -B phase_repair.py --frozen-teacher \
  --run hammer-frozen-teacher-repro --eval-python ../continual-learning/.venv-cw5-eval/bin/python \
  --train-workers 3 --eval-workers 3
```

The Stage 0 acquisition policy uses its own Hammer head and the original replay inference code to label all 1,200 Stage 4 Hammer training rows. The Stage 3 moving teacher reproduces the original labels exactly in the archived training runtime. Observations, row order, non-Hammer pairs and validation data match the previous run. Only the three Frozen Teacher policies are fitted. Before reusing archived Baseline and Repair results, the branch verifies the training protocol, checkpoint hashes and evaluation banks.

`teacher-action-difference.csv` records mean squared L2, component differences and mean XYZ cosine over pairs with both translation norms above `1e-8`. Unknown snapshots remain in the comparison. `expert-action-error-*.csv` reports the fixed six-trajectory diagnostic after Stage 4 checkpoint selection, with signed growth from Stage 0 and seed-paired differences. These episodes were the original Stage 0 validation split. The new Stage 4 fits and checkpoint selection use the original Stage 4 data, including the 400 validation replay rows labeled by the moving teacher. The archived Moving Teacher policies are the validation-selected checkpoints.

`frozen-teacher-audit.json` reports the retained teacher's actual storage and input hashes. Retaining full checkpoints for additional historical tasks can increase storage with the number of tasks. This is a retrospective controlled diagnostic using one archived generator.

## Hammer phase-specific Frozen Teacher

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/fm-state-replay-matplotlib \
  ../continual-learning/.venv-cw5-cpu/bin/python -B phase_repair.py --phase-frozen-teacher \
  --run hammer-phase-frozen-teacher-repro --eval-python ../continual-learning/.venv-cw5-eval/bin/python \
  --train-workers 7 --eval-workers 7
```

The arms use the archived Stage 4 observations, splits and Stage 3 initialization. Moving and Global Frozen Teacher change zero or all 1,200 Hammer training labels. The three local arms use the common size of the accepted Approach and Lift Proxy snapshots, 169 in the archived replay. Random selection uses seed `50000 + BC seed`. High-drift selection sorts squared L2 differences in descending order and breaks ties by the original training row index. Relational Phase selection relabels all Approach and Lift Proxy rows. `selected-training-rows.npz` uses row indices in the original flattened Stage 4 training split. The `teacher-labels.npz` audit maps these back to replay archive rows.

Each fit saves the last update before restoring the validation winner. Primary results use epoch 100 after 3,800 updates. The previous Global seed 4 checkpoint already used epoch 100 and its evaluation is reused. The other archived Moving and Global policies serve as the auxiliary validation-selected controls and are checked against the new fits. `fixed-final/` and `validation-selected/` have separate performance and expert-state summaries. Recovery ratios use seed-matched differences and exclude seeds with nonpositive Global gains from the ratio. The expert diagnostic uses the six original Stage 0 validation demonstrations after fitting and checkpoint selection.

`phase-relabel-protocol.json`, `selection-timing.csv` and the fit records give the observed storage, inference row counts and timing. The audit evaluates Stage 0 on all 1,200 Hammer training rows once and shares these labels across all arms. A phase-only application could classify first and infer on 169 rows. High-drift needs candidate action differences. The full teacher checkpoint remains necessary for these local variants. This is a retrospective comparison on one archived generator.

## Confirmatory CW5 Frozen Teacher

The independent FM runs use seeds 1, 2 and 3 with the archived goal-relative preset and the same expert dataset. `confirmatory_fm.py` uses the existing training loop through Stage 3, then archives the original Stage 4 replay inputs using the saved Stage 3 policy and generator. This preparation reproduces the four seed-0 replay archives byte for byte. Stage 4 generator fitting is unnecessary for this comparison. Acquisition performance comes from the original validation-selected Stage 0–3 protocol within each FM run. All Stage 4 arms use the last of 3,800 updates. Moving Teacher is shared across target tasks and Push Back supplies the exact-label negative control.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/fm-state-replay-matplotlib
for seed in 1 2 3; do
  ../continual-learning/.venv-cw5-cpu/bin/python -B confirmatory_fm.py --seed "$seed" \
    --eval-python ../continual-learning/.venv-cw5-eval/bin/python &
done
wait
../continual-learning/.venv-cw5-cpu/bin/python -B confirmatory.py --run cw5-phase-frozen-confirmatory \
  --fm-runs cw5-relative-30-seed1 cw5-relative-30-seed2 cw5-relative-30-seed3 \
  --eval-python ../continual-learning/.venv-cw5-eval/bin/python --train-workers 8 --eval-workers 10
```

Hammer uses the existing relation phases. Push Wall uses the observed end-effector, object and goal positions. Faucet Close uses the observed moving handle position in place of the object center. Both new tasks use the end-effector–object and object–goal vectors and distances, aperture and, for temporal scoring, relation changes. The first 20 mm of planar displacement marks the start of transport or rotation. The v2 70 mm goal radius marks success, followed by maintenance while success persists. The first window includes approach and early interaction up to displacement. It supplies no separate contact label. The recorded expert successor states are sufficient for both new task predicates, with the unrecorded final successor excluded. Reference snapshots use only training demonstrations. The original validation split reports classification precision, recall and rejection, including Push Wall's limited support for stable maintenance.

All local methods draw from the same accepted snapshots with a 15% budget computed over all training replay rows. High-drift breaks ties by archived training order. Relational ranks phase means and samples the final partially selected phase with a separate seeded draw. Global includes Unknown. The tables store candidate statistics, selected rows, phase counts, expert errors, paired differences and costs. Across-run summaries use the independently trained FM run means as their statistical units. A seed-0 exploratory cross-task run can be reproduced separately.

```bash
../continual-learning/.venv-cw5-cpu/bin/python -B confirmatory.py --run cw5-phase-frozen-exploratory-seed0 \
  --fm-runs cw5-relative-30-seed0 --tasks push-wall-v3 faucet-close-v3 \
  --eval-python ../continual-learning/.venv-cw5-eval/bin/python --train-workers 7 --eval-workers 8
```
