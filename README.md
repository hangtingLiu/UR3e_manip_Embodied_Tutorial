# UR3e_manip_Embodied_Tutorial

`UR3e_manip_Embodied_Tutorial` is a research-oriented embodied manipulation tutorial and imitation-learning / vision-language-action pipeline for a UR3e robot with an AG95 gripper in MuJoCo. The Python package remains `ur3e_pnp`. The task is a fruit binary-classification pick-and-place problem: the policy receives a language instruction such as `Place the banana on the plate.`, selects the correct object from apple and banana, grasps it, and places it on the target plate.

| Apple | Banana |
| :---: | :---: |
| [![MuJoCo replay of the apple pick-and-place episode](docs/demos/apple.gif)](docs/demos/apple.mp4 "Open the apple MP4") | [![MuJoCo replay of the banana pick-and-place episode](docs/demos/banana.gif)](docs/demos/banana.mp4 "Open the banana MP4") |

The repository combines MuJoCo simulation, cuRobo V2 motion planning, LeRobot datasets, and policy training/deployment utilities in one workflow. It includes keyboard teleoperation data collection, cuRobo automatic data collection, LeRobot dataset replay, collision-sphere visualization, reference training YAMLs for DP, ACT, SmolVLA, Pi0, and Pi0.5, and inference YAMLs for switching between trained IL and VLA policies.

The code layout is intentionally split by responsibility: command-line entry points live in `scripts/`, implementation lives in `source/ur3e_pnp/`, task and model settings live in `configs/`, and runtime artifacts are written to `logs/`, `Datasets/`, and `outputs/`.

<a id="readme-index"></a>

## 🧭 README Index

- [Recommended System](#recommended-system): OS, CUDA, Python, uv, and core package expectations.
- [Environment Setup](#environment-setup): install system tools, create the uv environment, and run a quick cuRobo smoke test.
- [Repository Layout](#repository-layout): where assets, configs, scripts, source code, logs, datasets, and checkpoints live.
- [Configuration Overview](#configuration-overview): the main YAML config groups and how paths are resolved.
- [cuRobo Planning And Collision Visualization](#curobo-planning-and-collision-visualization): planner smoke test and collision-sphere viewer.
- [Task Modes And Policy Types](#task-modes-and-policy-types): single versus binary tasks, and which policies use language.
- [Data Collection](#data-collection): teleop and cuRobo automatic dataset collection commands.
- [Dataset, Training, And Inference Path Matching](#dataset-training-and-inference-path-matching): keep dataset ids, paths, checkpoints, and inference metadata aligned.
- [Dataset Replay](#dataset-replay): replay collected LeRobot episodes in MuJoCo.
- [Pi0 And Pi0.5 Transformers Compatibility](#pi0-and-pi05-transformers-compatibility): OpenPI-compatible `transformers` dependency notes.
- [Training](#training): GPU memory guidance, VLA base weights, and training commands.
- [Inference](#inference): inference YAML fields and online MuJoCo rollout commands.
- [Logs And Generated Artifacts](#logs-and-generated-artifacts): generated directories and source-control expectations.
- [Typical Workflow](#typical-workflow): end-to-end checklist from setup to inference.

<a id="recommended-system"></a>

## 🖥️ Recommended System

- OS: Ubuntu 22.04 LTS or Ubuntu 24.04 LTS
- GPU: NVIDIA GPU with a driver that supports CUDA 12
- CUDA stack: CUDA 12.x runtime
- Python: 3.11
- Package manager: uv
- Repository/tutorial name: `UR3e_manip Embodied Tutorial`
- Python package name: `ur3e_pnp`
- Core Python packages: `torch==2.7.0`, `torchvision==0.22.0`, `lerobot==0.4.3`
- Local source dependency: editable `third_party/curobo`, cloned separately

Other operating systems, CUDA versions, Python versions, GPU drivers, or package versions may work, but they usually require compatibility adjustments for MuJoCo rendering, Torch CUDA wheels, cuRobo build requirements, or LeRobot APIs.

<a id="environment-setup"></a>

## ⚙️ Environment Setup

Enter the repository root before running commands:

```bash
cd UR3e_manip_Embodied_Tutorial
```

Install the system video tool used by LeRobot dataset processing:

```bash
sudo apt install -y ffmpeg
```

LeRobot datasets commonly store camera observations as videos, so `ffmpeg` is needed for video encoding, decoding, and replay-related data handling.

Install uv if it is not already available:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone cuRobo and check out the tested revision before syncing the uv environment:

```bash
git clone https://github.com/hangtingLiu/curobo.git third_party/curobo
git -C third_party/curobo checkout 4b8a0d7041a6cd38586898b25a7850e89813cef9
```

Create the virtual environment from the provided lock file and activate it:

```bash
uv sync --locked
source .venv/bin/activate
```

The project is expected to ship with `uv.lock`, so reproduction should not require dependency resolution. The project metadata and dependency declarations are in [pyproject.toml](pyproject.toml). Pi0/Pi0.5 compatibility dependencies, including `num2words` and the LeRobot OpenPI-compatible `transformers` branch, are installed automatically by `uv sync --locked`.

The local cuRobo dependency is configured as an editable source. `uv.lock` records the path `third_party/curobo`, so the Git checkout above pins the source revision.

```toml
nvidia-curobo = { path = "third_party/curobo", editable = true }
```

Quick sanity check after installation:

```bash
python scripts/smoke_curobo.py \
  --config configs/curobo_cfg/ur3e_ag95_motiongen.yaml
```

<a id="repository-layout"></a>

## 🗂️ Repository Layout

```text
Assets/
  robots/                 MuJoCo robot XML and meshes
  scenes/                 Main MuJoCo task scenes
  objects/                Fruit, plate, table, and simulation assets
configs/
  collect_cfg/            Teleop and cuRobo automatic collection YAMLs
  curobo_cfg/             UR3e AG95 robot, planner, and scene settings
  infer_cfg/              DP, ACT, SmolVLA, Pi0, and Pi0.5 inference YAMLs
  replay_cfg/             LeRobot dataset replay YAMLs
  train_cfg/              DP, ACT, SmolVLA, Pi0, and Pi0.5 training YAMLs
logs/                     Runtime logs from collection, replay, training, and inference
Datasets/                 Generated LeRobot datasets
outputs/                  Training checkpoints and run outputs
Weights/                  Local policy and VLM weights used by training configs
scripts/                  Command-line entry points
source/ur3e_pnp/
  collection/             Data collection implementations
  data/                   LeRobot schema, recorder, and replay utilities
  envs/mujoco/            UR3ePnPEnv and MuJoCo helper code
  planners/curobo_v2/     cuRobo V2 planner wrapper
  policies/               LeRobot policy loading and inference adapter
  visualization/          Collision-sphere visualization tools
third_party/              Local third-party source trees; clone cuRobo here
```

The main environment class is `UR3ePnPEnv` in `source/ur3e_pnp/envs/mujoco/ur3e_env.py`.

<a id="configuration-overview"></a>

## 🧩 Configuration Overview

Most scripts are driven by YAML files:

- `configs/collect_cfg/teleop.yaml`: keyboard teleoperation collection, including task mode and target object settings.
- `configs/collect_cfg/curobo_auto.yaml`: automatic collection with cuRobo planning, including task mode and target object settings.
- `configs/replay_cfg/replay_dataset.yaml`: dataset replay settings.
- `configs/curobo_cfg/ur3e_ag95_motiongen.yaml`: planner construction settings.
- `configs/infer_cfg/*.yaml`: policy checkpoint path, dataset metadata path, task text, device, image size, FPS, and episode length.
- `configs/train_cfg/*.yaml`: reference LeRobot training settings for DP, ACT, SmolVLA, Pi0, and Pi0.5.

Relative paths in configs are resolved from the repository root.

<a id="curobo-planning-and-collision-visualization"></a>

## 🛰️ cuRobo Planning And Collision Visualization

Build the planner and evaluate collision-sphere forward kinematics:

```bash
python scripts/smoke_curobo.py \
  --config configs/curobo_cfg/ur3e_ag95_motiongen.yaml
```

Success prints `OK: planner ready; collision spheres: <N>` and the command exits automatically.

Visualize collision spheres in the MuJoCo scene:

```bash
python scripts/visualize_collision.py \
  --config configs/infer_cfg/visualize_collision.yaml
```

Success opens a MuJoCo viewer and prints `OK: collision viewer started; robot spheres=<N>, environment cuboids=<M>, fps=<FPS>.` Close the viewer window or press `Esc` to exit; the terminal then prints `OK: collision viewer closed.` The default viewer scene does not load the task fruit or plate and does not write a log file. Blue markers are robot collision spheres, red markers are cuRobo environment collision bodies, and the robot follows a fixed joint-space loop so the moving collision spheres can be inspected.

The planner wrapper uses `curobo.motion_planner.MotionPlanner`, `MotionPlannerCfg`, `DeviceCfg`, `GoalToolPose`, `JointState`, and `Pose`.

<a id="task-modes-and-policy-types"></a>

## 🎯 Task Modes And Policy Types

The scene contains both an apple and a banana, but not every policy type uses language to decide which object should be picked.

- DP and ACT are imitation-learning policies in this project. They consume observations and robot state, but they do not use the language task as an input for object classification. Use them with a single-task dataset, such as only `apple` episodes or only `banana` episodes, or train separate checkpoints for separate targets.
- SmolVLA, Pi0, and Pi0.5 are language-conditioned VLA policies. They can use the dataset `task` string, such as `Place the apple on the plate.`, to learn the binary apple-versus-banana selection.

For collection, `task.mode` controls how the target is selected:

```yaml
task:
  mode: single
  object: banana
  instruction_template: Place the {object} on the plate.
```

- `task.mode: single`: every episode uses one fixed target from `task.object`, either `apple` or `banana`.
- `task.mode: binary`: every episode samples `apple` or `banana`; the episode `task` string records the selected target.

Teleop, cuRobo collection, and policy inference support these task modes. In teleop, follow the language instruction shown in the viewer overlay. In cuRobo automatic collection, the planner reads the selected task and picks the corresponding object automatically. During inference, the selected task sets the MuJoCo episode target and success condition; for SmolVLA, Pi0, and Pi0.5 it is also passed as the language condition.

<a id="data-collection"></a>

## 📦 Data Collection

Default keyboard teleoperation collection uses the task settings in `configs/collect_cfg/teleop.yaml`:

```bash
python scripts/collect_data.py \
  --mode teleop \
  --config configs/collect_cfg/teleop.yaml
```

Collection commands print concise start, control, and save/cancel messages by default; detailed episode progress is written to `logs/collect_*.log`.
If the target dataset directory already exists and `dataset.overwrite` is `false`, the command asks `Delete the existing dataset and collect a new one? [y/N]:`. Answer `y`/`yes` to delete and recollect, or `n`/`no`/Enter to leave it unchanged and exit. Setting `dataset.overwrite: true` skips the prompt and replaces the dataset directly.
Collection configs also support `env.initial_joint_noise_deg`, which adds a small uniform perturbation to the robot's reset joint pose, and `env.episode_timeout_s`, which discards the current episode buffer and resets without saving if a single episode runs too long. The default teleop timeout is longer for human operation; the automatic cuRobo collector uses a shorter timeout to recover from failed attempts. `env.post_success_rollout_s` keeps recording until `check_success()` has stayed true for the configured duration before saving the episode; with the default `1.0` s at 30 fps, this adds about 30 stable post-success frames. In cuRobo auto collection, `auto.success_wait_timeout_s` adds a shorter post-place-lift timeout: after the gripper opens and the arm lifts back to `auto.pre_place_height`, success is checked continuously, but the episode is discarded quickly if `check_success()` never becomes true.
cuRobo automatic collection supports true viewerless collection with `--headless`; fixed-camera dataset images are rendered offscreen. On displayless machines, run with `MUJOCO_GL=egl` if MuJoCo cannot initialize an OpenGL context.

```bash
MUJOCO_GL=egl python scripts/collect_data.py \
  --mode curobo \
  --config configs/collect_cfg/curobo_auto.yaml \
  --headless
```

Collect a single-task teleop dataset for apple without editing the YAML:

```bash
python scripts/collect_data.py \
  --mode teleop \
  --config configs/collect_cfg/teleop.yaml \
  --task-mode single \
  --object apple
```

Default automatic collection with cuRobo uses the task settings in `configs/collect_cfg/curobo_auto.yaml`:

```bash
python scripts/collect_data.py \
  --mode curobo \
  --config configs/collect_cfg/curobo_auto.yaml
```

Collect a binary apple/banana dataset with cuRobo:

```bash
python scripts/collect_data.py \
  --mode curobo \
  --config configs/collect_cfg/curobo_auto.yaml \
  --task-mode binary
```

The command-line `--task-mode` and `--object` arguments override the YAML `task` block. When switching between single-task and binary datasets, also update `dataset.repo_id` or `dataset.root` so the generated episodes are not mixed into the same LeRobot dataset by accident.

Dataset location is controlled by `dataset.root` and `dataset.repo_id` in the YAML. For example, the default teleop dataset path is:

```text
Datasets/collect_data/ur3e_pnp_teleop
```

Collection logs are written to:

```text
logs/collect_teleop_*.log
logs/collect_curobo_*.log
```

<a id="dataset-training-and-inference-path-matching"></a>

## 🔗 Dataset, Training, And Inference Path Matching

Keep dataset ids, dataset paths, training output paths, and inference policy paths aligned across collection, training, and inference. If any name changes, update all three stages together. Do not train on one dataset id and run inference with metadata from another dataset directory.

Example: collect a single-banana dataset with cuRobo auto collection, train ACT on it, then run ACT inference with the matching checkpoint and dataset metadata.

1. Configure automatic collection in `configs/collect_cfg/curobo_auto.yaml`:

```yaml
dataset:
  repo_id: ur3e_pnp_curobo_single_banana
  root: Datasets/collect_data

task:
  mode: single
  object: banana
  instruction_template: Place the {object} on the plate.
```

This writes the LeRobot dataset to:

```text
Datasets/collect_data/ur3e_pnp_curobo_single_banana
```

Run collection:

```bash
python scripts/collect_data.py \
  --mode curobo \
  --config configs/collect_cfg/curobo_auto.yaml \
  --task-mode single \
  --object banana
```

Use `--headless` as well if collecting on a displayless machine.

2. Configure ACT training in `configs/train_cfg/train_act.yaml`:

```yaml
dataset:
  repo_id: ur3e_pnp_curobo_single_banana
  root: Datasets/collect_data/ur3e_pnp_curobo_single_banana

output_dir: outputs/train/act_single_banana
job_name: act_single_banana
```

Run training:

```bash
python scripts/train_policy.py \
  --config configs/train_cfg/train_act.yaml
```

Training checkpoints are written under:

```text
outputs/train/act_single_banana
```

3. Configure ACT inference in `configs/infer_cfg/act.yaml`:

```yaml
policy:
  type: act
  path: outputs/train/act_single_banana/checkpoints/last/pretrained_model
  dataset_repo_id: ur3e_pnp_curobo_single_banana
  dataset_root: Datasets/collect_data/ur3e_pnp_curobo_single_banana
  device: cuda

task:
  mode: single
  object: banana
  instruction_template: Place the {object} on the plate.
```

Run inference:

```bash
python scripts/infer_policy.py \
  --config configs/infer_cfg/act.yaml
```

For ACT, the selected task is not used as a language input to the policy, but it still sets the MuJoCo episode target and success condition. Keep it consistent with the single-object dataset.

<a id="dataset-replay"></a>

## ▶️ Dataset Replay

Replay sends recorded LeRobot `action` values back into MuJoCo. This is useful for checking action dimensions, episode boundaries, task text, and whether a dataset is still aligned with the current simulation setup.
Newly collected datasets also store `observation.object_position` and `observation.object_rotation`; replay restores the first frame's apple, banana, and plate pose before playing each episode. Datasets collected before these fields existed can still be replayed, but their object poses are reset-sampled and may not match the original recording exactly.

Replay from the first selected episode through the end of the dataset:

```bash
python scripts/replay_dataset.py \
  --config configs/replay_cfg/replay_dataset.yaml
```

Replay five episodes starting from episode 10:

```bash
python scripts/replay_dataset.py \
  --config configs/replay_cfg/replay_dataset.yaml \
  --start-episode 10 \
  --num-episodes 5
```

Replay a different dataset without editing the YAML:

```bash
python scripts/replay_dataset.py \
  --dataset-root Datasets/collect_data/ur3e_pnp_curobo_auto \
  --repo-id ur3e_pnp_curobo_auto \
  --start-episode 0 \
  --num-episodes 3
```

Replay logs are written to:

```text
logs/replay_dataset_*.log
```

`replay.post_episode_hold_s` keeps the final replayed pose visible briefly before the next episode starts. Newly collected datasets already include the configured post-success rollout frames.

<a id="pi0-and-pi05-transformers-compatibility"></a>

## 🧬 Pi0 And Pi0.5 Transformers Compatibility

Pi0 and Pi0.5 depend on OpenPI/SigLIP behavior from the LeRobot OpenPI-compatible `transformers` branch. This repository pins that branch in [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock), so `uv sync --locked` installs the required package set automatically.

Optional verification after installation:

```bash
python -c "from transformers.models.siglip import check; print(check.check_whether_transformers_replace_is_installed_correctly())"
```

<a id="training"></a>

## 🏋️ Training

Approximate GPU memory recommendations for the provided training YAMLs:

| Policy | Default config | Precision | Suggested VRAM | Notes |
| --- | --- | --- | ---: | --- |
| DP | `train_dp.yaml` | float32 | 8-12 GB | Lightest baseline; reduce `batch_size` first if memory is tight. |
| ACT | `train_act.yaml` | float32 | 8-12 GB | Similar practical footprint to DP for this camera/state setup. |
| SmolVLA | `train_smolvla.yaml` | mixed: VLM bfloat16, trainable heads usually float32 | 8-16 GB | Uses SmolVLM backbone; default `batch_size: 32` may need reduction on 16 GB GPUs. |
| Pi0 | `train_pi0.yaml` | bfloat16 | 24-40 GB | Uses gradient checkpointing; lower `batch_size` for 24 GB GPUs. |
| Pi0.5 | `train_pi05.yaml` | bfloat16 | 24-48 GB | Similar to Pi0, often slightly heavier depending on sequence length and checkpoint. |

These are starting points, not hard requirements. Actual VRAM depends on precision, AMP support, image size, camera count, `batch_size`, `chunk_size`, trainable layers, gradient checkpointing, and whether the VLM/vision encoder is frozen. The Pi configs set `policy.dtype: bfloat16`; DP and ACT do not set mixed precision by default.

`train_dp.yaml` explicitly disables the LeRobot Diffusion default image crop with `policy.crop_shape: null` and `policy.crop_is_random: false`. The default 84x84 crop can remove the fruit or gripper from the UR3e camera views. If you need cropping to save memory, choose a larger crop that still keeps the full task-relevant workspace visible.

The VLA training configs read policy and VLM weights from local directories under `Weights/`:

```text
Weights/smolvla_base
Weights/smolvlm2_500m
Weights/pi0_base
Weights/pi05_base
```

Place or download the corresponding checkpoints into these folders before running `train_smolvla.yaml`, `train_pi0.yaml`, or `train_pi05.yaml`.

SmolVLA uses both a policy checkpoint and an explicit VLM backbone path:

```yaml
policy:
  pretrained_path: Weights/smolvla_base
  vlm_model_name: Weights/smolvlm2_500m
  load_vlm_weights: true
```

Pi0 and Pi0.5 in LeRobot 0.4.3 do not expose a separate YAML field for the PaliGemma/Gemma VLM path. Their configs load the full base policy from `policy.pretrained_path`, so keep those base checkpoints under `Weights/pi0_base` and `Weights/pi05_base`.

For example:

```bash
hf download lerobot/smolvla_base \
  --local-dir Weights/smolvla_base

hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --local-dir Weights/smolvlm2_500m

hf download lerobot/pi0_base \
  --local-dir Weights/pi0_base

hf download lerobot/pi05_base \
  --local-dir Weights/pi05_base
```

`hf download` is available in the uv environment. If you are using an older Hugging Face Hub installation, `huggingface-cli download` is the compatible alternative.

For mainland China networks, a Hugging Face mirror can be used by setting `HF_ENDPOINT` before running the same download commands:

```bash
export HF_ENDPOINT=https://hf-mirror.com

hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --local-dir Weights/smolvlm2_500m
```

Use this mirror setting only when the current terminal session is on a network that needs it. If you switch the same terminal session to an external network after setting `HF_ENDPOINT`, unset it before downloading from the default Hugging Face endpoint:

```bash
unset HF_ENDPOINT
```

For DP and ACT, no VLA base checkpoint directory is required.

Reference training configs:

```text
configs/train_cfg/train_dp.yaml
configs/train_cfg/train_act.yaml
configs/train_cfg/train_smolvla.yaml
configs/train_cfg/train_pi0.yaml
configs/train_cfg/train_pi05.yaml
```

Run training with one selected config:

```bash
python scripts/train_policy.py \
  --config configs/train_cfg/train_smolvla.yaml
```

Replace `configs/train_cfg/train_smolvla.yaml` with any reference training config listed above, for example `train_dp.yaml`, `train_act.yaml`, `train_pi0.yaml`, or `train_pi05.yaml`.

Extra LeRobot overrides can be appended to the same command. Override arguments are forwarded to `lerobot-train` and should use the `--field=value` format:

```bash
python scripts/train_policy.py \
  --config configs/train_cfg/train_act.yaml \
  --policy.device=cuda:0 \
  --batch_size=8
```

Training output is written under:

```text
outputs/train/...
```

Training logs are mirrored to:

```text
logs/train_policy_*.log
```

<a id="inference"></a>

## 🚀 Inference

Select or edit one inference YAML:

```text
configs/infer_cfg/dp.yaml
configs/infer_cfg/act.yaml
configs/infer_cfg/smolvla.yaml
configs/infer_cfg/pi0.yaml
configs/infer_cfg/pi05.yaml
```

Each inference YAML controls:

- `policy.path`: local checkpoint directory or Hugging Face repo id.
- `policy.dataset_repo_id`: LeRobot dataset id used with `policy.dataset_root`.
- `policy.dataset_root`: exact LeRobot dataset directory, or its parent when `policy.dataset_repo_id` is set.
- `policy.device`: inference device such as `cuda` or `cuda:0`.
- `task.mode`: `single` fixes one target object; `binary` randomly samples `apple` or `banana` each episode.
- `task.object`: fixed target object for `task.mode: single`; ignored when `task.mode: binary`.
- `task.instruction_template`: language instruction template, such as `Place the {object} on the plate.`.
- `image_size`: resize target for camera observations. Keep VLA configs at the collected camera resolution so the policy's own image padding/resizing path matches training.
- `episodes`: number of inference episodes to run before exiting and printing the final success rate; set to `null` to run until the viewer is closed.
- `fps`: control loop rate.
- `max_steps`: maximum steps before environment reset.
- `post_success_rollout_s`: seconds that `check_success()` must stay true before inference resets.

`policy.task` is still accepted for older inference configs and behaves as a fixed single-task instruction. New configs should prefer the top-level `task` block.

For DP and ACT, use `task.mode: single` because these policies do not consume language as an input. For SmolVLA, Pi0, and Pi0.5, `task.mode: binary` can be used to evaluate binary apple-versus-banana behavior across multiple inference episodes:

```yaml
task:
  mode: binary
  instruction_template: Place the {object} on the plate.
```

For a fixed single-object inference run, include `task.object`:

```yaml
task:
  mode: single
  object: banana
  instruction_template: Place the {object} on the plate.
```

Inference continuously checks `check_success()`. Each stable success or timeout prints a prominent terminal message, and the script prints an `INFERENCE SUMMARY` with total episodes, successes, failures/timeouts, and success rate before exiting.

Run inference with one selected config:

```bash
python scripts/infer_policy.py \
  --config configs/infer_cfg/pi0.yaml
```

Replace `configs/infer_cfg/pi0.yaml` with any inference config listed above, for example `dp.yaml`, `act.yaml`, `smolvla.yaml`, or `pi05.yaml`.

<a id="logs-and-generated-artifacts"></a>

## 🗃️ Logs And Generated Artifacts

Generated files are intentionally kept out of source control by default:

```text
logs/
Datasets/
outputs/
Weights/
```

These root directories are kept in the repository with `.gitkeep` files, but their generated contents are ignored by default. Keep large datasets, checkpoints, logs, and downloaded base weights out of source control unless you intentionally want to version a tiny reference artifact.

<a id="typical-workflow"></a>

## ✅ Typical Workflow

1. Set up the environment with `uv sync --locked` and `source .venv/bin/activate`.
2. Run the cuRobo smoke test.
3. Collect teleop or automatic data.
4. Replay several episodes to validate the dataset.
5. Train one of the reference policies.
6. Point an inference YAML to the trained checkpoint.
7. Run online inference in MuJoCo.
