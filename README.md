# Expressive Motion Generator

Text → human motion (Kimodo, SMPL-X / SOMA) → humanoid robot motion (GMR or SOMA Retargeter) in a single repository.

> `main` keeps every original Kimodo / GMR / SOMA Retargeter feature.
> `develop` keeps only the generate → retarget → visualize pipeline for Unitree H1 and BDX.

## Layout

```
kimodo/                      Kimodo package (text-to-motion)
MotionCorrection/            Kimodo post-processing C++ extension (motion_correction)
general_motion_retargeting/  GMR package (retargeting / viewer)
soma_retargeter/             SOMA Retargeter package (SOMA BVH → robot CSV, Newton / Warp)
scripts/                     GMR entry-point scripts, soma_bvh_to_csv_converter.py, soma_tools/
assets/                      Robot models (+ assets/body_models/smplx, not tracked)
assets/soma/                 SOMA Retargeter configs, sample motions, user robots
third_party/                 GMR third-party code (poselib)
benchmark/                   Kimodo benchmark tools
docs/                        Original Kimodo / GMR / SOMA Retargeter docs
licenses/                    Kimodo / SOMA Retargeter (Apache-2.0) and GMR (MIT) licenses
motion_data/, outputs/       Generated data (not tracked)
```

## Install

### conda

```bash
conda activate env_kimodo
pip install -e .
```

### venv (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

SMPL-X body models go in `assets/body_models/smplx/` (`SMPLX_NEUTRAL.npz`, ...).

SOMA Retargeter (Python 3.12+, NVIDIA GPU) is an optional extra:

```powershell
pip install -e ".[soma_retargeter]"
```

Run the commands below from the activated environment (`.\.venv\Scripts\Activate.ps1` for venv, `conda activate env_kimodo` for conda).

## Create motion data

### Speed up repeated generation (optional)

Start the text encoder server once in a separate terminal so `kimodo_gen` does not reload the 8B LLM2Vec encoder on every run:

```bash
kimodo_textencoder
```

It listens on `http://127.0.0.1:9550/` by default and `kimodo_gen` connects to it automatically (override with `TEXT_ENCODER_URL` if needed).

### Generate motion

```bash
# SMPL-X (for GMR): writes motion_data\stand.npz and motion_data\stand_amass.npz
kimodo_gen "A person stands still." --model Kimodo-SMPLX-RP-v1 --duration 6 --output motion_data\stand

# SOMA BVH (for SOMA Retargeter): writes motion_data\walk.npz and motion_data\walk.bvh
kimodo_gen "A person walks forward." --model Kimodo-SOMA-RP-v1.1 --duration 6 --bvh --output motion_data\walk
```

## Retarget motion data

### GMR

Retargets SMPL-X (`*_amass.npz`) to MuJoCo robot `.pkl`:

```bash
python scripts\smplx_to_robot.py --smplx_file motion_data\stand_amass.npz --robot bdx --save_path outputs\bdx_stand.pkl --rate_limit
```

### SOMA Retargeter

Retargets SOMA-skeleton BVH motion to `unitree_g1`, `unitree_h2`, `booster_t1`, `agibot_x2ultra`, `agibot-a3t3`
and writes robot CSV. Run from the repository root.

```bash
# Interactive viewer
python scripts\soma_bvh_to_csv_converter.py --viewer gl

# Headless batch: assets/soma/motions/bvh -> outputs/soma
python scripts\soma_bvh_to_csv_converter.py --config assets\soma\default_bvh_to_csv_converter_config.json

# Robot configurator / IK weight optimizer (new robots are written to assets/soma/robotics)
python scripts\soma_tools\robot_config_generator.py --viewer gl
python scripts\soma_tools\ik_weight_optimizer.py
```

See [docs/soma](docs/soma/README.md) for details.

## Visualize motion data

```bash
python scripts\vis_robot_motion.py --robot bdx --robot_motion_path outputs\bdx_stand.pkl
```

## Compare GMR vs SOMA Retargeter

Retarget the same SOMA-skeleton motion with both GMR (`mink` QP) and SOMA Retargeter (Newton/Warp) on the same robot model, and generate metrics (`metrics.json`), a side-by-side video (`compare.mp4`), and an HTML report (`report.html`).

```bash
# Generate a Kimodo-SOMA motion from a text prompt and compare both retargeters
python scripts\compare_gmr_soma.py --prompt "A person walks forward and waves with the right hand." --duration 6 --no_postprocess

# Compare on an existing SOMA BVH file (e.g. on BDX)
python scripts\compare_gmr_soma.py --bvh assets\soma\motions\bvh\Neutral_walk_forward_002__A057.bvh --robot bdx
```

- Outputs are saved under `outputs\compare\<name>\` (`report.html`, `compare.mp4`, `metrics.json`, `soma.csv`, `gmr.pkl`).
- Pass `--no_postprocess` when the C++ `motion_correction` extension is not built.
- Pass `--robot <name>` to change the target robot (default: `unitree_g1`, e.g. `bdx`, requires an MJCF robot) or `--no_video` to skip video rendering.
- Robot-specific target conditioning can be configured in `assets/soma/robotics/<robot>/configs/soma_to_<robot>_retargeter_config.json` (used by `bdx`):
  - `level_foot_targets`: list of human foot joints whose pitch/roll are zeroed so flat sole plates stay parallel to the ground.
  - `relative_yaw_limits`: per-joint `{joint: deg}` soft tanh yaw limit relative to the root heading (e.g. `{"LeftFoot": 30.0, "RightFoot": 30.0, "Head": 40.0}`).
  - `relative_yaw_smoothing`: Gaussian smoothing sigma (in frames) applied to the conditioned relative yaw.
  - Both retargeters read the same conditioned BVH (`source_conditioned.bvh`), and models with `<side>_sole_*` sites also get smoothed ground-contact lifting so soles stay on the floor.
