# HoloScene: notes for coding agents

HoloScene reconstructs an interactive, simulation-ready 3D scene from a video: objects become
textured meshes (and Gaussians) with a support graph, each checked for physical stability in
Isaac Sim 4.2 (`pip install isaacsim==4.2.0.2`). Outputs are GLB and USD with physics.

## Setup a user must do

1. **Environment and checkpoints:** follow `README.md` (Installation). It covers the `holoscene`
   conda env, Wonder3D+ in `./ckpts`, LaMa in `lama/big-lama` and Omnidata
   `omnidata_dpt_normal_v2.ckpt`.
2. **Data:** `bash scripts/data_download.sh replica` (or `scannetpp`, `gibson`, `custom`). It
   unpacks to `data_dir/<dataset>/<scene>/`.
3. **Run:** `bash scripts/run_scene.sh replica room_0` runs every stage, then exports GLB and USD.
   Each stage is a long GPU job.

## Skills (read before working in these areas)

| Skill | When |
|---|---|
| [`.agents/skills/holoscene-run`](.agents/skills/holoscene-run/SKILL.md) | running or resuming the pipeline on a scene, data format, where outputs go, `--timestamp latest`, debugging a failed stage |
| [`.agents/skills/holoscene-physics`](.agents/skills/holoscene-physics/SKILL.md) | stability criteria and physics protocols (`HOLOSCENE_PHYSICS_PROTOCOL`, default `realistic`; `holoscene_legacy` reproduces the original release), units, friction/damping, USD export physics, adding a protocol |

## Pipeline

| Stage | Entry (configs in `confs/<dataset>/<scene>/`) | What |
|---|---|---|
| 0 | `marigold/run.py` | depth and normal priors |
| 1 | `training/exp_runner.py` (`*.conf`) | neural SDF reconstruction (`holoscene_train.py`) |
| 2 | `training/exp_runner_post.py` (`*_post.conf`) | `holoscene_train_post.py`: completes objects (Wonder3D, LaMa) and keeps a candidate only if it passes the physics check (`self.sim_validation`) |
| 3 | `training/exp_runner_texture.py` (`*_tex.conf`) | texture refinement |
| 4 | `training/exp_runner_gaussian_on_mesh.py` (`*_tex.conf`) | Gaussians on the mesh |
| export | `export/export_usd.py`, `export_glb.py`, `export_gs_usd.py` | USD/USDZ with physics, GLB, Gaussian USD |

- Every stage writes `exps/<expname>/<new timestamp>/`.
- `--timestamp latest` reads the newest folder there, which is the previous stage's.

## Layout

| Path | What |
|---|---|
| `training/` | stage runners (`exp_runner*.py`) and trainers (`holoscene_train*.py`) |
| `datasets/` | data loading; `ns_dataset.py` normalizes the scene (see below) |
| `model/` | networks and losses |
| `utils/sim.py` | Isaac Sim: stage setup, `apply_physics`, `sim_validation` (returns a `StabilityResult`), `sim_scene`, `export_usd_texture` |
| `utils/physics_profiles.py` | physics protocols = `PhysicsProfile` + `StabilityCriterion`; presets; `evaluate_trace`; no Isaac imports |
| `utils/scene_units.py` | meters per normalized scene unit |
| `export/` | GLB / USD / Gaussian USD export |
| `scripts/` | `data_download.sh`, `run_scene.sh`, per-dataset examples |
| `MVMeshRecon/`, `lama/`, `marigold/`, `midas/`, `mv_diffusion_30/`, `threedgrut/`, ... | third-party code used by the stages |

## Coordinates and units

- The datasets normalize the scene (`datasets/ns_dataset.py`): camera centers are shifted and
  divided by `scene_scale`. So every mesh is in normalized units, z up.
- For physics, one unit is `scene_scale` meters (`utils/scene_units.py`). For non-metric poses,
  override it with `physics.meters_per_unit` in the config.
- USD stages are Y up: meshes get a -90° rotation about X.

## Rules

- Physics values and stability thresholds live in a protocol (`utils/physics_profiles.py`). Do
  not hard-code friction, damping, offsets or thresholds in `utils/sim.py` or the trainers;
  add a field or a preset.
- Lengths in protocols are meters; convert them with `meters_per_unit`.
- Training stages and simulations need a GPU and take minutes to many hours. Ask the user before
  starting them, and never start several stages of the same `expname` in parallel.
- Look at the meshes (or renders) before you report a result.
