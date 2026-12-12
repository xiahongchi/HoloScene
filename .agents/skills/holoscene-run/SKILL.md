---
name: holoscene-run
description: Run the HoloScene pipeline (data download, depth/normal priors, reconstruction, post-processing with the physics check, texture, Gaussians, GLB/USD export) on a provided or custom scene, resume a stage, find the outputs, or debug a failed run. Use whenever asked to reconstruct a scene with HoloScene or to produce its USD/GLB assets.
---

# Run HoloScene

## Before you start

- **Environment:** the `holoscene` conda env from `README.md` (Installation).
  - Isaac Sim 4.2 is the pip package `isaacsim==4.2.0.2`. The physics check in stage 2 and the
    USD export need it.
  - The first Isaac Sim launch asks for the EULA. Set `OMNI_KIT_ACCEPT_EULA=YES` for headless runs.
- **Checkpoints:** Wonder3D+ goes in `./ckpts`, LaMa in `lama/big-lama`, Omnidata in
  `./omnidata_dpt_normal_v2.ckpt`. `README.md` and `env.sh` show how to get them.
- **Working directory:** run everything from the repository root. Configs use paths relative to it
  (`./data_dir/...`, `./exps/...`).
- **Ask before you start.** Stages 1–4 each train on a GPU for a long time (stage 1 is up to
  200k iterations). Tell the user what you will run, then wait for their go-ahead.

## Data

```bash
bash scripts/data_download.sh replica          # or: scannetpp gibson custom (no argument = all)
```

Each scene unpacks to `data_dir/<dataset>/<scene>/` with these files:

| File | What |
|---|---|
| `images/` | the input frames |
| `transforms.json` | camera poses (nerfstudio format, metric for Replica, ScanNet++ and Gibson) |
| `instance_mask/` | per-frame instance ids (255 = background) |
| `graph.json` | support graph: `node_id`, `adj_nodes`; node 0 is the background |
| `mesh.ply` | the scene mesh |

Configs exist for:
- `replica/room_0`
- `scannetpp/67d702f2e8`
- `gibson/Beechwood_0_int`
- `custom/siebelgame`

For another scene, copy a config folder and change `expname`, `data_root_dir` and `data_dir`.

**Your own capture.** The repo has no tool that makes the instance masks or `graph.json`;
produce the same files yourself. If the poses are not metric (COLMAP, for example), set
`physics { meters_per_unit = ... }` in the configs (skill `holoscene-physics`).

## Run

```bash
bash scripts/run_scene.sh replica room_0                    # all stages
bash scripts/run_scene.sh replica room_0 "post tex gs export"   # resume from stage 2
```

| Stage | Command inside `run_scene.sh` | Config |
|---|---|---|
| `priors` | `marigold/run.py`, normals and depth, written into the scene folder | – |
| `recon` (1) | `training/exp_runner.py` | `<dataset>_<scene>.conf` |
| `post` (2) | `training/exp_runner_post.py --is_continue --timestamp latest --checkpoint 1000` | `_post.conf` |
| `tex` (3) | `training/exp_runner_texture.py ...` | `_tex.conf` |
| `gs` (4) | `training/exp_runner_gaussian_on_mesh.py ...` | `_tex.conf` |
| `export` | `export/export_glb.py`, `export/export_usd.py --timestamp latest` | `_tex.conf` |

- Set `HOLOSCENE_CHECKPOINT` to load a checkpoint other than 1000.
- The per-dataset scripts in `scripts/<dataset>/` run the same commands.
- Gaussian-splat USD export is `export/export_gs_usd.py`; it needs `CPATH` from `env.sh`.

## Outputs and `--timestamp latest`

- Every stage writes a new folder: `exps/<expname>/<YYYY_MM_DD_HH_MM_SS>/` with `checkpoints/`
  and `plots/`.
- `--timestamp latest` loads the newest folder under `exps/<expname>/`, which is the previous
  stage's. So:
  - run the stages in order, one scene at a time per `expname`;
  - if a stage crashes, delete the folder it just created before rerunning, or `latest` will
    point at the empty folder;
  - to resume from an older run, pass its timestamp explicitly.
- **What each stage leaves in `plots/`:**

  | Stage | Files |
  |---|---|
  | 2 | `surface_<epoch>_<i>.ply` (object meshes); `coarse_recon_obj_sim_mesh/` with `translation_dict.pkl`, the offsets that separate interpenetrating objects; per-candidate `[physics]` lines in the log |
  | 3 | textured `surface_<i>.obj/.mtl/.png` (0 = background); links `translation_dict.pkl` from stage 2 |
  | 4 | links `translation_dict.pkl` forward |

- **Export:** reads the newest folder and applies `translation_dict.pkl`. It writes
  `plots/usd/obj_<i>.usd(z)`, in meters, Y up, with rigid-body physics and a bound physics
  material. Object 0 is static.

## Physics check (stage 2)

- Each object candidate must pass the physics protocol, `realistic` by default. Set it with
  `HOLOSCENE_PHYSICS_PROTOCOL` or `physics { protocol = ... }` in `_post.conf`.
  `holoscene_legacy` reproduces the original release.
- The log prints `[physics] <protocol>: stable|unstable (score, rotation, displacement) <reason>`.
- If many candidates are rejected, read the reasons before changing thresholds. See skill
  [`holoscene-physics`](../holoscene-physics/SKILL.md).

## Check the results yourself

- Open `plots/surface_*.obj` (or the GLB) and look at it before reporting:
  - objects sit on their supports;
  - no object floats or sinks into the floor;
  - the background is complete.
- Report the stable / unstable counts from the `[physics]` log lines, not only the fact that the
  run finished.
