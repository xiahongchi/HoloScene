#!/usr/bin/env bash
# Run the HoloScene pipeline on one scene. Run from the repository root, inside the holoscene env.
#
#   bash scripts/run_scene.sh <dataset> <scene> [stages]
#   bash scripts/run_scene.sh replica room_0                 # all stages
#   bash scripts/run_scene.sh replica room_0 "post tex gs"   # resume from stage 2
#
# Stages, in order: priors recon post tex gs export
#   priors  Marigold depth and normal priors into data_dir/<dataset>/<scene>/
#   recon   stage 1, neural SDF reconstruction          (confs/<dataset>/<scene>/<dataset>_<scene>.conf)
#   post    stage 2, object completion + physics check  (..._post.conf; see utils/physics_profiles.py)
#   tex     stage 3, texture refinement                 (..._tex.conf)
#   gs      stage 4, Gaussians on the mesh              (..._tex.conf)
#   export  GLB and USD (with physics) into exps/<expname>/<timestamp>/plots/
#
# Each stage writes exps/<expname>/<new timestamp>/ and reads the previous one through
# "--timestamp latest" (the newest folder). Run the stages in order; if a stage fails, delete
# the folder it created before rerunning, or "latest" will point at it.
set -euo pipefail

dataset=${1:?dataset (replica, scannetpp, gibson, custom)}
scene=${2:?scene, e.g. room_0}
stages=${3:-"priors recon post tex gs export"}
data_dir="data_dir/${dataset}/${scene}"
conf_dir="confs/${dataset}/${scene}"
conf="${conf_dir}/${dataset}_${scene}"
CKPT=${HOLOSCENE_CHECKPOINT:-1000}

[ -d "$data_dir" ] || { echo "missing $data_dir (bash scripts/data_download.sh $dataset)"; exit 1; }
[ -f "${conf}.conf" ] || { echo "missing ${conf}.conf; scenes with configs: $(ls -d confs/*/*/ | tr '\n' ' ')"; exit 1; }

for stage in $stages; do
  echo "=== ${dataset}/${scene}: ${stage}"
  case $stage in
    priors)
      for modality in normals depth; do
        python marigold/run.py --checkpoint="GonzaloMG/marigold-e2e-ft-${modality}" --modality "$modality" \
          --input_rgb_dir="${data_dir}/images" --output_dir="${data_dir}/"
      done ;;
    recon)  python training/exp_runner.py --conf "${conf}.conf" ;;
    post)   python training/exp_runner_post.py --conf "${conf}_post.conf" --is_continue --timestamp latest --checkpoint "$CKPT" ;;
    tex)    python training/exp_runner_texture.py --conf "${conf}_tex.conf" --is_continue --timestamp latest --checkpoint "$CKPT" ;;
    gs)     python training/exp_runner_gaussian_on_mesh.py --conf "${conf}_tex.conf" --is_continue --timestamp latest --checkpoint "$CKPT" ;;
    export)
      python export/export_glb.py --conf "${conf}_tex.conf" --timestamp latest
      python export/export_usd.py --conf "${conf}_tex.conf" --timestamp latest ;;
    *) echo "unknown stage: $stage"; exit 1 ;;
  esac
done
