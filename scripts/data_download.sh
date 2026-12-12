#!/usr/bin/env bash
# Download the preprocessed scenes into data_dir/<dataset>/<scene>. Run from the repository root.
# Usage: bash scripts/data_download.sh [dataset ...]   (default: all of replica scannetpp gibson custom)
set -euo pipefail
HF=https://huggingface.co/datasets/hongchi/HoloScene/resolve/main

declare -A SCENES=(
  [replica]="room_0 room_1 room_2"
  [scannetpp]="acd69a1746 67d702f2e8 7831862f02"
  [gibson]="Beechwood_0_int Beechwood_1_int"
  [custom]="siebelgame"
)

datasets=("$@")
[ ${#datasets[@]} -eq 0 ] && datasets=(replica scannetpp gibson custom)

for dataset in "${datasets[@]}"; do
  [ -n "${SCENES[$dataset]+x}" ] || { echo "unknown dataset: $dataset (choose from ${!SCENES[*]})"; exit 1; }
  mkdir -p "data_dir/$dataset"
  for scene in ${SCENES[$dataset]}; do
    if [ -d "data_dir/$dataset/$scene" ]; then echo "data_dir/$dataset/$scene exists, skipping"; continue; fi
    wget -q --show-progress -O "data_dir/$dataset/$scene.zip" "$HF/$dataset/$scene.zip"
    unzip -q "data_dir/$dataset/$scene.zip" -d "data_dir/$dataset" && rm "data_dir/$dataset/$scene.zip"
  done
done
