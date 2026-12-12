#!/usr/bin/env bash
# Run from the repository root. Each stage writes exps/<expname>/<new timestamp>/;
# --timestamp latest picks the newest folder, i.e. the previous stage.
set -euo pipefail
eval "$(conda shell.bash hook)" && conda activate holoscene

data_dir="data_dir/scannetpp/67d702f2e8"

python marigold/run.py \
    --checkpoint="GonzaloMG/marigold-e2e-ft-normals" \
    --modality normals \
    --input_rgb_dir="${data_dir}/images" \
    --output_dir="${data_dir}/"

python marigold/run.py \
    --checkpoint="GonzaloMG/marigold-e2e-ft-depth" \
    --modality depth \
    --input_rgb_dir="${data_dir}/images" \
    --output_dir="${data_dir}/"


python training/exp_runner.py --conf confs/scannetpp/67d702f2e8/scannetpp_67d702f2e8.conf

python training/exp_runner_post.py --conf confs/scannetpp/67d702f2e8/scannetpp_67d702f2e8_post.conf \
    --is_continue \
    --timestamp latest \
    --checkpoint 1000

python training/exp_runner_texture.py --conf confs/scannetpp/67d702f2e8/scannetpp_67d702f2e8_tex.conf \
    --is_continue \
    --timestamp latest \
    --checkpoint 1000

python training/exp_runner_gaussian_on_mesh.py --conf confs/scannetpp/67d702f2e8/scannetpp_67d702f2e8_tex.conf \
    --is_continue \
    --timestamp latest \
    --checkpoint 1000

python export/export_glb.py --conf confs/scannetpp/67d702f2e8/scannetpp_67d702f2e8_tex.conf \
    --timestamp latest

python export/export_usd.py --conf confs/scannetpp/67d702f2e8/scannetpp_67d702f2e8_tex.conf \
    --timestamp latest

python export/export_gs_usd.py --conf confs/scannetpp/67d702f2e8/scannetpp_67d702f2e8_tex.conf \
    --timestamp latest