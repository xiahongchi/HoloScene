"""Metric scale of a HoloScene reconstruction.

The datasets normalize the scene: camera centers are shifted to the origin and divided by
``scene_scale = max extent of the camera centers * scene_normalize_scale``
(``datasets/ns_dataset.py``). Every mesh HoloScene produces is therefore in normalized units,
and one unit is ``scene_scale`` meters, if ``transforms.json`` is metric (Replica, ScanNet++,
Gibson). Physics needs meters, so the simulation and the exported USD author
``metersPerUnit = scene_scale``.

For data whose poses are not metric (e.g. a custom video through COLMAP), set the scale
in the config: ``physics { meters_per_unit = <meters per normalized unit> }``.
"""
import json
import os
import warnings
from typing import Optional

import numpy as np


def scene_scale_from_dataset_dir(instance_dir: str, scene_normalize_scale: float = 1.0,
                                 max_num_images: int = -1) -> float:
    """Same computation as the datasets: max extent of the (subsampled) camera centers."""
    with open(os.path.join(instance_dir, "transforms.json")) as f:
        frames = json.load(f)["frames"]
    image_dir = os.path.join(instance_dir, "images")
    n_images = len(os.listdir(image_dir)) if os.path.isdir(image_dir) else len(frames)
    if 0 < max_num_images < n_images:
        indices = np.linspace(0, n_images - 1, max_num_images).astype(np.int32)
    else:
        indices = range(n_images)
    centers = np.array([np.array(frames[i]["transform_matrix"]).reshape(4, 4)[:3, 3] for i in indices])
    return float(np.max(centers.max(axis=0) - centers.min(axis=0)) * scene_normalize_scale)


def meters_per_unit_from_conf(conf) -> Optional[float]:
    """``physics.meters_per_unit`` if set, else the dataset's scene scale; None if unknown."""
    override = conf.get_float("physics.meters_per_unit", default=None)
    if override:
        return float(override)
    try:
        ds = conf.get_config("dataset")
        instance_dir = os.path.join(ds.get_string("data_root_dir"), ds.get_string("data_dir"))
        return scene_scale_from_dataset_dir(instance_dir, ds.get_float("scene_normalize_scale", default=1.0),
                                            ds.get_int("max_num_images", default=-1))
    except Exception as e:  # missing data dir, missing transforms.json, ...
        warnings.warn(f"Could not determine the metric scale of the scene ({e}); "
                      "set physics.meters_per_unit in the config. Simulating in normalized units.")
        return None
