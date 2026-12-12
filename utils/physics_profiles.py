"""Physics protocols for HoloScene's stability checks and USD export.

HoloScene simulates in two places:

* during post-processing (``training/holoscene_train_post.py``), ``sim_validation`` pushes one
  candidate object out of collision, drops it onto the already-reconstructed objects (static)
  and keeps it only if it is stable;
* on export (``export/export_usd.py``), every object is written to USD with physics settings,
  so the assets behave the same way in Isaac Sim.

A *protocol* is a physics profile (simulator settings) plus a stability criterion (how long to
simulate and which motion counts as unstable). The presets mirror SAGE's
(``server/isaacsim/isaac.sim.mcp_extension/isaac_sim_mcp_extension/physics_profiles.py``):

    realistic           default: mu 0.5, no artificial damping, metric units; settle, then 5 s at 1 cm / 5 deg
    realistic_strict    realistic physics, SimNet++-level tolerances (10 s, 5 mm / 0.01 rad)
    scenesmith_like     SceneSmith / SceneEval thresholds (5 s, 1 cm / 0.1 rad), mu 1.0
    simnetpp_like       SimNet++ thresholds (10 s, 5 mm / 0.01 rad), mu 1.0, convex decomposition
    embodiedstudio_like EmbodiedStudio PHYS (5 s, peak disp > max(1 cm, min(2 cm, 2% bbox diag)) or peak rot > 0.1 rad)
    rest3d_like         REST3D / SceneBloom (2 s, 0.1 m / 0.1 rad)
    holoscene_legacy    the original release (rotation < 8 deg, damping 50/200, normalized units)

Pick one with ``HOLOSCENE_PHYSICS_PROTOCOL`` (a preset name or a JSON file), or in the config::

    physics {
        protocol = realistic
        # optional overrides
        criterion { max_rotation_deg = 8.0 }
        physics { static_friction = 0.8, dynamic_friction = 0.8 }
        # meters per normalized scene unit; default: the dataset's scene scale
        # meters_per_unit = 7.17
    }

The "_like" presets copy other papers' thresholds inside PhysX; they are not those papers'
simulators.

Why HoloScene settles first: ``sim_validation`` pushes the candidate out of collision before
simulating, which can leave it hovering, so every non-legacy protocol first lets it settle.
During the settle the candidate may drop by the push-out distance plus
``settle_max_displacement``; moving more, or rotating more than ``settle_max_rotation_deg``,
means it fell or slid off. The test then measures motion from the settled pose.

Why not the legacy settings: damping 50/200 keeps bodies from moving within the check;
friction 1e20 was applied as MaterialAPI on the collider prim, which PhysX does not use for
contacts (the effective value was the default, 0.5); the contact offset was 0.4 normalized
units (about 2.9 m on Replica room 0); and the stage had no units, so gravity was 9.81 units/s^2,
about 7 g on Replica room 0. Measured on Isaac Sim 4.2.

Lengths are meters; the code converts them to stage units with ``meters_per_unit``
(``utils/scene_units.py``). This module has no Isaac Sim imports.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Optional

import numpy as np

ENV_VAR = "HOLOSCENE_PHYSICS_PROTOCOL"
DEFAULT_PROTOCOL = "realistic"
# The legacy contact offset was authored directly in (normalized) stage units.
LEGACY_CONTACT_OFFSET_UNITS = 0.4


@dataclass(frozen=True)
class PhysicsProfile:
    """Simulator settings."""
    # Contact material. "bound_material" authors a UsdShade.Material with UsdPhysics.MaterialAPI
    # and binds it with the "physics" purpose (what PhysX reads); "prim_api" applies MaterialAPI
    # on the collider prim (the original release; PhysX ignores it for contacts).
    static_friction: float = 0.5
    dynamic_friction: float = 0.5
    restitution: Optional[float] = 0.0  # None = not authored
    material_binding: str = "bound_material"
    # None = PhysX default (linear 0.0, angular 0.05).
    linear_damping: Optional[float] = None
    angular_damping: Optional[float] = None
    solver_position_iterations: int = 16
    solver_velocity_iterations: int = 4
    enable_ccd: bool = True
    # Meters (converted to stage units). None = PhysX default.
    contact_offset: Optional[float] = 0.005
    rest_offset: Optional[float] = 0.0
    # Dynamic bodies: "sdf" | "convexDecomposition" | "convexHull". Static bodies (the background
    # and supports): "none" = exact triangle mesh, which PhysX supports for static colliders and
    # which also works for open meshes such as the reconstructed background; None = same as dynamic.
    collision_approximation: str = "sdf"
    static_collision_approximation: Optional[str] = "none"
    sdf_resolution: int = 256
    # Author metersPerUnit and a physics scene with 9.81 m/s^2. False = the original release.
    metric_units: bool = True
    time_step: float = 1.0 / 60.0  # s per simulation step
    # True: step PhysX directly, one fixed step per iteration. False: play the timeline and call
    # SimulationApp.update() (the original release), where the simulated time per update is set by
    # the app (measured: 1/30 s per update, so the legacy "1 s" check simulated 2 s).
    fixed_step: bool = True


LEGACY_PHYSICS = PhysicsProfile(
    static_friction=1e20, dynamic_friction=1e20, restitution=None, material_binding="prim_api",
    linear_damping=50.0, angular_damping=200.0,
    solver_position_iterations=255, solver_velocity_iterations=255,
    contact_offset=None,  # LEGACY_CONTACT_OFFSET_UNITS, in stage units
    rest_offset=0.0, static_collision_approximation=None, metric_units=False, fixed_step=False,
)


@dataclass(frozen=True)
class StabilityCriterion:
    """When a candidate object counts as stable. Lengths in meters."""
    # Settle phase (0 = none). The displacement allowance is added to the push-out distance; a
    # straight drop onto the support is fine, falling or sliding off moves much further.
    settle_duration: float = 2.0
    settle_max_displacement: Optional[float] = 0.10
    settle_max_rotation_deg: Optional[float] = 10.0
    # Test phase, measured from the pose at the end of the settle phase.
    duration: float = 5.0
    max_displacement: Optional[float] = 0.01  # None = not checked
    max_rotation_deg: Optional[float] = 5.0  # None = not checked
    measure: str = "final"  # "final": last pose vs. start; "peak": largest deviation in the window
    # Optional size-relative displacement threshold:
    # threshold = max(max_displacement, min(rel_displacement_cap, rel_displacement_factor * bbox diagonal)).
    rel_displacement_factor: Optional[float] = None
    rel_displacement_cap: Optional[float] = None

    def displacement_threshold(self, bbox_diagonal: Optional[float] = None) -> Optional[float]:
        if self.max_displacement is None:
            return None
        if self.rel_displacement_factor is None or bbox_diagonal is None:
            return self.max_displacement
        rel = self.rel_displacement_factor * bbox_diagonal
        if self.rel_displacement_cap is not None:
            rel = min(self.rel_displacement_cap, rel)
        return max(self.max_displacement, rel)


@dataclass(frozen=True)
class PhysicsProtocol:
    name: str
    description: str
    physics: PhysicsProfile = field(default_factory=PhysicsProfile)
    criterion: StabilityCriterion = field(default_factory=StabilityCriterion)
    reference: str = ""

    @property
    def total_duration(self) -> float:
        return self.criterion.settle_duration + self.criterion.duration

    def to_dict(self):
        return asdict(self)


def _presets():
    rad = math.degrees
    presets = [
        PhysicsProtocol(
            name="realistic",
            description="Default. mu 0.5 bound as a physics material, PhysX default damping, 5 mm contact "
                        "offset, metric units and gravity, fixed 1/60 s steps; 2 s settle, then a 5 s test "
                        "with 1 cm / 5 deg thresholds (as SAGE's realistic protocol).",
        ),
        PhysicsProtocol(
            name="realistic_strict",
            description="Realistic physics with SimNet++-level tolerances (5 mm / 0.01 rad over 10 s).",
            criterion=StabilityCriterion(duration=10.0, max_displacement=0.005, max_rotation_deg=rad(0.01)),
        ),
        PhysicsProtocol(
            name="scenesmith_like",
            description="SceneSmith / SceneEval thresholds (5 s, final 1 cm / 0.1 rad), mu 1.0.",
            physics=PhysicsProfile(static_friction=1.0, dynamic_friction=1.0),
            criterion=StabilityCriterion(duration=5.0, max_displacement=0.01, max_rotation_deg=rad(0.1)),
            reference="SceneSmith arXiv:2602.09153 App. M.2.1; nepfaff/SceneEval configs/metrics.yaml",
        ),
        PhysicsProtocol(
            name="simnetpp_like",
            description="SimNet++ thresholds (10 s, 5 mm / 0.01 rad), mu 1.0, convex decomposition.",
            physics=PhysicsProfile(static_friction=1.0, dynamic_friction=1.0,
                                   collision_approximation="convexDecomposition"),
            criterion=StabilityCriterion(duration=10.0, max_displacement=0.005, max_rotation_deg=rad(0.01)),
            reference="SimNet++ arXiv:2612.13621 Tab. 3, App. B",
        ),
        PhysicsProtocol(
            name="embodiedstudio_like",
            description="EmbodiedStudio PHYS (5 s, peak disp > max(1 cm, min(2 cm, 2% bbox diag)) or peak "
                        "rot > 0.1 rad), mu 0.5.",
            criterion=StabilityCriterion(duration=5.0, max_displacement=0.01, max_rotation_deg=rad(0.1),
                                         measure="peak", rel_displacement_factor=0.02, rel_displacement_cap=0.02),
            reference="EmbodiedStudio arXiv:2611.32534 App. B",
        ),
        PhysicsProtocol(
            name="rest3d_like",
            description="REST3D / SceneBloom (120 steps at 60 Hz, final 0.1 m / 0.1 rad).",
            physics=PhysicsProfile(solver_position_iterations=6, solver_velocity_iterations=1),
            criterion=StabilityCriterion(duration=2.0, max_displacement=0.1, max_rotation_deg=rad(0.1)),
            reference="SceneBloom arXiv:2610.32978 App. B",
        ),
        PhysicsProtocol(
            name="holoscene_legacy",
            description="The original release: rotation < 8 deg after 1 s (2 s simulated), damping 50/200, friction "
                        "on the collider prim (ignored by PhysX), normalized units. For reproducing old results.",
            physics=LEGACY_PHYSICS,
            criterion=StabilityCriterion(settle_duration=0.0, settle_max_displacement=None,
                                         settle_max_rotation_deg=None, duration=1.0,
                                         max_displacement=None, max_rotation_deg=8.0),
            reference="HoloScene release, utils/sim.py:sim_validation",
        ),
    ]
    return {p.name: p for p in presets}


PROTOCOLS = _presets()


def _replace(obj, overrides: dict, what: str):
    names = {f.name for f in fields(obj)}
    unknown = set(overrides) - names
    if unknown:
        raise ValueError(f"Unknown {what} field(s) {sorted(unknown)}; valid: {sorted(names)}")
    return replace(obj, **overrides) if overrides else obj


def resolve_protocol(spec=None, physics: Optional[dict] = None, criterion: Optional[dict] = None) -> PhysicsProtocol:
    """Protocol from a preset name or a JSON file (default: $HOLOSCENE_PHYSICS_PROTOCOL, then
    ``realistic``), with optional field overrides.

    A JSON file holds ``{"base": "<preset>", "name": ..., "physics": {...}, "criterion": {...}}``."""
    if isinstance(spec, PhysicsProtocol):
        protocol = spec
    else:
        spec = spec or os.environ.get(ENV_VAR) or DEFAULT_PROTOCOL
        if spec in PROTOCOLS:
            protocol = PROTOCOLS[spec]
        elif str(spec).endswith(".json") and os.path.isfile(spec):
            with open(spec) as f:
                data = json.load(f)
            protocol = resolve_protocol(data.get("base", DEFAULT_PROTOCOL), data.get("physics"), data.get("criterion"))
            protocol = replace(protocol, name=data.get("name", os.path.splitext(os.path.basename(spec))[0]),
                               description=data.get("description", f"custom protocol from {spec}"))
        else:
            raise ValueError(f"Unknown physics protocol '{spec}'. Choose one of {sorted(PROTOCOLS)} "
                             "or give a JSON file.")
    return replace(protocol,
                   physics=_replace(protocol.physics, dict(physics or {}), "physics"),
                   criterion=_replace(protocol.criterion, dict(criterion or {}), "criterion"))


def protocol_from_conf(conf) -> PhysicsProtocol:
    """Protocol from a pyhocon config's optional ``physics`` block (see the module docstring)."""
    block = conf.get_config("physics", default=None) if conf is not None else None
    if block is None:
        return resolve_protocol()
    values = dict(block.as_plain_ordered_dict())
    values.pop("meters_per_unit", None)  # unit handling lives in utils/scene_units.py
    spec = values.pop("protocol", None)
    physics, criterion = values.pop("physics", None), values.pop("criterion", None)
    if values:
        raise ValueError(f"Unknown keys in the physics block: {sorted(values)} "
                         "(use protocol, physics { ... }, criterion { ... }, meters_per_unit)")
    return resolve_protocol(spec, physics, criterion)


# --------------------------------------------------------------------------- verdict

@dataclass
class StabilityResult:
    stable: bool
    rotation_deg: float  # in the test phase (or the settle phase, if that failed)
    displacement_m: Optional[float]  # None when the metric scale is unknown
    # max over the checked quantities of value / threshold; < 1 means stable. Used to rank candidates.
    score: float
    reason: str = ""


def _quat_angle_deg(q1, q2):
    q1 = np.asarray(q1, dtype=float) / np.linalg.norm(q1)
    q2 = np.asarray(q2, dtype=float) / np.linalg.norm(q2)
    return math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(q1, q2))))))


def evaluate_trace(criterion: StabilityCriterion, times, positions, quats, meters_per_unit: Optional[float],
                   pushout_m: float = 0.0, bbox_diagonal_m: Optional[float] = None) -> StabilityResult:
    """Verdict for one body from its trace.

    ``positions`` are in stage units, ``quats`` are [w, x, y, z], one per step (before the step).
    ``pushout_m`` is how far the push-out step moved the body (added to the settle allowance)."""
    times = np.asarray(times, dtype=float)
    positions = np.asarray(positions, dtype=float)
    scale = meters_per_unit
    k0 = int(np.searchsorted(times, criterion.settle_duration - 1e-9)) if criterion.settle_duration > 0 else 0
    k0 = min(k0, len(times) - 1)

    def disp(a, b):
        return None if scale is None else float(np.linalg.norm(positions[b] - positions[a]) * scale)

    # Settle phase: the body may drop by the push-out distance, nothing more.
    if k0 > 0:
        d, r = disp(0, k0), _quat_angle_deg(quats[0], quats[k0])
        limit_d = None if criterion.settle_max_displacement is None else criterion.settle_max_displacement + pushout_m
        if criterion.settle_max_rotation_deg is not None and r > criterion.settle_max_rotation_deg:
            return StabilityResult(False, r, d, r / criterion.settle_max_rotation_deg + 1.0,
                                   f"rotated {r:.1f} deg while settling")
        if limit_d is not None and d is not None and d > limit_d:
            return StabilityResult(False, r, d, d / limit_d + 1.0, f"moved {100 * d:.0f} cm while settling")

    # Test phase, relative to the settled pose.
    idx = range(k0 + 1, len(times)) if criterion.measure == "peak" else [len(times) - 1]
    d = None if scale is None else max(disp(k0, k) for k in idx)
    r = max(_quat_angle_deg(quats[k0], quats[k]) for k in idx)
    ratios, reasons = [], []
    if criterion.max_rotation_deg is not None:
        ratios.append(r / criterion.max_rotation_deg)
        if r >= criterion.max_rotation_deg:
            reasons.append(f"rotated {r:.1f} deg")
    limit_d = criterion.displacement_threshold(bbox_diagonal_m)
    if limit_d is not None and d is not None:
        ratios.append(d / limit_d)
        if d >= limit_d:
            reasons.append(f"moved {100 * d:.1f} cm")
    score = max(ratios) if ratios else 0.0
    return StabilityResult(score < 1.0, r, d, score, ", ".join(reasons))


__all__ = ["PhysicsProfile", "StabilityCriterion", "PhysicsProtocol", "StabilityResult", "PROTOCOLS",
           "LEGACY_PHYSICS", "LEGACY_CONTACT_OFFSET_UNITS", "resolve_protocol", "protocol_from_conf",
           "evaluate_trace", "ENV_VAR", "DEFAULT_PROTOCOL"]
