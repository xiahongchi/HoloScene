---
name: holoscene-physics
description: HoloScene physics protocols and stability checks (utils/physics_profiles.py, utils/sim.py). Use when changing friction, damping, contact offsets, gravity/units, the stability criterion, the USD export physics, adding a protocol, or evaluating whether reconstructed objects are stable.
---

# HoloScene physics

## Where physics is used

1. **Stage 2** (`training/holoscene_train_post.py`): for each object candidate,
   `self.sim_validation(others + [candidate])` runs `utils/sim.py:sim_validation`.
   - The candidate is pushed out of collision, then dropped (dynamic) onto the other meshes (static).
   - The result is a `StabilityResult` with `stable`, `rotation_deg`, `displacement_m`,
     `score` and `reason`. The trainer keeps a candidate if `score < 1`, and ranks rejected
     candidates by score.
   - The final scene is simulated once with `sim_scene`.
2. **Export** (`export/export_usd.py`): `export_usd_texture` writes one USD/USDZ per object, in
   meters, using the protocol's physics. Object 0 (the background) is static.

## Protocols (`utils/physics_profiles.py`)

`PhysicsProtocol` = `PhysicsProfile` (simulator settings) + `StabilityCriterion`. The presets
mirror SAGE's (`server/isaacsim/.../physics_profiles.py` in the SAGE repo); the README has the
table.

**`realistic` (default)**
- μ = 0.5, bound with `UsdShade.MaterialBindingAPI.Bind(material, weakerThanDescendants, "physics")`.
- PhysX default damping; contact offset 5 mm.
- SDF collision for dynamic bodies, exact triangle mesh for static ones.
- Metric stage (`metersPerUnit` = scene scale) with gravity 9.81 m/s²; fixed 1/60 s steps.
- 2 s settle (may drop by the push-out distance + 10 cm, rotate ≤ 10°), then a 5 s test at
  1 cm / 5°.

**`realistic_strict`, `scenesmith_like`, `simnetpp_like`, `embodiedstudio_like`, `rest3d_like`**
- Other papers' thresholds, and their friction / collision, inside PhysX.
- All of them settle first, because the push-out step can leave the candidate hovering.

**`holoscene_legacy`** reproduces the original release exactly:
- damping 50/200;
- friction 1e20 as `MaterialAPI` on the collider prim, which PhysX ignores (so it was 0.5);
- contact offset 0.4 normalized units;
- no units, so gravity was 9.81 *units*/s², about 7 g on Replica room 0;
- timeline + `SimulationApp.update()` at 1/30 s per update;
- rotation < 8° after "1 s" (2 s simulated); score = rotation / 8°.

**Selecting a protocol**
- `HOLOSCENE_PHYSICS_PROTOCOL=<name | file.json>`.
- A `physics { protocol = ..., physics { ... }, criterion { ... }, meters_per_unit = ... }` block
  in the config.
- `resolve_protocol(name, physics={...}, criterion={...})` in code.

## Adding a protocol or a criterion

- **New preset:** add a `PhysicsProtocol` to `_presets()`. For a one-off, write a JSON file
  `{"base": ..., "physics": {...}, "criterion": {...}}`.
- **New kind of check:** add a `StabilityCriterion` field and use it in `evaluate_trace`, which
  is pure numpy and testable without Isaac. Keep `score` such that < 1 means stable.
- **Physics attributes:** `apply_physics` in `utils/sim.py` is the only place that writes them.
  Keep the legacy branch unchanged.
- **After a change, check the synthetic cases under every protocol:**

  | Case | Expected |
  |---|---|
  | box on floor, box on table, board 30% over a table edge | stable |
  | board 70% over the edge, pole tilted 10° | unstable |
  | free fall | 9.81 m/s² |

  Render the start and end poses and look at them before reporting numbers.

## Pitfalls

- The meshes are normalized. Never treat them as meters without `meters_per_unit`.
- PhysX reads friction only from a material bound with the `physics` purpose.
- `SimulationApp.update()` does not advance by your `dt`. Use `fixed_step` (the default).
- Read initial poses before `start_simulation()`. Afterwards, PhysX may rewrite the xform ops of
  bodies inside referenced assets (`start_simulation_and_trace` does this).
- `_push_out_of_collision` moves the candidate by one mean edge length per iteration. On coarse
  synthetic meshes that is a big jump, so subdivide test meshes or leave a small gap.
