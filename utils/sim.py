"""Isaac Sim helpers: physics checks during reconstruction, whole-scene simulation, USD export.

Physics settings and the stability criterion come from a protocol (``utils/physics_profiles.py``;
default ``realistic``, ``holoscene_legacy`` reproduces the original release). Meshes are in HoloScene's normalized
scene units; pass ``meters_per_unit`` (``utils/scene_units.py``) so that the stage authors
``metersPerUnit`` and gravity, contact offsets and the exported assets are physical.

Stage convention: meshes are rotated -90 deg about X (scene +Z becomes stage +Y), so stages
are Y-up.

Call ``start_simulation_app()`` once before anything else.
"""
import os
from typing import Optional, Sequence

import numpy as np
import trimesh

from utils.physics_profiles import (LEGACY_CONTACT_OFFSET_UNITS, PhysicsProfile, PhysicsProtocol,
                                     StabilityResult, evaluate_trace, resolve_protocol)

simulation_app = None
GRAVITY = 9.81  # m/s^2


def start_simulation_app():
    global simulation_app
    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": True, "multi_gpu": False})
    print("Starting simulation app...")


def get_prim(prim_path):
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        print(f"Prim at path {prim_path} is not valid.")
        return None
    return prim


def extract_position_orientation(transform):
    from pxr import Gf

    position = Gf.Vec3d(transform.ExtractTranslation())
    rotation = transform.ExtractRotationQuat()
    orientation = Gf.Quatd(rotation.GetReal(), *rotation.GetImaginary())
    return position, orientation


def quaternion_angle(q1, q2):
    """Angle in degrees between two [w, x, y, z] quaternions."""
    q1 = np.array(q1) / np.linalg.norm(q1)
    q2 = np.array(q2) / np.linalg.norm(q2)
    q1_inv = np.array([q1[0], -q1[1], -q1[2], -q1[3]])
    w = q2[0] * q1_inv[0] - q2[1] * q1_inv[1] - q2[2] * q1_inv[2] - q2[3] * q1_inv[3]
    return 2 * np.arccos(min(abs(w), 1.0)) * 180 / np.pi


# --------------------------------------------------------------------------- stage + physics

def _protocol(protocol) -> PhysicsProtocol:
    """A protocol from a PhysicsProtocol, a preset name / JSON path, or None (the default)."""
    return protocol if isinstance(protocol, PhysicsProtocol) else resolve_protocol(protocol)


def _profile(protocol) -> PhysicsProfile:
    """Simulator settings from a PhysicsProfile or anything ``_protocol`` accepts."""
    return protocol if isinstance(protocol, PhysicsProfile) else _protocol(protocol).physics


def _units(profile: PhysicsProfile, meters_per_unit: Optional[float]) -> float:
    if not profile.metric_units:
        return 1.0
    if meters_per_unit is None:
        print("[physics] metric scale unknown: simulating in normalized units "
              "(set physics.meters_per_unit in the config)")
        return 1.0
    return float(meters_per_unit)


def setup_stage(stage, profile: PhysicsProfile, meters_per_unit: Optional[float], physics_scene: bool = True):
    """Author units, up axis and (optionally) a physics scene. The legacy profile authors nothing."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    if not profile.metric_units:
        return stage
    mpu = _units(profile, meters_per_unit)
    UsdGeom.SetStageMetersPerUnit(stage, mpu)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    if physics_scene:
        scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, -1.0, 0.0))
        scene.CreateGravityMagnitudeAttr(GRAVITY / mpu)
        physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        physx_scene.CreateTimeStepsPerSecondAttr(int(round(1.0 / profile.time_step)))
        physx_scene.CreateGpuTempBufferCapacityAttr(16 * 1024 * 1024 * 2)
        physx_scene.CreateGpuHeapCapacityAttr(64 * 1024 * 1024 * 2)
    return stage


def _physics_material(stage, profile: PhysicsProfile):
    from pxr import PhysxSchema, UsdPhysics, UsdShade

    path = "/World/PhysicsMaterial" if stage.GetPrimAtPath("/World") else "/PhysicsMaterial"
    material = UsdShade.Material.Get(stage, path)
    if material:
        return material
    material = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(profile.static_friction)
    api.CreateDynamicFrictionAttr(profile.dynamic_friction)
    if profile.restitution is not None:
        api.CreateRestitutionAttr(profile.restitution)
    physx = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    physx.CreateFrictionCombineModeAttr("average")
    physx.CreateRestitutionCombineModeAttr("average")
    return material


def apply_physics(stage, prim, static: bool, profile: PhysicsProfile, meters_per_unit: Optional[float],
                  solver_iterations: Optional[Sequence[int]] = None):
    """Make ``prim`` a collider, and a dynamic rigid body unless ``static``.

    ``solver_iterations`` is what the original code used at this call site; the legacy profile
    keeps it, other profiles use their own values."""
    from pxr import PhysxSchema, UsdPhysics, UsdShade

    legacy = not profile.metric_units
    mpu = _units(profile, meters_per_unit)
    physx_body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    if not static:
        UsdPhysics.MassAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        iters = solver_iterations if (legacy and solver_iterations) else (
            profile.solver_position_iterations, profile.solver_velocity_iterations)
        physx_body.CreateSolverPositionIterationCountAttr(int(iters[0]))
        physx_body.CreateSolverVelocityIterationCountAttr(int(iters[1]))
        physx_body.CreateEnableCCDAttr(profile.enable_ccd)
        physx_body.CreateEnableSpeculativeCCDAttr(profile.enable_ccd)

    UsdPhysics.CollisionAPI.Apply(prim)
    collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    if legacy:
        collision.CreateContactOffsetAttr(LEGACY_CONTACT_OFFSET_UNITS)
        scene_api = PhysxSchema.PhysxSceneAPI.Apply(prim)  # as in the original (on the mesh prim)
        scene_api.CreateGpuTempBufferCapacityAttr(16 * 1024 * 1024 * 2)
        scene_api.CreateGpuHeapCapacityAttr(64 * 1024 * 1024 * 2)
    elif profile.contact_offset is not None:
        collision.CreateContactOffsetAttr(profile.contact_offset / mpu)
    if profile.rest_offset is not None:
        collision.CreateRestOffsetAttr(profile.rest_offset / mpu)
    if profile.linear_damping is not None:
        physx_body.CreateLinearDampingAttr(profile.linear_damping)
    if profile.angular_damping is not None:
        physx_body.CreateAngularDampingAttr(profile.angular_damping)

    approximation = profile.collision_approximation
    if static and profile.static_collision_approximation:
        approximation = profile.static_collision_approximation
    if approximation == "sdf":
        PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim).CreateSdfResolutionAttr(profile.sdf_resolution)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("sdf")
    elif approximation == "convexDecomposition":
        PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexDecomposition")
    elif approximation in ("convexHull", "none"):
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
    else:
        raise ValueError(f"unknown collision approximation '{approximation}'")

    if profile.material_binding == "prim_api":  # original release; PhysX does not use it for contacts
        mat = UsdPhysics.MaterialAPI.Apply(prim)
        mat.CreateDynamicFrictionAttr(profile.dynamic_friction)
        mat.CreateStaticFrictionAttr(profile.static_friction)
    else:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            _physics_material(stage, profile), UsdShade.Tokens.weakerThanDescendants, "physics")


def _define_mesh(stage, usd_internal_path, verts, faces):
    """Mesh centered at its bbox center, placed with a translate op, scene +Z -> stage +Y."""
    from pxr import Gf, UsdGeom, Vt

    points = np.asarray(verts)
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    points = points - center
    mesh = UsdGeom.Mesh.Define(stage, usd_internal_path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(faces, dtype=np.int32).reshape(-1)))
    mesh.CreateExtentAttr([tuple(points.min(axis=0)), tuple(points.max(axis=0))])
    mesh.AddRotateXOp(opSuffix="tilt").Set(value=-90)
    mesh.AddTranslateOp().Set(value=Gf.Vec3d(*center.tolist()))
    return mesh


def convert_mesh_to_usd(stage, usd_internal_path, verts, faces, static, protocol=None, meters_per_unit=None,
                        physics_iter=(255, 255)):
    profile = _profile(protocol)
    mesh = _define_mesh(stage, usd_internal_path, verts, faces)
    apply_physics(stage, mesh.GetPrim(), static, profile, meters_per_unit, physics_iter)
    return stage


def convert_mesh_to_usd_texture(stage, usd_internal_path, tex_dict, static, protocol=None, meters_per_unit=None):
    from pxr import Sdf, UsdGeom, UsdShade, Vt

    profile = _profile(protocol)
    vt = np.array(tex_dict["vt"], dtype=np.float32)
    vt[:, 1] = 1 - vt[:, 1]
    mesh = _define_mesh(stage, usd_internal_path, tex_dict["vertices"], tex_dict["faces"])
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.Float2Array, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray.FromNumpy(vt[np.asarray(tex_dict["ft"]).reshape(-1)]))
    prim = mesh.GetPrim()
    apply_physics(stage, prim, static, profile, meters_per_unit, (16, 1))

    # Visual material; the texture path is relative so that the USDZ package is portable.
    texture_filename = os.path.basename(tex_dict["texture_path"])
    matname = os.path.splitext(texture_filename)[0] + "_material"
    material = UsdShade.Material.Define(stage, f"{usd_internal_path}/{matname}")
    st_input = material.CreateInput("frame:stPrimvarName", Sdf.ValueTypeNames.Token)
    st_input.Set("st")
    pbr = UsdShade.Shader.Define(stage, f"{usd_internal_path}/{matname}/PBRShader")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.0)
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    reader = UsdShade.Shader.Define(stage, f"{usd_internal_path}/{matname}/stReader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).ConnectToSource(st_input)
    sampler = UsdShade.Shader.Define(stage, f"{usd_internal_path}/{matname}/diffuseTexture")
    sampler.CreateIdAttr("UsdUVTexture")
    sampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{texture_filename}")
    sampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    sampler.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(sampler.ConnectableAPI(), "rgb")
    UsdShade.MaterialBindingAPI(prim).Bind(material)
    return stage


# --------------------------------------------------------------------------- simulation

def start_simulation_and_trace(prims, duration=1.0, dt=1.0 / 60.0, fixed_step=False):
    """Simulate the attached stage for ``duration`` s; per prim, displacement and rotation (deg) vs. the start.

    ``fixed_step``: advance PhysX by exactly ``dt`` per iteration. Otherwise play the timeline and
    call ``SimulationApp.update()`` once per iteration (the original behaviour; the simulated time
    per update is then set by the app, not by ``dt``).
    The last entry of each prim also holds ``matrix``, its final local-to-world transform."""
    import omni.physx
    import omni.timeline
    from pxr import Usd, UsdGeom

    def pose(prim):
        position, orientation = extract_position_orientation(
            UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        return (np.array([position[0], position[1], position[2]]),
                np.array([orientation.GetReal(), *orientation.GetImaginary()]))

    # Initial poses before the simulation starts: once it has started, PhysX may rewrite the
    # xform ops (seen with bodies inside referenced assets) before the first step.
    init = {str(i): pose(prim) for i, prim in enumerate(prims)}
    traced_data = {}
    physx = omni.physx.get_physx_interface()
    timeline = omni.timeline.get_timeline_interface()
    if fixed_step:
        physx.start_simulation()
    else:
        timeline.play()
    elapsed = 0.0
    while elapsed < duration:
        for i, prim in enumerate(prims):
            pos, quat = pose(prim)
            pos0, quat0 = init[str(i)]
            traced_data.setdefault(str(i), []).append({
                "time": elapsed,
                "position": (pos - pos0).tolist(),
                "orientation": float(quaternion_angle(quat, quat0)),
                "pos": pos.tolist(),  # absolute, stage units
                "quat": quat.tolist(),  # [w, x, y, z]
            })
        if fixed_step:
            physx.update_simulation(dt, elapsed)
            physx.update_transformations(False, True)
        else:
            simulation_app.update()
        elapsed += dt
    for i, prim in enumerate(prims):
        transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        traced_data[str(i)][-1]["matrix"] = np.array(transform).tolist()
    if fixed_step:
        physx.reset_simulation()
    else:
        timeline.stop()
    return traced_data


def _simulate(stage, total_obj_num, duration, profile: PhysicsProfile):
    import omni.usd
    from pxr import UsdUtils

    stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    omni.usd.get_context().attach_stage_with_callback(stage_id)
    prims = []
    for i in range(total_obj_num):
        prim = get_prim(f"/obj_{i}")
        assert prim is not None, f"Failed to get prim /obj_{i}"
        prims.append(prim)
    traced = start_simulation_and_trace(prims, duration=duration, dt=profile.time_step,
                                        fixed_step=profile.fixed_step)
    omni.usd.get_context().close_stage()
    return traced


def _push_out_of_collision(all_meshes, movable_id):
    """Move the movable mesh along the mean contact normal until it no longer intersects the others."""
    from utils.general import detect_collision

    moved = np.zeros(3)
    movable = all_meshes[movable_id]
    edge_length = np.mean(np.linalg.norm(
        movable.vertices[movable.faces[:, 0]] - movable.vertices[movable.faces[:, 1]], axis=1))
    for _ in range(100):
        contact_points, _, _, normals = detect_collision(
            [(m.vertices, m.faces, m.face_normals) for i, m in enumerate(all_meshes) if i != movable_id],
            (movable.vertices, movable.faces))
        if len(contact_points) == 0:
            break
        direction = np.mean(normals, axis=0)
        direction = (direction / np.linalg.norm(direction)).reshape(1, 3)
        movable.vertices = movable.vertices + direction * edge_length
        moved = moved + direction.reshape(3) * edge_length
    return moved


def sim_validation(mesh_list, return_trans=False, protocol=None, meters_per_unit=None) -> StabilityResult:
    """Is the last mesh stable on the others (static)? Returns a ``StabilityResult``.

    The mesh is first pushed out of collision; ``return_trans`` also returns that translation
    (scene units). The verdict follows the protocol's criterion (``utils/physics_profiles.py``)."""
    from pxr import Usd

    protocol = _protocol(protocol)
    profile = protocol.physics
    meshes = [trimesh.Trimesh(m.vertices.copy(), m.faces.copy()) for m in mesh_list]
    movable_id = len(meshes) - 1
    trans = _push_out_of_collision(meshes, movable_id)
    stage = setup_stage(Usd.Stage.CreateInMemory(), profile, meters_per_unit)
    for i, mesh in enumerate(meshes):
        convert_mesh_to_usd(stage, f"/obj_{i}", mesh.vertices, mesh.faces, i != movable_id,
                            profile, meters_per_unit, physics_iter=(255, 255))
    traced = _simulate(stage, len(meshes), protocol.total_duration, profile)
    frames = traced[str(movable_id)]
    scale = float(meters_per_unit) if meters_per_unit else None
    result = evaluate_trace(
        protocol.criterion, [f["time"] for f in frames], [f["pos"] for f in frames], [f["quat"] for f in frames],
        scale, pushout_m=float(np.linalg.norm(trans)) * (scale or 0.0),
        bbox_diagonal_m=float(np.linalg.norm(meshes[movable_id].extents)) * scale if scale else None)
    return (result, trans) if return_trans else result


def sim_scene(mesh_list, protocol=None, meters_per_unit=None, duration=10.0):
    """Simulate the whole scene (mesh 0 = static background) and print each object's final motion."""
    from pxr import Usd

    profile = _profile(protocol)
    stage = setup_stage(Usd.Stage.CreateInMemory(), profile, meters_per_unit)
    for i, mesh in enumerate(mesh_list):
        convert_mesh_to_usd(stage, f"/obj_{i}", mesh.vertices, mesh.faces, i == 0,
                            profile, meters_per_unit, physics_iter=(16, 1))
    traced = _simulate(stage, len(mesh_list), duration, profile)
    _print_final_motion(traced, meters_per_unit)
    return traced


def sim_scene_texture(tex_dict_list, protocol=None, meters_per_unit=None, duration=10.0):
    """Like ``sim_scene`` for textured meshes (``tex_dict``: vertices, faces, vt, ft, texture_path)."""
    from pxr import Usd

    profile = _profile(protocol)
    stage = setup_stage(Usd.Stage.CreateInMemory(), profile, meters_per_unit)
    for i, tex_dict in enumerate(tex_dict_list):
        convert_mesh_to_usd_texture(stage, f"/obj_{i}", tex_dict, i == 0, profile, meters_per_unit)
    traced = _simulate(stage, len(tex_dict_list), duration, profile)
    _print_final_motion(traced, meters_per_unit)
    return traced


def _print_final_motion(traced, meters_per_unit):
    for key, frames in traced.items():
        d = float(np.linalg.norm(frames[-1]["position"]))
        unit = f"{d * meters_per_unit:.3f} m" if meters_per_unit else f"{d:.4f} units"
        print(f"obj {key}: moved {unit}, rotated {frames[-1]['orientation']:.1f} deg")


def export_usd_texture(tex_dict_list, save_usd_dir, protocol=None, meters_per_unit=None):
    """One USD (+ USDZ) per object, with physics; object 0 (background) is static.

    With metric physics and a known ``meters_per_unit`` the vertices are written in meters
    (``metersPerUnit = 1``, Y up), so the assets have their real size wherever they are
    referenced: USD does not rescale a reference whose metersPerUnit differs from the stage's.
    No physics scene is authored; the stage that loads the assets defines it."""
    from pxr import Usd, UsdGeom, UsdUtils

    profile = _profile(protocol)
    if profile.metric_units and meters_per_unit:
        tex_dict_list = [dict(t, vertices=np.asarray(t["vertices"]) * float(meters_per_unit)) for t in tex_dict_list]
        meters_per_unit = 1.0
    for i, tex_dict in enumerate(tex_dict_list):
        usd_path = os.path.join(save_usd_dir, f"obj_{i}.usd")
        stage = Usd.Stage.CreateNew(usd_path)
        setup_stage(stage, profile, meters_per_unit, physics_scene=False)
        UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        convert_mesh_to_usd_texture(stage, f"/World/obj_{i}", tex_dict, i == 0, profile, meters_per_unit)
        stage.Save()
        if UsdUtils.CreateNewUsdzPackage(usd_path, usd_path.replace(".usd", ".usdz")):
            print(f"Created USDZ package for {usd_path}")
        else:
            print(f"Failed to create USDZ package for {usd_path}")
