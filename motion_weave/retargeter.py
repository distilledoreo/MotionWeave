"""Bidirectional Blender Armature <-> SOMA pose extractor, A-pose compensator, and keyframe writer."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from .inference import SomaPose
from .soma_constants import (
    SOMA_DEFAULT_HIP_HEIGHT,
    SOMA_JOINT_INDEX,
    SOMA_JOINT_NAMES,
    SOMA_NUM_JOINTS,
    SOMA_PARENT_INDICES,
    SOMA_TPOSE_GLOBAL_ROTATIONS,
)
from .soma_math import R_BLENDER_TO_SOMA, R_SOMA_TO_BLENDER, normalize

# Arm chains eligible for automatic A-pose -> T-pose compensation (joint, child_joint, canonical_soma_dir)
_APOSE_CHAINS = (
    ("LeftArm", "LeftForeArm", np.array([1.0, 0.0, 0.0], dtype=np.float32)),
    ("LeftForeArm", "LeftHand", np.array([1.0, 0.0, 0.0], dtype=np.float32)),
    ("RightArm", "RightForeArm", np.array([-1.0, 0.0, 0.0], dtype=np.float32)),
    ("RightForeArm", "RightHand", np.array([-1.0, 0.0, 0.0], dtype=np.float32)),
)


def _rotation_between_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Return 3x3 shortest-arc rotation matrix rotating unit vector v_from to v_to."""
    a = normalize(v_from.astype(np.float64))
    b = normalize(v_to.astype(np.float64))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.9999:
        return np.eye(3, dtype=np.float32)
    if dot < -0.9999:
        return np.diag([-1.0, -1.0, 1.0]).astype(np.float32)
    axis = np.cross(a, b)
    axis_len = float(np.linalg.norm(axis))
    if axis_len < 1e-7:
        return np.eye(3, dtype=np.float32)
    axis /= axis_len
    angle = math.acos(dot)
    c = math.cos(angle)
    s = math.sin(angle)
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    R = np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)
    return R.astype(np.float32)


def _mat3_from_blender(m: Matrix) -> np.ndarray:
    """Convert a Blender 3x3 or 4x4 Matrix to a normalized float32 NumPy 3x3 rotation matrix."""
    m3 = m.to_3x3().normalized()
    return np.array(
        [
            [m3[0][0], m3[0][1], m3[0][2]],
            [m3[1][0], m3[1][1], m3[1][2]],
            [m3[2][0], m3[2][1], m3[2][2]],
        ],
        dtype=np.float32,
    )


def _vec3_from_blender(v: Vector) -> np.ndarray:
    return np.array([v.x, v.y, v.z], dtype=np.float32)


@dataclass
class RigCalibration:
    """Precomputed rest-pose conversion data between a Blender Armature and SOMA model space."""

    arm_obj: bpy.types.Object
    mapping: dict[str, str]  # SOMA joint name -> Blender bone name (or "")
    bone_to_soma_basis: dict[str, np.ndarray]  # SOMA joint name -> (3, 3) M such that R_soma = R_bone_soma @ M
    rig_hip_height: float
    rig_floor_z: float
    scale_rig_to_soma: float
    arm_world_mat: Matrix
    arm_world_inv: Matrix
    arm_world_rot_np: np.ndarray  # (3, 3) normalized rotation of arm_obj.matrix_world
    ordered_mapped_joints: list[tuple[int, str, str]]  # (soma_idx, soma_name, bone_name) sorted top-down in rig hierarchy


def calibrate_rig(
    arm_obj: bpy.types.Object,
    mapping: dict[str, str],
    auto_apose_compensation: bool = True,
    scale_height: bool = True,
) -> RigCalibration:
    """Compute exact rest-pose basis matrices and height scaling for any Blender Armature."""
    if arm_obj.type != "ARMATURE":
        raise ValueError(f"Object {arm_obj.name!r} is not an Armature.")

    arm_world = arm_obj.matrix_world.copy()
    arm_world_inv = arm_world.inverted_safe()
    arm_world_rot_np = _mat3_from_blender(arm_world)

    bones = arm_obj.data.bones
    # Rest head positions and rotations in SOMA Y-up space
    rest_pos_soma: dict[str, np.ndarray] = {}
    rest_rot_soma: dict[str, np.ndarray] = {}
    rest_pos_blender: dict[str, np.ndarray] = {}

    for jname in SOMA_JOINT_NAMES:
        bname = mapping.get(jname, "")
        if not bname or bname not in bones:
            continue
        bone = bones[bname]
        m_world = arm_world @ bone.matrix_local
        p_b = _vec3_from_blender(m_world.translation)
        r_b = _mat3_from_blender(m_world)
        rest_pos_blender[jname] = p_b
        rest_pos_soma[jname] = R_BLENDER_TO_SOMA @ p_b
        rest_rot_soma[jname] = R_BLENDER_TO_SOMA @ r_b

    # Estimate floor Z and hip height in Blender meters (handles adult, child, and stylized proportions)
    hips_z_raw = float(rest_pos_blender["Hips"][2]) if "Hips" in rest_pos_blender else SOMA_DEFAULT_HIP_HEIGHT
    foot_zs = [
        float(rest_pos_blender[fj][2])
        for fj in ("LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot")
        if fj in rest_pos_blender
    ]
    if foot_zs:
        min_foot_z = min(foot_zs)
        approx_height = max(0.2, hips_z_raw - min_foot_z)
        approx_scale = approx_height / SOMA_DEFAULT_HIP_HEIGHT
        has_toes = ("LeftToeBase" in rest_pos_blender) or ("RightToeBase" in rest_pos_blender)
        default_clearance = (0.024 if has_toes else 0.075) * approx_scale
        # If the character rests on the ground plane (z ~= 0), don't push floor below arm_obj origin Z
        arm_origin_z = float(arm_world.translation.z)
        if arm_origin_z - 0.02 <= min_foot_z <= arm_origin_z + default_clearance * 1.5:
            rig_floor_z = arm_origin_z
        else:
            rig_floor_z = min_foot_z - default_clearance
    else:
        rig_floor_z = float(arm_world.translation.z)

    hips_z = float(rest_pos_blender["Hips"][2]) if "Hips" in rest_pos_blender else (rig_floor_z + SOMA_DEFAULT_HIP_HEIGHT)
    rig_hip_height = max(0.15, hips_z - rig_floor_z)
    scale_rig_to_soma = (SOMA_DEFAULT_HIP_HEIGHT / rig_hip_height) if scale_height else 1.0

    # Optional automatic A-pose arm compensation (for Rigify, VRM, UE Mannequin, etc.)
    apose_rot_soma: dict[str, np.ndarray] = {}
    if auto_apose_compensation:
        for parent_j, child_j, target_dir in _APOSE_CHAINS:
            if parent_j in rest_pos_soma and child_j in rest_pos_soma:
                vec = rest_pos_soma[child_j] - rest_pos_soma[parent_j]
                if float(np.linalg.norm(vec)) > 1e-4:
                    # Measure deviation from horizontal T-pose direction
                    cos_ang = float(np.dot(normalize(vec), target_dir))
                    if cos_ang < 0.996:  # > ~5 degrees off T-pose
                        apose_rot_soma[parent_j] = _rotation_between_vectors(vec, target_dir)
        # Propagate forearm A-pose rotation to hand if forearm was angled
        if "LeftForeArm" in apose_rot_soma:
            apose_rot_soma["LeftHand"] = apose_rot_soma["LeftForeArm"]
        if "RightForeArm" in apose_rot_soma:
            apose_rot_soma["RightHand"] = apose_rot_soma["RightForeArm"]

    # Build bone-to-SOMA basis matrix M for every mapped joint:
    # R_soma_global = R_bone_soma @ M
    bone_to_soma_basis: dict[str, np.ndarray] = {}
    for j, jname in enumerate(SOMA_JOINT_NAMES):
        if jname not in rest_rot_soma:
            continue
        r_rest = rest_rot_soma[jname]
        if jname in apose_rot_soma:
            r_eff_tpose = apose_rot_soma[jname] @ r_rest
        else:
            r_eff_tpose = r_rest
        bone_to_soma_basis[jname] = r_eff_tpose.T @ SOMA_TPOSE_GLOBAL_ROTATIONS[j]

    # Sort mapped joints top-down in SOMA anatomical hierarchy depth first (critical for studio rigs
    # with space-switching parent bones like ArmUp_fk_space.L / LegUp_fk_space.L / Head_space that
    # live at shallow edit-bone depth under RIG_main_ctr instead of under Spine/Pelvis!).
    def _soma_depth(j_idx: int) -> int:
        d = 0
        curr = j_idx
        while curr > 0:
            curr = SOMA_PARENT_INDICES[curr]
            d += 1
        return d

    def _bone_depth(bname: str) -> int:
        depth = 0
        b = bones[bname]
        while b.parent is not None:
            depth += 1
            b = b.parent
        return depth

    ordered: list[tuple[int, str, str]] = []
    for j, jname in enumerate(SOMA_JOINT_NAMES):
        bname = mapping.get(jname, "")
        if bname and bname in bones:
            ordered.append((j, jname, bname))
    ordered.sort(key=lambda item: (_soma_depth(item[0]), _bone_depth(item[2]), item[0]))

    return RigCalibration(
        arm_obj=arm_obj,
        mapping=dict(mapping),
        bone_to_soma_basis=bone_to_soma_basis,
        rig_hip_height=rig_hip_height,
        rig_floor_z=rig_floor_z,
        scale_rig_to_soma=scale_rig_to_soma,
        arm_world_mat=arm_world,
        arm_world_inv=arm_world_inv,
        arm_world_rot_np=arm_world_rot_np,
        ordered_mapped_joints=ordered,
    )


def extract_soma_pose_at_current_frame(calib: RigCalibration) -> SomaPose:
    """Read the active Blender Armature pose at the current evaluated frame as a SomaPose."""
    pose_bones = calib.arm_obj.pose.bones
    global_rots = np.empty((SOMA_NUM_JOINTS, 3, 3), dtype=np.float32)
    root_pos_soma = np.array([0.0, SOMA_DEFAULT_HIP_HEIGHT, 0.0], dtype=np.float32)

    # First pass: compute global SOMA rotations for all mapped joints
    mapped_mask = np.zeros(SOMA_NUM_JOINTS, dtype=bool)
    for j, jname in enumerate(SOMA_JOINT_NAMES):
        bname = calib.mapping.get(jname, "")
        if not bname or bname not in pose_bones or jname not in calib.bone_to_soma_basis:
            continue
        pb = pose_bones[bname]
        m_world = calib.arm_world_mat @ pb.matrix
        r_b_soma = R_BLENDER_TO_SOMA @ _mat3_from_blender(m_world)
        global_rots[j] = r_b_soma @ calib.bone_to_soma_basis[jname]
        mapped_mask[j] = True

        if j == 0:  # Hips root position
            p_b = _vec3_from_blender(m_world.translation)
            # Shift relative to rig floor and scale to SOMA meters
            p_b_rel = np.array(
                [p_b[0], p_b[1], p_b[2] - calib.rig_floor_z],
                dtype=np.float32,
            ) * calib.scale_rig_to_soma
            root_pos_soma = R_BLENDER_TO_SOMA @ p_b_rel

    # Second pass: fill any unmapped joints by inheriting parent rotation + canonical T-pose offset
    if not mapped_mask[0]:
        global_rots[0] = SOMA_TPOSE_GLOBAL_ROTATIONS[0].copy()
    for j in range(1, SOMA_NUM_JOINTS):
        if mapped_mask[j]:
            continue
        p = SOMA_PARENT_INDICES[j]
        # R_child = R_parent @ (R_tpose_parent^T @ R_tpose_child)
        rel_tpose = SOMA_TPOSE_GLOBAL_ROTATIONS[p].T @ SOMA_TPOSE_GLOBAL_ROTATIONS[j]
        global_rots[j] = global_rots[p] @ rel_tpose

    return SomaPose(root_pos=root_pos_soma, global_rot_mats=global_rots)


def extract_soma_pose_at_frame(
    context: bpy.types.Context,
    calib: RigCalibration,
    frame: int,
) -> SomaPose:
    """Evaluate the scene at `frame` and extract the corresponding SomaPose."""
    context.scene.frame_set(frame)
    return extract_soma_pose_at_current_frame(calib)


# Constraints that actually change a bone's evaluated pose-space basis (limits/volume/etc. do not).
_SPACE_ALTERING_CONSTRAINTS = frozenset(
    {
        "CHILD_OF",
        "COPY_ROTATION",
        "COPY_TRANSFORMS",
        "COPY_LOCATION",
        "ARMATURE",
        "DAMPED_TRACK",
        "TRACK_TO",
        "LOCKED_TRACK",
        "IK",
        "SPLINE_IK",
        "TRANSFORM",
    }
)


def _bone_has_active_space_constraint(pb: bpy.types.PoseBone | None) -> bool:
    if pb is None:
        return False
    for con in pb.constraints:
        if getattr(con, "mute", False):
            continue
        if float(getattr(con, "influence", 1.0)) <= 1e-4:
            continue
        if con.type in _SPACE_ALTERING_CONSTRAINTS:
            return True
    return False


def _rig_needs_constraint_solver(arm_obj: bpy.types.Object, mapped_bone_names: set[str]) -> bool:
    """Return True only if any mapped bone or ancestor has an active space-altering constraint.

    Note: `use_inherit_rotation = False` is handled analytically with zero depsgraph overhead!
    """
    bones = arm_obj.data.bones
    pose_bones = arm_obj.pose.bones
    checked: set[str] = set()
    for bname in mapped_bone_names:
        b = bones.get(bname)
        while b is not None and b.name not in checked:
            checked.add(b.name)
            if _bone_has_active_space_constraint(pose_bones.get(b.name)):
                return True
            b = b.parent
    return False


def extract_soma_clip_for_frames(
    context: bpy.types.Context,
    calib: RigCalibration,
    frames: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (root_positions_soma, global_rot_mats_soma) for `frames` from `calib.arm_obj`.

    For unconstrained rigs without NLA strips (e.g. SOMA_Rig, Mixamo), evaluates F-curves
    directly in Python with ZERO `scene.frame_set()` calls so heavy target characters
    (hair, cloth, subsurf, drivers) are never re-evaluated during source extraction.
    """
    arm_obj = calib.arm_obj
    ad = getattr(arm_obj, "animation_data", None)
    has_nla = bool(ad and getattr(ad, "nla_tracks", None) and any(not t.mute for t in ad.nla_tracks))
    mapped_bone_names = {bname for _, _, bname in calib.ordered_mapped_joints}
    can_use_fast_fcurves = (
        ad is not None
        and ad.action is not None
        and not has_nla
        and not _rig_needs_constraint_solver(arm_obj, mapped_bone_names)
    )

    if not can_use_fast_fcurves:
        root_list = []
        rot_list = []
        for f in frames:
            pose = extract_soma_pose_at_frame(context, calib, f)
            root_list.append(pose.root_pos)
            rot_list.append(pose.global_rot_mats)
        return np.stack(root_list, axis=0), np.stack(rot_list, axis=0)

    # Index F-curves per bone name and property
    bones = arm_obj.data.bones
    pose_bones = arm_obj.pose.bones
    needed_bones: set[str] = set()
    for bname in mapped_bone_names:
        b = bones.get(bname)
        while b is not None and b.name not in needed_bones:
            needed_bones.add(b.name)
            b = b.parent

    bone_fcurves: dict[str, dict[str, dict[int, object]]] = {}
    for fc in get_action_fcurves(arm_obj):
        if not fc.data_path.startswith('pose.bones["'):
            continue
        parts = fc.data_path.split('"', 2)
        bname = parts[1]
        if bname not in needed_bones:
            continue
        prop = parts[2].lstrip("].")
        if prop in ("location", "rotation_quaternion", "rotation_euler", "rotation_axis_angle", "scale"):
            bone_fcurves.setdefault(bname, {}).setdefault(prop, {})[fc.array_index] = fc

    # Sort needed bones top-down
    def _depth(b: bpy.types.Bone) -> int:
        d = 0
        curr = b
        while curr.parent is not None:
            d += 1
            curr = curr.parent
        return d

    ordered_needed = sorted((bones[n] for n in needed_bones), key=_depth)
    rest_mats = {b.name: b.matrix_local.copy() for b in ordered_needed}
    rest_inv = {b.name: b.matrix_local.inverted_safe() for b in ordered_needed}
    # Current fallback transforms for unkeyed channels
    cur_loc = {b.name: tuple(pose_bones[b.name].location) for b in ordered_needed}
    cur_quat = {b.name: tuple(pose_bones[b.name].rotation_quaternion) for b in ordered_needed}
    cur_eul = {b.name: tuple(pose_bones[b.name].rotation_euler) for b in ordered_needed}
    cur_aa = {b.name: tuple(pose_bones[b.name].rotation_axis_angle) for b in ordered_needed}
    cur_scl = {b.name: tuple(pose_bones[b.name].scale) for b in ordered_needed}
    rot_modes = {b.name: pose_bones[b.name].rotation_mode for b in ordered_needed}

    from mathutils import Euler

    num_f = len(frames)
    root_out = np.empty((num_f, 3), dtype=np.float32)
    rot_out = np.empty((num_f, SOMA_NUM_JOINTS, 3, 3), dtype=np.float32)

    for fi, frame in enumerate(frames):
        pose_mats_arm: dict[str, Matrix] = {}
        for bone in ordered_needed:
            bn = bone.name
            fcs = bone_fcurves.get(bn)

            loc = list(cur_loc[bn])
            if fcs and "location" in fcs:
                for idx, fc in fcs["location"].items():
                    loc[idx] = fc.evaluate(frame)

            rmode = rot_modes[bn]
            if rmode == "QUATERNION":
                q = list(cur_quat[bn])
                if fcs and "rotation_quaternion" in fcs:
                    for idx, fc in fcs["rotation_quaternion"].items():
                        q[idx] = fc.evaluate(frame)
                rot_m = Quaternion(q).normalized().to_matrix().to_4x4()
            elif rmode == "AXIS_ANGLE":
                aa = list(cur_aa[bn])
                if fcs and "rotation_axis_angle" in fcs:
                    for idx, fc in fcs["rotation_axis_angle"].items():
                        aa[idx] = fc.evaluate(frame)
                rot_m = Quaternion(Vector((aa[1], aa[2], aa[3])), aa[0]).to_matrix().to_4x4()
            else:
                e = list(cur_eul[bn])
                if fcs and "rotation_euler" in fcs:
                    for idx, fc in fcs["rotation_euler"].items():
                        e[idx] = fc.evaluate(frame)
                rot_m = Euler(e, rmode).to_matrix().to_4x4()

            scl = list(cur_scl[bn])
            if fcs and "scale" in fcs:
                for idx, fc in fcs["scale"].items():
                    scl[idx] = fc.evaluate(frame)
            scl_m = Matrix.Diagonal((scl[0], scl[1], scl[2], 1.0))
            m_basis = Matrix.Translation(loc) @ rot_m @ scl_m

            if bone.parent is None:
                m_base = rest_mats[bn]
            else:
                rel = rest_inv[bone.parent.name] @ rest_mats[bn]
                if bone.use_inherit_rotation:
                    m_base = pose_mats_arm[bone.parent.name] @ rel
                else:
                    head_pos = (pose_mats_arm[bone.parent.name] @ rel).translation
                    m_base = rest_mats[bn].to_3x3().to_4x4()
                    m_base.translation = head_pos

            pose_mats_arm[bn] = m_base @ m_basis

        # Convert evaluated armature matrices into SomaPose
        global_rots = np.empty((SOMA_NUM_JOINTS, 3, 3), dtype=np.float32)
        root_pos_soma = np.array([0.0, SOMA_DEFAULT_HIP_HEIGHT, 0.0], dtype=np.float32)
        mapped_mask = np.zeros(SOMA_NUM_JOINTS, dtype=bool)
        for j, jname in enumerate(SOMA_JOINT_NAMES):
            bname = calib.mapping.get(jname, "")
            if not bname or bname not in pose_mats_arm or jname not in calib.bone_to_soma_basis:
                continue
            m_world = calib.arm_world_mat @ pose_mats_arm[bname]
            r_b_soma = R_BLENDER_TO_SOMA @ _mat3_from_blender(m_world)
            global_rots[j] = r_b_soma @ calib.bone_to_soma_basis[jname]
            mapped_mask[j] = True
            if j == 0:
                p_b = _vec3_from_blender(m_world.translation)
                p_b_rel = np.array(
                    [p_b[0], p_b[1], p_b[2] - calib.rig_floor_z],
                    dtype=np.float32,
                ) * calib.scale_rig_to_soma
                root_pos_soma = R_BLENDER_TO_SOMA @ p_b_rel

        if not mapped_mask[0]:
            global_rots[0] = SOMA_TPOSE_GLOBAL_ROTATIONS[0].copy()
        for j in range(1, SOMA_NUM_JOINTS):
            if mapped_mask[j]:
                continue
            p = SOMA_PARENT_INDICES[j]
            rel_tpose = SOMA_TPOSE_GLOBAL_ROTATIONS[p].T @ SOMA_TPOSE_GLOBAL_ROTATIONS[j]
            global_rots[j] = global_rots[p] @ rel_tpose

        root_out[fi] = root_pos_soma
        rot_out[fi] = global_rots

    return root_out, rot_out


def _np_mat3_to_blender(m: np.ndarray) -> Matrix:
    return Matrix(
        (
            (float(m[0, 0]), float(m[0, 1]), float(m[0, 2])),
            (float(m[1, 0]), float(m[1, 1]), float(m[1, 2])),
            (float(m[2, 0]), float(m[2, 1]), float(m[2, 2])),
        )
    )


_HEAVY_MODIFIER_TYPES = frozenset(
    {
        "ARMATURE",
        "SUBSURF",
        "MULTIRES",
        "CLOTH",
        "SOFT_BODY",
        "PARTICLE_SYSTEM",
        "NODES",
        "CORRECTIVE_SMOOTH",
        "SHRINKWRAP",
        "SURFACE_DEFORM",
        "MESH_DEFORM",
        "SOLIDIFY",
        "DISPLACE",
        "SMOOTH",
        "LAPLACIANSMOOTH",
    }
)


def suspend_rig_deformers(arm_obj: bpy.types.Object) -> list[tuple[bpy.types.Modifier, bool]]:
    """Temporarily disable viewport evaluation on heavy mesh/hair/cloth modifiers driven by `arm_obj`.

    Returns a restore list to pass to `restore_rig_deformers()`. Dramatically accelerates
    `view_layer.update()` on production character rigs (467+ bones, hair, subsurf, clothing).
    """
    saved: list[tuple[bpy.types.Modifier, bool]] = []
    if arm_obj is None:
        return saved
    for obj in bpy.data.objects:
        if obj == arm_obj or obj.type not in ("MESH", "CURVE", "CURVES", "SURFACE", "LATTICE", "GPENCIL", "GREASEPENCIL"):
            continue
        is_bound = (obj.parent == arm_obj)
        if not is_bound:
            for mod in obj.modifiers:
                if mod.type == "ARMATURE" and getattr(mod, "object", None) == arm_obj:
                    is_bound = True
                    break
        if not is_bound:
            continue
        for mod in obj.modifiers:
            if mod.type in _HEAVY_MODIFIER_TYPES and mod.show_viewport:
                saved.append((mod, True))
                mod.show_viewport = False
    return saved


def restore_rig_deformers(saved: list[tuple[bpy.types.Modifier, bool]]) -> None:
    """Restore modifier viewport flags saved by `suspend_rig_deformers()`."""
    for mod, orig in saved:
        try:
            mod.show_viewport = orig
        except Exception:
            pass


@contextmanager
def suspended_rig_deformers(arm_obj: bpy.types.Object):
    """Context manager that pauses heavy viewport deformers on `arm_obj` and always restores them."""
    saved = suspend_rig_deformers(arm_obj)
    try:
        yield saved
    finally:
        restore_rig_deformers(saved)


def ensure_fk_mode(
    arm_obj: bpy.types.Object,
    mapped_bones: set[str] | None = None,
    keyframe_at_frame: int | None = None,
) -> int:
    """Switch limb IK/FK controllers to FK mode across Rigify, Studio FK (RIG_*), and Auto-Rig Pro.

    Auto-detects whether 0.0 or 1.0 activates FK by measuring BOTH FK constraint influences (+)
    and IK constraint influences (-). This accurately handles rigs where FK constraints have
    constant influence=1.0 and an overlapping IK constraint is driven by `1.0 - ik_fk` (as well
    as inverted rigs where FK is driven by `1.0 - ik_fk`).
    """
    import re

    fk_targets = {b for b in (mapped_bones or set()) if "fk" in b.lower()}

    def _classify_constraint(con: bpy.types.Constraint) -> int:
        """Return +1 if constraint drives FK, -1 if it drives IK, 0 otherwise."""
        if con.type == "IK":
            return -1
        sub = getattr(con, "subtarget", "")
        sub_low = sub.lower()
        cname_low = con.name.lower()
        if (fk_targets and sub in fk_targets) or "fk" in sub_low or "fk" in cname_low:
            return +1
        if "ik" in sub_low or "ik" in cname_low:
            return -1
        return 0

    # 1. Direct constraint lookup on all bones (both FK and IK constraints, keyed by side/limb)
    all_limb_cons: list[tuple[str, int, bpy.types.Constraint]] = []
    for pb in arm_obj.pose.bones:
        for con in pb.constraints:
            sign = _classify_constraint(con)
            if sign != 0:
                label = (getattr(con, "subtarget", "") or pb.name).lower()
                all_limb_cons.append((label, sign, con))

    # 2. Driver lookup: map (switch_bone_name, prop_key_lower) -> list of (sign, constraint)
    driver_limb_cons: dict[tuple[str, str], list[tuple[int, bpy.types.Constraint]]] = {}
    ad = getattr(arm_obj, "animation_data", None)
    pat_con = re.compile(r'pose\.bones\[["\'](.+?)["\']\]\.constraints\[["\'](.+?)["\']\]\.influence$')
    pat_sw = re.compile(r'pose\.bones\[["\'](.+?)["\']\]\[["\'](.+?)["\']\]')
    if ad is not None and getattr(ad, "drivers", None):
        for fdrv in ad.drivers:
            dp = getattr(fdrv, "data_path", "")
            m_con = pat_con.search(dp)
            if not m_con:
                continue
            pb_d = arm_obj.pose.bones.get(m_con.group(1))
            con_d = pb_d.constraints.get(m_con.group(2)) if pb_d else None
            if con_d is None:
                continue
            sign = _classify_constraint(con_d)
            if sign == 0:
                continue
            for var in fdrv.driver.variables:
                for tgt in var.targets:
                    tdp = getattr(tgt, "data_path", "")
                    m_sw = pat_sw.search(tdp)
                    if m_sw:
                        driver_limb_cons.setdefault((m_sw.group(1), m_sw.group(2).lower()), []).append((sign, con_d))

    switch_prop_names = ("ik_fk", "ik_fk_switch", "fk_ik", "fk_ik_switch")
    changed = 0
    changed_paths: list[tuple[bpy.types.PoseBone, str, int | float]] = []

    with suspended_rig_deformers(arm_obj):
        for pb in arm_obj.pose.bones:
            for key in list(pb.keys()):
                low = key.lower()
                if low not in switch_prop_names:
                    continue
                if isinstance(pb[key], bool) or not isinstance(pb[key], (int, float)):
                    continue

                matched_cons = list(driver_limb_cons.get((pb.name, low), ()))
                if not matched_cons:
                    pb_low = pb.name.lower()
                    side_hint = ".l" if pb_low.endswith(".l") or "_l" in pb_low else (".r" if pb_low.endswith(".r") or "_r" in pb_low else "")
                    limb_hint = "arm" if "arm" in pb_low else ("leg" if ("leg" in pb_low or "thigh" in pb_low) else "")
                    for label, sign, con in all_limb_cons:
                        if side_hint and side_hint not in label:
                            continue
                        if limb_hint == "arm" and not any(k in label for k in ("arm", "hand", "wrist")):
                            continue
                        if limb_hint == "leg" and not any(k in label for k in ("leg", "thigh", "shin", "foot")):
                            continue
                        matched_cons.append((sign, con))

                is_int_prop = isinstance(pb[key], int) and not isinstance(pb[key], bool)
                default_fk_val = 0.0 if low.startswith("fk_ik") else 1.0

                if matched_cons:
                    scores: dict[float, float] = {}
                    for cand in (0.0, 1.0):
                        pb[key] = int(cand) if is_int_prop else float(cand)
                        arm_obj.update_tag()
                        bpy.context.view_layer.update()
                        scores[cand] = sum(sign * float(c.influence) for sign, c in matched_cons)
                    # Only override standard convention if one candidate clearly maximizes (FK - IK) influence!
                    if scores[1.0] > scores[0.0] + 1e-3:
                        best_val = 1.0
                    elif scores[0.0] > scores[1.0] + 1e-3:
                        best_val = 0.0
                    else:
                        best_val = default_fk_val
                    final_val: int | float = int(best_val) if is_int_prop else float(best_val)
                else:
                    final_val = int(default_fk_val) if is_int_prop else float(default_fk_val)

                pb[key] = final_val
                changed_paths.append((pb, key, final_val))
                changed += 1

        if changed:
            arm_obj.update_tag()
            bpy.context.view_layer.update()

    # Prevent existing F-curves on ik_fk properties from snapping limbs back to IK on playback
    if changed_paths:
        target_dps = {f'pose.bones["{pb.name}"]["{key}"]' for pb, key, _ in changed_paths}
        for fc in get_action_fcurves(arm_obj):
            if fc.data_path in target_dps:
                for idx in range(len(fc.keyframe_points) - 1, -1, -1):
                    fc.keyframe_points.remove(fc.keyframe_points[idx], fast=True)
                fc.update()
        if keyframe_at_frame is not None and arm_obj.animation_data and arm_obj.animation_data.action:
            for pb, key, final_val in changed_paths:
                try:
                    pb[key] = final_val
                    arm_obj.keyframe_insert(data_path=f'pose.bones["{pb.name}"]["{key}"]', frame=keyframe_at_frame)
                except Exception:
                    pass

    return changed


def get_generated_keyframe_type() -> str:
    """Return 'GENERATED' on Blender 4.1+ or 'JITTER' on Blender 3.6-4.0."""
    try:
        items = bpy.types.Keyframe.bl_rna.properties["type"].enum_items
        if "GENERATED" in items:
            return "GENERATED"
    except Exception:
        pass
    return "JITTER"


def apply_soma_clip_to_armature(
    arm_obj: bpy.types.Object,
    calib: RigCalibration,
    root_positions_soma: np.ndarray,
    global_rot_mats_soma: np.ndarray,
    frames: list[int],
    keyframe_type: str | None = None,
    skip_endpoints: bool = False,
    frame_step: int = 1,
) -> int:
    """Write a SOMA motion clip onto a Blender Armature as keyframes.

    Uses analytical top-down bone hierarchy computation (no per-bone depsgraph overhead)
    and preserves quaternion sign & Euler continuity across frames.

    Returns:
        Number of frames written.
    """
    if arm_obj.animation_data is None:
        arm_obj.animation_data_create()
    if arm_obj.animation_data.action is None:
        arm_obj.animation_data.action = bpy.data.actions.new(f"{arm_obj.name}_Action")
    action = arm_obj.animation_data.action

    bones = arm_obj.data.bones
    pose_bones = arm_obj.pose.bones
    arm_rot_inv_bl = _np_mat3_to_blender(calib.arm_world_rot_np.T)
    inv_scale = 1.0 / max(calib.scale_rig_to_soma, 1e-6)

    # Precompute rest matrices and parent rest inverses for all bones in the armature
    rest_mats = {b.name: b.matrix_local.copy() for b in bones}
    rest_inv = {b.name: b.matrix_local.inverted_safe() for b in bones}

    # Precompute all bones sorted by hierarchy depth so intermediate unmapped bones propagate cleanly
    all_bones_ordered = list(bones)

    def _depth(b: bpy.types.Bone) -> int:
        d = 0
        curr = b
        while curr.parent is not None:
            d += 1
            curr = curr.parent
        return d

    all_bones_ordered.sort(key=_depth)

    # Reverse map: bone_name -> (soma_idx, soma_name)
    bone_to_soma_entry: dict[str, tuple[int, str]] = {
        bname: (j, jname) for j, jname, bname in calib.ordered_mapped_joints
    }
    mapped_bone_names = set(bone_to_soma_entry.keys())
    use_constraint_solver = _rig_needs_constraint_solver(arm_obj, mapped_bone_names)

    # Track previous frame rotations per bone to avoid 360° quaternion flips / Euler jumps
    prev_quats: dict[str, Quaternion] = {}
    prev_eulers: dict[str, object] = {}

    num_frames = len(frames)
    written_frames: list[int] = []
    step = max(1, int(frame_step))

    def _set_bone_transform_only(pb: bpy.types.PoseBone, q_basis: Quaternion, t_basis: Vector | None) -> None:
        bname = pb.name
        if bname in prev_quats and q_basis.dot(prev_quats[bname]) < 0.0:
            q_basis = -q_basis
        prev_quats[bname] = q_basis.copy()

        if pb.rotation_mode == "QUATERNION":
            pb.rotation_quaternion = q_basis
        elif pb.rotation_mode == "AXIS_ANGLE":
            axis, ang = q_basis.to_axis_angle()
            pb.rotation_axis_angle = (ang, axis.x, axis.y, axis.z)
        else:
            eul = (
                q_basis.to_euler(pb.rotation_mode, prev_eulers[bname])
                if bname in prev_eulers
                else q_basis.to_euler(pb.rotation_mode)
            )
            prev_eulers[bname] = eul.copy()
            pb.rotation_euler = eul

        if t_basis is not None:
            pb.location = t_basis

    def _insert_bone_keyframe(pb: bpy.types.PoseBone, has_loc: bool, frame: int) -> None:
        if pb.rotation_mode == "QUATERNION":
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        elif pb.rotation_mode == "AXIS_ANGLE":
            pb.keyframe_insert(data_path="rotation_axis_angle", frame=frame)
        else:
            pb.keyframe_insert(data_path="rotation_euler", frame=frame)
        if has_loc:
            pb.keyframe_insert(data_path="location", frame=frame)

    def _write_bone_transform(pb: bpy.types.PoseBone, q_basis: Quaternion, t_basis: Vector | None, frame: int) -> None:
        _set_bone_transform_only(pb, q_basis, t_basis)
        _insert_bone_keyframe(pb, t_basis is not None, frame)

    # Precompute which bones actually require constraint evaluation vs analytical math
    constrained_bones: set[str] = set()
    if use_constraint_solver:
        for _, _, bname in calib.ordered_mapped_joints:
            b = bones.get(bname)
            while b is not None:
                if _bone_has_active_space_constraint(pose_bones.get(b.name)):
                    constrained_bones.add(bname)
                    break
                b = b.parent

    if use_constraint_solver:
        # Detach existing action AND suspend heavy mesh/hair/cloth modifiers during constraint solving
        # so view_layer.update() never snaps bones back to stale frames or recalculates 200k vertices!
        saved_action = arm_obj.animation_data.action
        saved_slot = getattr(arm_obj.animation_data, "action_slot", None)
        solved_frames: list[tuple[int, list[tuple[str, Quaternion, Vector | None]]]] = []
        with suspended_rig_deformers(arm_obj):
            try:
                arm_obj.animation_data.action = None
                for i, frame in enumerate(frames):
                    if skip_endpoints and (i == 0 or i == num_frames - 1):
                        continue
                    if step > 1 and i > 0 and i < num_frames - 1 and (i % step) != 0:
                        continue

                    frame_records: list[tuple[str, Quaternion, Vector | None]] = []
                    # Solve grouped by SOMA anatomical depth so space-switching helper bones
                    # (e.g. LegUp_fk_space.L, ArmUp_fk_space.L, Head_space) update AFTER their anatomical parent!
                    def _soma_d(j_idx: int) -> int:
                        d = 0
                        curr = j_idx
                        while curr > 0:
                            curr = SOMA_PARENT_INDICES[curr]
                            d += 1
                        return d

                    depth_groups: list[list[tuple[int, str, str]]] = []
                    last_depth = -1
                    for item in calib.ordered_mapped_joints:
                        d = _soma_d(item[0])
                        if d != last_depth:
                            depth_groups.append([item])
                            last_depth = d
                        else:
                            depth_groups[-1].append(item)

                    for g_idx, group in enumerate(depth_groups):
                        for soma_idx, soma_name, bname in group:
                            pb = pose_bones[bname]
                            basis_m = calib.bone_to_soma_basis[soma_name]

                            r_bone_soma = global_rot_mats_soma[i, soma_idx] @ basis_m.T
                            r_bone_world_np = R_SOMA_TO_BLENDER @ r_bone_soma
                            r_arm_target = arm_rot_inv_bl @ _np_mat3_to_blender(r_bone_world_np)

                            target_pose_mat = r_arm_target.to_4x4()
                            if soma_idx == 0:
                                p_b_rel = (R_SOMA_TO_BLENDER @ root_positions_soma[i]) * inv_scale
                                p_world = Vector((float(p_b_rel[0]), float(p_b_rel[1]), float(p_b_rel[2] + calib.rig_floor_z)))
                                target_pose_mat.translation = calib.arm_world_inv @ p_world
                            else:
                                target_pose_mat.translation = pb.matrix.translation

                            local_mat = arm_obj.convert_space(
                                pose_bone=pb,
                                matrix=target_pose_mat,
                                from_space="POSE",
                                to_space="LOCAL",
                            )
                            q_basis = local_mat.to_quaternion().normalized()
                            t_basis = local_mat.to_translation() if soma_idx == 0 else None
                            _set_bone_transform_only(pb, q_basis, t_basis)
                            frame_records.append((bname, prev_quats[bname].copy(), t_basis.copy() if t_basis is not None else None))
                        if g_idx < len(depth_groups) - 1:
                            bpy.context.view_layer.update()

                    solved_frames.append((frame, frame_records))
            finally:
                arm_obj.animation_data.action = saved_action
                if saved_slot is not None and hasattr(arm_obj.animation_data, "action_slot"):
                    try:
                        arm_obj.animation_data.action_slot = saved_slot
                    except Exception:
                        pass

        # Reset continuity trackers and bulk-insert all solved keyframes with zero depsgraph churn
        prev_quats.clear()
        prev_eulers.clear()
        for frame, frame_records in solved_frames:
            for bname, q_basis, t_basis in frame_records:
                _write_bone_transform(pose_bones[bname], q_basis, t_basis, frame)
            written_frames.append(frame)
    else:
        # Fast analytical top-down path (ZERO view_layer.update() calls! Handles use_inherit_rotation=False natively!)
        # Restrict traversal to mapped bones and their ancestors so 467-bone studio rigs skip facial/cloth bones!
        needed_bone_names: set[str] = set()
        for bname in mapped_bone_names:
            b = bones.get(bname)
            while b is not None and b.name not in needed_bone_names:
                needed_bone_names.add(b.name)
                b = b.parent
        needed_bones_ordered = [b for b in all_bones_ordered if b.name in needed_bone_names]

        for i, frame in enumerate(frames):
            if skip_endpoints and (i == 0 or i == num_frames - 1):
                continue
            if step > 1 and i > 0 and i < num_frames - 1 and (i % step) != 0:
                continue

            pose_mats_arm: dict[str, Matrix] = {}

            for bone in needed_bones_ordered:
                bname = bone.name
                pb = pose_bones[bname]

                if bone.parent is not None:
                    rel = rest_inv[bone.parent.name] @ rest_mats[bname]
                    if bone.use_inherit_rotation:
                        m_base = pose_mats_arm[bone.parent.name] @ rel
                    else:
                        head_pos = (pose_mats_arm[bone.parent.name] @ rel).translation
                        m_base = rest_mats[bname].to_3x3().to_4x4()
                        m_base.translation = head_pos
                else:
                    m_base = rest_mats[bname].copy()

                entry = bone_to_soma_entry.get(bname)
                if entry is None:
                    pose_mats_arm[bname] = m_base @ pb.matrix_basis
                    continue

                soma_idx, soma_name = entry
                basis_m = calib.bone_to_soma_basis[soma_name]

                r_bone_soma = global_rot_mats_soma[i, soma_idx] @ basis_m.T
                r_bone_world_np = R_SOMA_TO_BLENDER @ r_bone_soma
                r_arm_target = arm_rot_inv_bl @ _np_mat3_to_blender(r_bone_world_np)

                m_base_rot = m_base.to_3x3().normalized()
                r_basis = m_base_rot.inverted_safe() @ r_arm_target
                q_basis = r_basis.to_quaternion().normalized()

                t_basis = None
                if soma_idx == 0:
                    p_b_rel = (R_SOMA_TO_BLENDER @ root_positions_soma[i]) * inv_scale
                    p_world = Vector((float(p_b_rel[0]), float(p_b_rel[1]), float(p_b_rel[2] + calib.rig_floor_z)))
                    p_arm_target = calib.arm_world_inv @ p_world
                    t_basis = m_base.inverted_safe() @ p_arm_target

                m_basis = Matrix.Translation(t_basis or Vector((0.0, 0.0, 0.0))) @ q_basis.to_matrix().to_4x4()
                pose_mats_arm[bname] = m_base @ m_basis
                _write_bone_transform(pb, q_basis, t_basis, frame)

            written_frames.append(frame)

    # Tag written keyframes with keyframe_type (e.g. 'GENERATED' / 'JITTER' so Clear Generated works cleanly!)
    if written_frames and action is not None:
        resolved_type = keyframe_type or get_generated_keyframe_type()
        written_set = set(written_frames)
        mapped_bone_names = {bname for _, _, bname in calib.ordered_mapped_joints}
        for fc in get_action_fcurves(arm_obj):
            # Only tag F-curves belonging to mapped pose bones
            if not fc.data_path.startswith('pose.bones["'):
                continue
            bname = fc.data_path.split('"', 2)[1]
            if bname not in mapped_bone_names:
                continue
            for kp in fc.keyframe_points:
                f_int = int(round(kp.co.x))
                if abs(kp.co.x - f_int) < 0.01 and f_int in written_set:
                    kp.type = resolved_type

    return len(written_frames)


def get_action_fcurves(arm_obj: bpy.types.Object) -> list:
    """Return F-curves for `arm_obj`'s active Action across Blender 3.6-4.x and Blender 5.0+ Slotted Actions."""
    ad = getattr(arm_obj, "animation_data", None)
    if ad is None or ad.action is None:
        return []
    action = ad.action
    # Blender 3.6 - 4.x: direct Action.fcurves
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    # Blender 5.0+: Slotted Actions / Channelbags
    try:
        from bpy_extras import anim_utils

        cb = anim_utils.animdata_get_channelbag_for_assigned_slot(ad)
        if cb is not None and hasattr(cb, "fcurves"):
            return list(cb.fcurves)
    except Exception:
        pass
    # Fallback: scan layers/strips/channelbags directly
    slot = getattr(ad, "action_slot", None)
    fcurves = []
    for layer in getattr(action, "layers", ()):
        for strip in getattr(layer, "strips", ()):
            if slot is not None and hasattr(strip, "channelbag"):
                cb = strip.channelbag(slot)
                if cb is not None and hasattr(cb, "fcurves"):
                    fcurves.extend(cb.fcurves)
                    continue
            for cb in getattr(strip, "channelbags", ()):
                if hasattr(cb, "fcurves"):
                    fcurves.extend(cb.fcurves)
    return fcurves
