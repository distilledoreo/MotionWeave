"""Native 30-joint SOMA Armature generator, optional proxy mannequin mesh, and demo keyposes."""

from __future__ import annotations

import math
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

from .soma_constants import (
    SOMA_DEFAULT_HIP_HEIGHT,
    SOMA_JOINT_INDEX,
    SOMA_JOINT_NAMES,
    SOMA_LOCAL_OFFSETS,
    SOMA_NUM_JOINTS,
    SOMA_PARENT_INDICES,
    SOMA_TPOSE_GLOBAL_ROTATIONS,
)
from .soma_math import R_SOMA_TO_BLENDER, fk_soma_world_positions

# Preferred child bone used to aim each bone's tail visually in Blender's viewport.
_PREFERRED_TAIL_CHILD: dict[str, str] = {
    "Hips": "Spine1",
    "Spine1": "Spine2",
    "Spine2": "Chest",
    "Chest": "Neck1",
    "Neck1": "Neck2",
    "Neck2": "Head",
    "LeftShoulder": "LeftArm",
    "LeftArm": "LeftForeArm",
    "LeftForeArm": "LeftHand",
    "LeftHand": "LeftHandMiddleEnd",
    "RightShoulder": "RightArm",
    "RightArm": "RightForeArm",
    "RightForeArm": "RightHand",
    "RightHand": "RightHandMiddleEnd",
    "LeftLeg": "LeftShin",
    "LeftShin": "LeftFoot",
    "LeftFoot": "LeftToeBase",
    "RightLeg": "RightShin",
    "RightShin": "RightFoot",
    "RightFoot": "RightToeBase",
}

_LEAF_TAIL_OFFSETS_BLENDER: dict[str, tuple[float, float, float]] = {
    "Head": (0.0, 0.0, 0.16),
    "Jaw": (0.0, -0.05, -0.03),
    "LeftEye": (0.0, -0.04, 0.0),
    "RightEye": (0.0, -0.04, 0.0),
    "LeftHandThumbEnd": (0.04, -0.02, 0.0),
    "LeftHandMiddleEnd": (0.05, 0.0, 0.0),
    "RightHandThumbEnd": (-0.04, -0.02, 0.0),
    "RightHandMiddleEnd": (-0.05, 0.0, 0.0),
    "LeftToeBase": (0.0, -0.07, 0.0),
    "RightToeBase": (0.0, -0.07, 0.0),
}


def compute_soma_tpose_blender_positions() -> np.ndarray:
    """Return (30, 3) T-pose joint head positions in Blender Z-up meters."""
    root = np.array([0.0, SOMA_DEFAULT_HIP_HEIGHT, 0.0], dtype=np.float32)
    soma_wpos = fk_soma_world_positions(root, SOMA_TPOSE_GLOBAL_ROTATIONS, SOMA_LOCAL_OFFSETS)
    return np.einsum("ab,jb->ja", R_SOMA_TO_BLENDER, soma_wpos)


def create_soma_armature(
    context: bpy.types.Context,
    name: str = "SOMA_Rig",
    add_mannequin_mesh: bool = True,
) -> bpy.types.Object:
    """Create a clean, ready-to-animate 30-joint SOMA Armature in Blender Z-up space."""
    if context.mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass

    arm_data = bpy.data.armatures.new(name)
    arm_data.display_type = "OCTAHEDRAL"
    arm_obj = bpy.data.objects.new(name, arm_data)
    arm_obj.show_in_front = True
    context.collection.objects.link(arm_obj)

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    context.view_layer.objects.active = arm_obj

    positions_b = compute_soma_tpose_blender_positions()

    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = arm_data.edit_bones
    created: dict[str, bpy.types.EditBone] = {}

    for j, jname in enumerate(SOMA_JOINT_NAMES):
        eb = edit_bones.new(jname)
        head = Vector(positions_b[j].tolist())
        eb.head = head

        child_name = _PREFERRED_TAIL_CHILD.get(jname)
        if child_name is not None:
            c_idx = SOMA_JOINT_INDEX[child_name]
            tail = Vector(positions_b[c_idx].tolist())
            if (tail - head).length < 0.02:
                tail = head + Vector((0.0, 0.0, 0.05))
            eb.tail = tail
        else:
            off = _LEAF_TAIL_OFFSETS_BLENDER.get(jname, (0.0, 0.0, 0.05))
            eb.tail = head + Vector(off)

        # Keep clean zero roll aligned with canonical axes
        eb.roll = 0.0
        created[jname] = eb

    for j, jname in enumerate(SOMA_JOINT_NAMES):
        p_idx = SOMA_PARENT_INDICES[j]
        if p_idx >= 0:
            pname = SOMA_JOINT_NAMES[p_idx]
            eb = created[jname]
            eb.parent = created[pname]
            # Connect visually where child head matches parent tail
            eb.use_connect = (eb.head - created[pname].tail).length < 1e-4

    bpy.ops.object.mode_set(mode="OBJECT")

    # Ensure every pose bone uses QUATERNION rotation mode for clean interpolation
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"

    # Mark rig metadata on object for instant recognition
    arm_obj["motion_weave_rig_type"] = "SOMA"

    if add_mannequin_mesh:
        _attach_proxy_mannequin(context, arm_obj)

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    context.view_layer.objects.active = arm_obj
    return arm_obj


def _attach_proxy_mannequin(context: bpy.types.Context, arm_obj: bpy.types.Object) -> None:
    """Create lightweight bone-parented primitive capsules/boxes so the rig is immediately readable."""
    col = bpy.data.collections.new(f"{arm_obj.name}_Mannequin")
    context.collection.children.link(col)

    mat = bpy.data.materials.get("MotionWeave_MannequinMat")
    if mat is None:
        mat = bpy.data.materials.new("MotionWeave_MannequinMat")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.28, 0.52, 0.82, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.45

    segments = [
        ("Hips", 0.11, 0.09),
        ("Spine1", 0.10, 0.08),
        ("Spine2", 0.11, 0.09),
        ("Chest", 0.13, 0.10),
        ("Neck1", 0.045, 0.045),
        ("Head", 0.09, 0.09),
        ("LeftArm", 0.045, 0.045),
        ("LeftForeArm", 0.038, 0.038),
        ("LeftHand", 0.035, 0.022),
        ("RightArm", 0.045, 0.045),
        ("RightForeArm", 0.038, 0.038),
        ("RightHand", 0.035, 0.022),
        ("LeftLeg", 0.065, 0.065),
        ("LeftShin", 0.048, 0.048),
        ("LeftFoot", 0.045, 0.035),
        ("RightLeg", 0.065, 0.065),
        ("RightShin", 0.048, 0.048),
        ("RightFoot", 0.045, 0.035),
    ]

    for bname, rx, rz in segments:
        bone = arm_obj.data.bones.get(bname)
        if bone is None:
            continue
        length = max(bone.length, 0.06)
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        obj = context.active_object
        obj.name = f"{arm_obj.name}_{bname}_Proxy"
        # Move into mannequin collection
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)

        obj.scale = (rx * 2.0, length * 0.92, rz * 2.0)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        # Shift vertices along +Y so origin sits at bone head (Blender bone local +Y is head->tail)
        for v in obj.data.vertices:
            v.co.y += length * 0.5

        if mat.name not in obj.data.materials:
            obj.data.materials.append(mat)

        # Parent directly to bone
        obj.parent = arm_obj
        obj.parent_type = "BONE"
        obj.parent_bone = bname
        # Offset matrix because BONE parenting attaches at bone tail in Blender
        obj.matrix_parent_inverse = Matrix.Translation((0.0, -length, 0.0))


def create_demo_keyposes(context: bpy.types.Context, arm_obj: bpy.types.Object) -> tuple[int, int, int]:
    """Populate 3 expressive user keyposes (frames 1, 35, 70) on a SOMA rig for instant testing."""
    scene = context.scene
    if arm_obj.animation_data is None:
        arm_obj.animation_data_create()
    if arm_obj.animation_data.action is None:
        arm_obj.animation_data.action = bpy.data.actions.new(f"{arm_obj.name}_DemoAction")

    def _reset_pose() -> None:
        for pb in arm_obj.pose.bones:
            pb.location = (0.0, 0.0, 0.0)
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)

    def _rotate_bone_world(bname: str, axis: str, deg: float) -> None:
        pb = arm_obj.pose.bones.get(bname)
        if pb is None:
            return
        # Convert world-axis rotation into bone local space
        rot_w = Matrix.Rotation(math.radians(deg), 3, axis)
        b_rot = pb.bone.matrix_local.to_3x3()
        rot_local = b_rot.transposed() @ rot_w @ b_rot
        pb.rotation_quaternion = (pb.rotation_quaternion @ rot_local.to_quaternion()).normalized()

    def _key_all_user(frame: int) -> None:
        for pb in arm_obj.pose.bones:
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            if pb.name == "Hips":
                pb.keyframe_insert(data_path="location", frame=frame)
        # Ensure keyframe type is KEYFRAME (user keyframe)
        from .retargeter import get_action_fcurves

        for fc in get_action_fcurves(arm_obj):
            for kp in fc.keyframe_points:
                if abs(kp.co.x - frame) < 0.01:
                    kp.type = "KEYFRAME"

    # Frame 1: Relaxed standing pose (arms down from T-pose)
    _reset_pose()
    _rotate_bone_world("LeftArm", "Y", 72.0)
    _rotate_bone_world("RightArm", "Y", -72.0)
    _rotate_bone_world("LeftForeArm", "Z", -12.0)
    _rotate_bone_world("RightForeArm", "Z", 12.0)
    _key_all_user(1)

    # Frame 35: Stepped 1.3m forward (-Y in Blender) and turned 35° left (+Z)
    _reset_pose()
    hips = arm_obj.pose.bones.get("Hips")
    if hips is not None:
        # Move hips in Blender world space (0, -1.3, -0.04) -> bone local space
        b_rot = hips.bone.matrix_local.to_3x3()
        hips.location = b_rot.transposed() @ Vector((0.0, -1.3, -0.04))
    _rotate_bone_world("Hips", "Z", 35.0)
    _rotate_bone_world("LeftArm", "Y", 68.0)
    _rotate_bone_world("RightArm", "Y", -68.0)
    _rotate_bone_world("Spine2", "X", -8.0)
    _key_all_user(35)

    # Frame 70: Stepped further to (-0.6, -2.4, -0.22) into an athletic crouch/ready pose
    _reset_pose()
    if hips is not None:
        b_rot = hips.bone.matrix_local.to_3x3()
        hips.location = b_rot.transposed() @ Vector((-0.6, -2.4, -0.22))
    _rotate_bone_world("Hips", "Z", 75.0)
    _rotate_bone_world("LeftLeg", "X", -45.0)
    _rotate_bone_world("LeftShin", "X", 70.0)
    _rotate_bone_world("LeftFoot", "X", -25.0)
    _rotate_bone_world("RightLeg", "X", -45.0)
    _rotate_bone_world("RightShin", "X", 70.0)
    _rotate_bone_world("RightFoot", "X", -25.0)
    _rotate_bone_world("Spine1", "X", -18.0)
    _rotate_bone_world("LeftArm", "Y", 55.0)
    _rotate_bone_world("RightArm", "Y", -55.0)
    _rotate_bone_world("LeftForeArm", "X", -45.0)
    _rotate_bone_world("RightForeArm", "X", -45.0)
    _key_all_user(70)

    scene.frame_start = 1
    scene.frame_end = 75
    scene.frame_set(1)
    return (1, 35, 70)
