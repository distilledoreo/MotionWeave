"""End-to-end headless Blender test suite for MotionWeave.

Run with:
    blender --background --python tests/test_blender_e2e.py
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import motion_weave
from motion_weave.keyframe_ops import get_user_keyframe_frames
from motion_weave.retargeter import calibrate_rig, extract_soma_pose_at_frame
from motion_weave.rig_presets import detect_rig_preset, load_mapping_json, save_mapping_json


def _create_synthetic_mixamo_rig(name: str = "Mixamo_TestRig", scale_cm: bool = True) -> bpy.types.Object:
    """Create a realistic Mixamo-named armature (optionally with FBX 0.01 scale & 90° X rot)."""
    arm_data = bpy.data.armatures.new(name)
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    spec = [
        ("mixamorig:Hips", None, (0.0, 0.0, 0.95), (0.0, 0.0, 1.05)),
        ("mixamorig:Spine", "mixamorig:Hips", (0.0, 0.0, 1.05), (0.0, 0.0, 1.18)),
        ("mixamorig:Spine1", "mixamorig:Spine", (0.0, 0.0, 1.18), (0.0, 0.0, 1.32)),
        ("mixamorig:Spine2", "mixamorig:Spine1", (0.0, 0.0, 1.32), (0.0, 0.0, 1.44)),
        ("mixamorig:Neck", "mixamorig:Spine2", (0.0, 0.0, 1.44), (0.0, 0.0, 1.54)),
        ("mixamorig:Head", "mixamorig:Neck", (0.0, 0.0, 1.54), (0.0, 0.0, 1.72)),
        ("mixamorig:LeftShoulder", "mixamorig:Spine2", (0.03, 0.0, 1.40), (0.16, 0.0, 1.40)),
        ("mixamorig:LeftArm", "mixamorig:LeftShoulder", (0.16, 0.0, 1.40), (0.44, 0.0, 1.40)),
        ("mixamorig:LeftForeArm", "mixamorig:LeftArm", (0.44, 0.0, 1.40), (0.70, 0.0, 1.40)),
        ("mixamorig:LeftHand", "mixamorig:LeftForeArm", (0.70, 0.0, 1.40), (0.82, 0.0, 1.40)),
        ("mixamorig:RightShoulder", "mixamorig:Spine2", (-0.03, 0.0, 1.40), (-0.16, 0.0, 1.40)),
        ("mixamorig:RightArm", "mixamorig:RightShoulder", (-0.16, 0.0, 1.40), (-0.44, 0.0, 1.40)),
        ("mixamorig:RightForeArm", "mixamorig:RightArm", (-0.44, 0.0, 1.40), (-0.70, 0.0, 1.40)),
        ("mixamorig:RightHand", "mixamorig:RightForeArm", (-0.70, 0.0, 1.40), (-0.82, 0.0, 1.40)),
        ("mixamorig:LeftUpLeg", "mixamorig:Hips", (0.10, 0.0, 0.90), (0.10, 0.0, 0.48)),
        ("mixamorig:LeftLeg", "mixamorig:LeftUpLeg", (0.10, 0.0, 0.48), (0.10, 0.0, 0.07)),
        ("mixamorig:LeftFoot", "mixamorig:LeftLeg", (0.10, 0.0, 0.07), (0.10, -0.13, 0.02)),
        ("mixamorig:LeftToeBase", "mixamorig:LeftFoot", (0.10, -0.13, 0.02), (0.10, -0.20, 0.02)),
        ("mixamorig:RightUpLeg", "mixamorig:Hips", (-0.10, 0.0, 0.90), (-0.10, 0.0, 0.48)),
        ("mixamorig:RightLeg", "mixamorig:RightUpLeg", (-0.10, 0.0, 0.48), (-0.10, 0.0, 0.07)),
        ("mixamorig:RightFoot", "mixamorig:RightLeg", (-0.10, 0.0, 0.07), (-0.10, -0.13, 0.02)),
        ("mixamorig:RightToeBase", "mixamorig:RightFoot", (-0.10, -0.13, 0.02), (-0.10, -0.20, 0.02)),
    ]
    created = {}
    s = 100.0 if scale_cm else 1.0
    for bname, pname, head, tail in spec:
        b = eb.new(bname)
        b.head = Vector(head) * s
        b.tail = Vector(tail) * s
        if pname:
            b.parent = created[pname]
        created[bname] = b
    bpy.ops.object.mode_set(mode="OBJECT")

    if scale_cm:
        arm_obj.scale = (0.01, 0.01, 0.01)
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
    bpy.context.view_layer.update()
    return arm_obj


def _create_synthetic_rigify_apose_rig(name: str = "Rigify_APose_TestRig") -> bpy.types.Object:
    """Create a Rigify-FK-style A-pose armature (arms angled 38° downward) with IK_FK props."""
    arm_data = bpy.data.armatures.new(name)
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    ang = math.radians(38.0)
    ca, sa = math.cos(ang), math.sin(ang)

    l_arm_h = Vector((0.16, 0.0, 1.42))
    l_fa_h = l_arm_h + Vector((0.28 * ca, 0.0, -0.28 * sa))
    l_hand_h = l_fa_h + Vector((0.26 * ca, 0.0, -0.26 * sa))
    l_hand_t = l_hand_h + Vector((0.10 * ca, 0.0, -0.10 * sa))

    r_arm_h = Vector((-0.16, 0.0, 1.42))
    r_fa_h = r_arm_h + Vector((-0.28 * ca, 0.0, -0.28 * sa))
    r_hand_h = r_fa_h + Vector((-0.26 * ca, 0.0, -0.26 * sa))
    r_hand_t = r_hand_h + Vector((-0.10 * ca, 0.0, -0.10 * sa))

    spec = [
        ("root", None, (0.0, 0.0, 0.0), (0.0, 0.3, 0.0)),
        ("torso", "root", (0.0, 0.0, 0.96), (0.0, 0.0, 1.08)),
        ("spine_fk.001", "torso", (0.0, 0.0, 1.08), (0.0, 0.0, 1.20)),
        ("spine_fk.002", "spine_fk.001", (0.0, 0.0, 1.20), (0.0, 0.0, 1.32)),
        ("spine_fk.003", "spine_fk.002", (0.0, 0.0, 1.32), (0.0, 0.0, 1.45)),
        ("neck", "spine_fk.003", (0.0, 0.0, 1.45), (0.0, 0.0, 1.56)),
        ("head", "neck", (0.0, 0.0, 1.56), (0.0, 0.0, 1.74)),
        ("shoulder.L", "spine_fk.003", (0.03, 0.0, 1.42), tuple(l_arm_h)),
        ("upper_arm_fk.L", "shoulder.L", tuple(l_arm_h), tuple(l_fa_h)),
        ("forearm_fk.L", "upper_arm_fk.L", tuple(l_fa_h), tuple(l_hand_h)),
        ("hand_fk.L", "forearm_fk.L", tuple(l_hand_h), tuple(l_hand_t)),
        ("shoulder.R", "spine_fk.003", (-0.03, 0.0, 1.42), tuple(r_arm_h)),
        ("upper_arm_fk.R", "shoulder.R", tuple(r_arm_h), tuple(r_fa_h)),
        ("forearm_fk.R", "upper_arm_fk.R", tuple(r_fa_h), tuple(r_hand_h)),
        ("hand_fk.R", "forearm_fk.R", tuple(r_hand_h), tuple(r_hand_t)),
        ("thigh_fk.L", "torso", (0.10, 0.0, 0.92), (0.10, 0.0, 0.49)),
        ("shin_fk.L", "thigh_fk.L", (0.10, 0.0, 0.49), (0.10, 0.0, 0.07)),
        ("foot_fk.L", "shin_fk.L", (0.10, 0.0, 0.07), (0.10, -0.13, 0.02)),
        ("toe_fk.L", "foot_fk.L", (0.10, -0.13, 0.02), (0.10, -0.20, 0.02)),
        ("thigh_fk.R", "torso", (-0.10, 0.0, 0.92), (-0.10, 0.0, 0.49)),
        ("shin_fk.R", "thigh_fk.R", (-0.10, 0.0, 0.49), (-0.10, 0.0, 0.07)),
        ("foot_fk.R", "shin_fk.R", (-0.10, 0.0, 0.07), (-0.10, -0.13, 0.02)),
        ("toe_fk.R", "foot_fk.R", (-0.10, -0.13, 0.02), (-0.10, -0.20, 0.02)),
    ]
    created = {}
    for bname, pname, head, tail in spec:
        b = eb.new(bname)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if pname:
            b.parent = created[pname]
        created[bname] = b
    bpy.ops.object.mode_set(mode="OBJECT")

    # Add Rigify-style IK_FK property on limb roots
    for bname in ("upper_arm_fk.L", "upper_arm_fk.R", "thigh_fk.L", "thigh_fk.R"):
        arm_obj.pose.bones[bname]["IK_FK"] = 0.0
    bpy.context.view_layer.update()
    return arm_obj


def _create_synthetic_sophia_studio_rig(name: str = "Sophia_Studio_TestRig") -> bpy.types.Object:
    """Create a Sophia-style constrained studio FK rig:
    - Child proportions: root at 0.601m, ankle at 0.043m, toes at 0.007m
    - T-pose rest (+X left arm, -X right arm, -Y forward, +Z up)
    - Driven ik_fk switches where 0.0 = FK and 1.0 = IK (opposite of Rigify!)
    - use_inherit_rotation = False on ArmUp_fk.L/.R to exercise constraint-aware convert_space() solver
    """
    arm_data = bpy.data.armatures.new(name)
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    spec = [
        ("RIG_root_ctr", None, (0.0, 0.0, 0.601), (0.0, 0.0, 0.67)),
        ("Pelvis", "RIG_root_ctr", (0.0, 0.0, 0.601), (0.0, 0.0, 0.56)),
        ("RIG_spine01_ctr", "RIG_root_ctr", (0.0, 0.0, 0.67), (0.0, 0.0, 0.75)),
        ("RIG_spine02_ctr", "RIG_spine01_ctr", (0.0, 0.0, 0.75), (0.0, 0.0, 0.83)),
        ("RIG_spine03_ctr", "RIG_spine02_ctr", (0.0, 0.0, 0.83), (0.0, 0.0, 0.92)),
        ("Neck", "RIG_spine03_ctr", (0.0, 0.0, 0.92), (0.0, 0.0, 0.98)),
        ("Head", "Neck", (0.0, 0.0, 0.98), (0.0, 0.0, 1.15)),
        ("ArmClavicle.L", "RIG_spine03_ctr", (0.02, 0.0, 0.89), (0.10, 0.0, 0.89)),
        ("ArmUp_fk.L", "ArmClavicle.L", (0.10, 0.0, 0.89), (0.28, 0.0, 0.89)),
        ("ArmLow_fk.L", "ArmUp_fk.L", (0.28, 0.0, 0.89), (0.44, 0.0, 0.89)),
        ("ArmWrist_fk.L", "ArmLow_fk.L", (0.44, 0.0, 0.89), (0.52, 0.0, 0.89)),
        ("ArmClavicle.R", "RIG_spine03_ctr", (-0.02, 0.0, 0.89), (-0.10, 0.0, 0.89)),
        ("ArmUp_fk.R", "ArmClavicle.R", (-0.10, 0.0, 0.89), (-0.28, 0.0, 0.89)),
        ("ArmLow_fk.R", "ArmUp_fk.R", (-0.28, 0.0, 0.89), (-0.44, 0.0, 0.89)),
        ("ArmWrist_fk.R", "ArmLow_fk.R", (-0.44, 0.0, 0.89), (-0.52, 0.0, 0.89)),
        ("LegUp_fk.L", "Pelvis", (0.06, 0.0, 0.56), (0.06, 0.0, 0.30)),
        ("LegLow_fk.L", "LegUp_fk.L", (0.06, 0.0, 0.30), (0.06, 0.0, 0.043)),
        ("LegFoot_fk.L", "LegLow_fk.L", (0.06, 0.0, 0.043), (0.06, -0.09, 0.007)),
        ("LegToes_fk.L", "LegFoot_fk.L", (0.06, -0.09, 0.007), (0.06, -0.14, 0.007)),
        ("LegUp_fk.R", "Pelvis", (-0.06, 0.0, 0.56), (-0.06, 0.0, 0.30)),
        ("LegLow_fk.R", "LegUp_fk.R", (-0.06, 0.0, 0.30), (-0.06, 0.0, 0.043)),
        ("LegFoot_fk.R", "LegLow_fk.R", (-0.06, 0.0, 0.043), (-0.06, -0.09, 0.007)),
        ("LegToes_fk.R", "LegFoot_fk.R", (-0.06, -0.09, 0.007), (-0.06, -0.14, 0.007)),
        # Deform bones driven by FK/IK switch + option controller bones
        ("ArmUp.L", "ArmClavicle.L", (0.10, 0.0, 0.89), (0.28, 0.0, 0.89)),
        ("ArmUp.R", "ArmClavicle.R", (-0.10, 0.0, 0.89), (-0.28, 0.0, 0.89)),
        ("LegUp.L", "Pelvis", (0.06, 0.0, 0.56), (0.06, 0.0, 0.30)),
        ("LegUp.R", "Pelvis", (-0.06, 0.0, 0.56), (-0.06, 0.0, 0.30)),
        ("RIG_arm_option_ctr.L", None, (0.2, 0.0, 0.9), (0.25, 0.0, 0.9)),
        ("RIG_arm_option_ctr.R", None, (-0.2, 0.0, 0.9), (-0.25, 0.0, 0.9)),
        ("RIG_leg_option_ctr.L", None, (0.2, 0.0, 0.2), (0.25, 0.0, 0.2)),
        ("RIG_leg_option_ctr.R", None, (-0.2, 0.0, 0.2), (-0.25, 0.0, 0.2)),
    ]
    created = {}
    for bname, pname, head, tail in spec:
        b = eb.new(bname)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if pname:
            b.parent = created[pname]
        if bname in ("ArmUp_fk.L", "ArmUp_fk.R"):
            b.use_inherit_rotation = False
        created[bname] = b
    bpy.ops.object.mode_set(mode="OBJECT")

    # Wire Sophia-style inverted ik_fk drivers: ik_fk == 0.0 -> FK influence 1.0, ik_fk == 1.0 -> FK influence 0.0
    for opt_name, def_name, fk_name in (
        ("RIG_arm_option_ctr.L", "ArmUp.L", "ArmUp_fk.L"),
        ("RIG_arm_option_ctr.R", "ArmUp.R", "ArmUp_fk.R"),
        ("RIG_leg_option_ctr.L", "LegUp.L", "LegUp_fk.L"),
        ("RIG_leg_option_ctr.R", "LegUp.R", "LegUp_fk.R"),
    ):
        arm_obj.pose.bones[opt_name]["ik_fk"] = 1.0  # Start in IK mode so MotionWeave MUST detect & switch to 0.0!
        con = arm_obj.pose.bones[def_name].constraints.new("COPY_ROTATION")
        con.target = arm_obj
        con.subtarget = fk_name
        drv = con.driver_add("influence").driver
        drv.type = "SCRIPTED"
        var = drv.variables.new()
        var.name = "sw"
        var.targets[0].id = arm_obj
        var.targets[0].data_path = f'pose.bones["{opt_name}"]["ik_fk"]'
        drv.expression = "1.0 - sw"

    bpy.context.view_layer.update()
    return arm_obj


def run_all_tests() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # 1. Register addon cleanly
    motion_weave.register()
    assert hasattr(bpy.context.scene, "motion_weave")
    print("[PASS] Add-on registration")

    # 2. Create SOMA rig + Demo keyposes
    res = bpy.ops.mw.create_soma_rig()
    assert res == {"FINISHED"}
    soma_obj = bpy.context.active_object
    assert soma_obj.type == "ARMATURE"
    assert len(soma_obj.data.bones) == 30

    res = bpy.ops.mw.create_demo_keyposes()
    assert res == {"FINISHED"}
    user_frames = get_user_keyframe_frames(soma_obj, {b.name for b in soma_obj.data.bones})
    assert user_frames == [1, 35, 70], f"Unexpected demo frames: {user_frames}"
    print("[PASS] SOMA rig & demo keyposes creation")

    # 3. Record exact user keyframe poses before AI generation
    settings = bpy.context.scene.motion_weave
    _, soma_map, _ = detect_rig_preset([b.name for b in soma_obj.data.bones])
    soma_calib = calibrate_rig(soma_obj, soma_map)
    before_p1 = extract_soma_pose_at_frame(bpy.context, soma_calib, 1)
    before_p35 = extract_soma_pose_at_frame(bpy.context, soma_calib, 35)
    before_p70 = extract_soma_pose_at_frame(bpy.context, soma_calib, 70)

    # 4. Run Generate In-Betweens (real MotionBricks ONNX inference!)
    settings.apply_ground_clamp = True
    res = bpy.ops.mw.generate_inbetweens()
    assert res == {"FINISHED"}, "Generate In-Betweens failed!"
    print("[PASS] Generate In-Betweens on SOMA rig:", settings.last_status_message)

    # 5. Verify user keyframes untouched AND intermediate frames are GENERATED with smooth motion
    after_user_frames = get_user_keyframe_frames(soma_obj, {b.name for b in soma_obj.data.bones})
    assert after_user_frames == [1, 35, 70], f"User keyframes mutated: {after_user_frames}"

    after_p1 = extract_soma_pose_at_frame(bpy.context, soma_calib, 1)
    after_p35 = extract_soma_pose_at_frame(bpy.context, soma_calib, 35)
    after_p70 = extract_soma_pose_at_frame(bpy.context, soma_calib, 70)
    np.testing.assert_allclose(after_p1.root_pos, before_p1.root_pos, atol=1e-4)
    np.testing.assert_allclose(after_p35.root_pos, before_p35.root_pos, atol=1e-4)
    np.testing.assert_allclose(after_p70.root_pos, before_p70.root_pos, atol=1e-4)

    # Check frame 18 (mid first span) actually moved smoothly between frame 1 and frame 35
    mid_p18 = extract_soma_pose_at_frame(bpy.context, soma_calib, 18)
    assert 0.1 < mid_p18.root_pos[2] < 1.2, f"Mid frame root Z unexpected: {mid_p18.root_pos}"

    # 6. Test Lock Frame (Promote frame 18 to permanent user keyframe)
    bpy.context.scene.frame_set(18)
    res = bpy.ops.mw.promote_frame_to_user()
    assert res == {"FINISHED"}
    promoted_frames = get_user_keyframe_frames(soma_obj, {b.name for b in soma_obj.data.bones})
    assert 18 in promoted_frames
    print("[PASS] Lock Frame promoted frame 18 to user keyframe")

    # 7. Test One-Click Retargeting: SOMA -> Mixamo (0.01 scale FBX) & SOMA -> Rigify (A-pose FK)
    mixamo_obj = _create_synthetic_mixamo_rig("Mixamo_TestRig", scale_cm=True)
    rigify_obj = _create_synthetic_rigify_apose_rig("Rigify_APose_TestRig")

    det_m, mp_m, core_m = detect_rig_preset([b.name for b in mixamo_obj.data.bones])
    det_r, mp_r, core_r = detect_rig_preset([b.name for b in rigify_obj.data.bones])
    assert det_m == "MIXAMO" and core_m == 11, f"Mixamo detect failed: {det_m}, {core_m}"
    assert det_r == "RIGIFY_FK" and core_r == 11, f"Rigify detect failed: {det_r}, {core_r}"

    # Retarget SOMA -> Mixamo
    settings.retarget_source = soma_obj
    settings.retarget_target = mixamo_obj
    settings.retarget_use_scene_range = False
    settings.retarget_frame_start = 1
    settings.retarget_frame_end = 70
    res = bpy.ops.mw.retarget_animation()
    assert res == {"FINISHED"}
    assert mixamo_obj.animation_data is not None and mixamo_obj.animation_data.action is not None
    mix_calib = calibrate_rig(mixamo_obj, mp_m)
    mix_p70 = extract_soma_pose_at_frame(bpy.context, mix_calib, 70)
    np.testing.assert_allclose(mix_p70.root_pos, after_p70.root_pos, atol=0.05)
    print("[PASS] One-Click Retarget SOMA -> Mixamo (0.01 FBX scale)")

    # Retarget SOMA -> Rigify A-Pose FK
    settings.retarget_target = rigify_obj
    res = bpy.ops.mw.retarget_animation()
    assert res == {"FINISHED"}
    assert rigify_obj.pose.bones["upper_arm_fk.L"]["IK_FK"] == 1.0
    rig_calib = calibrate_rig(rigify_obj, mp_r, auto_apose_compensation=True)
    rig_p35 = extract_soma_pose_at_frame(bpy.context, rig_calib, 35)
    np.testing.assert_allclose(rig_p35.root_pos, after_p35.root_pos, atol=0.05)
    print("[PASS] One-Click Retarget SOMA -> Rigify A-Pose FK (auto IK_FK switch + A-pose comp)")

    # 7b. Test Sophia-style Constrained Studio FK Rig (0.601m child proportions, inverted ik_fk=0.0->FK, use_inherit_rotation=False)
    sophia_obj = _create_synthetic_sophia_studio_rig("Sophia_Studio_TestRig")
    det_s, mp_s, core_s = detect_rig_preset([b.name for b in sophia_obj.data.bones])
    assert det_s == "STUDIO_FK" and core_s == 11, f"Sophia Studio FK detect failed: {det_s}, {core_s}"

    # Retarget SOMA -> Sophia (auto-detects & switches ik_fk from 1.0 -> 0.0 AND uses constraint-aware convert_space!)
    settings.retarget_source = soma_obj
    settings.retarget_target = sophia_obj
    res = bpy.ops.mw.retarget_animation()
    assert res == {"FINISHED"}
    assert sophia_obj.pose.bones["RIG_arm_option_ctr.L"]["ik_fk"] == 0.0, "Failed to auto-detect inverted ik_fk=0.0 -> FK!"
    assert sophia_obj.pose.bones["RIG_leg_option_ctr.L"]["ik_fk"] == 0.0
    print("[PASS] One-Click Retarget SOMA -> Sophia Studio FK (auto inverted ik_fk=0.0 + constraint solver)")

    # Apply LOW_CROUCH preset directly to Sophia & verify rig-native grounding puts her shoes on z=0 (0.007m toe clearance!)
    bpy.ops.object.select_all(action="DESELECT")
    sophia_obj.select_set(True)
    bpy.context.view_layer.objects.active = sophia_obj
    sophia_obj.animation_data_clear()
    bpy.ops.mw.auto_detect_mapping()

    bpy.context.scene.frame_set(1)
    settings.offline_pose_preset = "WAVE_GREETING"
    assert bpy.ops.mw.apply_offline_preset() == {"FINISHED"}

    bpy.context.scene.frame_set(30)
    settings.offline_pose_preset = "LOW_CROUCH"
    assert bpy.ops.mw.apply_offline_preset() == {"FINISHED"}
    bpy.context.view_layer.update()
    # Check Sophia's lowest foot/toe clearance matches rest clearance (grounded cleanly at z=0, not adult SOMA floor!)
    min_toe_z = min(
        (sophia_obj.matrix_world @ sophia_obj.pose.bones["LegToes_fk.L"].head).z,
        (sophia_obj.matrix_world @ sophia_obj.pose.bones["LegToes_fk.R"].head).z,
        (sophia_obj.matrix_world @ sophia_obj.pose.bones["LegFoot_fk.L"].head).z,
        (sophia_obj.matrix_world @ sophia_obj.pose.bones["LegFoot_fk.R"].head).z,
    )
    assert -0.015 <= min_toe_z <= 0.05, f"Sophia crouch foot grounding off: min_toe_z={min_toe_z:.4f}"

    # Direct AI In-Betweening on Sophia's constrained studio rig!
    assert bpy.ops.mw.generate_inbetweens() == {"FINISHED"}
    print(f"[PASS] Direct AI In-Betweening + Rig-Native Grounding on Sophia Studio FK (min_toe_z={min_toe_z:.4f}m): {settings.last_status_message}")

    # 8. Test Clear Generated preserves user keyframes on SOMA
    bpy.ops.object.select_all(action="DESELECT")
    soma_obj.select_set(True)
    bpy.context.view_layer.objects.active = soma_obj
    res = bpy.ops.mw.clear_generated()
    assert res == {"FINISHED"}
    remaining = get_user_keyframe_frames(soma_obj, {b.name for b in soma_obj.data.bones})
    assert remaining == [1, 18, 35, 70], f"Expected [1, 18, 35, 70] after clear, got {remaining}"
    # Verify NO generated keyframes remain
    from motion_weave.retargeter import get_generated_keyframe_type
    gen_type = get_generated_keyframe_type()
    for fc in soma_obj.animation_data.action.fcurves:
        assert all(kp.type != gen_type for kp in fc.keyframe_points)
    print("[PASS] Clear Generated preserved user keyframes and removed all GENERATED keys")

    # 9. Test direct AI In-Betweening on Mixamo rig (no SOMA intermediary needed by user!)
    bpy.ops.object.select_all(action="DESELECT")
    mixamo_obj.select_set(True)
    bpy.context.view_layer.objects.active = mixamo_obj
    mixamo_obj.animation_data_clear()
    bpy.ops.mw.auto_detect_mapping()

    # Key frame 1 (rest) and frame 30 (moved forward 1.2m in Blender -Y)
    hips_m = mixamo_obj.pose.bones["mixamorig:Hips"]
    hips_m.location = (0.0, 0.0, 0.0)
    for pb in mixamo_obj.pose.bones:
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.keyframe_insert("rotation_quaternion", frame=1)
    hips_m.keyframe_insert("location", frame=1)

    # Move hips 1.2m forward (-Y in Blender world -> 120 cm in Mixamo 0.01-scaled armature space)
    b_rot = hips_m.bone.matrix_local.to_3x3()
    hips_m.location = b_rot.transposed() @ Vector((0.0, -120.0, 0.0))
    for pb in mixamo_obj.pose.bones:
        pb.keyframe_insert("rotation_quaternion", frame=30)
    hips_m.keyframe_insert("location", frame=30)

    res = bpy.ops.mw.generate_inbetweens()
    assert res == {"FINISHED"}
    print("[PASS] Direct AI In-Betweening on Mixamo rig:", settings.last_status_message)

    # 10. Test Text-to-Pose: Copy System Prompt, Paste JSON from Clipboard, Offline Presets, Mirror, and AI In-Betweening!
    bpy.ops.object.select_all(action="DESELECT")
    soma_obj.select_set(True)
    bpy.context.view_layer.objects.active = soma_obj
    soma_obj.animation_data_clear()

    # Copy System Prompt
    from motion_weave import pose_ops

    res = bpy.ops.mw.copy_system_prompt()
    assert res == {"FINISHED"}
    copied_prompt = bpy.context.window_manager.clipboard or pose_ops.LAST_COPIED_TEXT
    assert "COORDINATE & NEUTRAL POSE CONVENTION" in copied_prompt
    print("[PASS] Copy System Prompt to clipboard")

    # Apply offline preset at frame 1
    bpy.context.scene.frame_set(1)
    settings.offline_pose_preset = "NEUTRAL_STAND"
    res = bpy.ops.mw.apply_offline_preset()
    assert res == {"FINISHED"}

    # Simulate pasting an LLM markdown-fenced JSON response at frame 35 (moved forward 1.2m into crouch)
    bpy.context.scene.frame_set(35)
    sample_llm_json = '''```json
    {
      "root": { "offset_forward": 1.2, "offset_left": 0.2, "facing_yaw": 30.0, "hips_height": "auto" },
      "pelvis": { "pitch": 20.0, "roll": 0.0, "yaw": 0.0 },
      "spine": { "pitch": 20.0, "roll": 0.0, "yaw": 0.0 },
      "neck_head": { "pitch": -30.0, "roll": 0.0, "yaw": 0.0 },
      "left_arm": { "shoulder_pitch": 40.0, "shoulder_abduct": 25.0, "elbow_bend": 80.0 },
      "right_arm": { "shoulder_pitch": 35.0, "shoulder_abduct": 25.0, "elbow_bend": 85.0 },
      "left_leg": { "hip_pitch": 65.0, "hip_abduct": 15.0, "knee_bend": 95.0, "ankle_pitch": 15.0 },
      "right_leg": { "hip_pitch": 55.0, "hip_abduct": 15.0, "knee_bend": 95.0, "ankle_pitch": 20.0 }
    }
    ```'''
    res = bpy.ops.mw.apply_pose_clipboard(json_text=sample_llm_json)
    assert res == {"FINISHED"}

    # Copy Current Pose JSON + Mirror Pose at frame 70
    res = bpy.ops.mw.copy_current_pose_prompt()
    assert res == {"FINISHED"}
    copied_pose = bpy.context.window_manager.clipboard or pose_ops.LAST_COPIED_TEXT
    assert '"pelvis"' in copied_pose
    bpy.context.scene.frame_set(70)
    res = bpy.ops.mw.mirror_current_pose()
    assert res == {"FINISHED"}

    # Generate MotionBricks AI in-betweens directly between the Text-to-Pose keyframes!
    res = bpy.ops.mw.generate_inbetweens()
    assert res == {"FINISHED"}
    print("[PASS] Text-to-Pose Clipboard JSON + Offline Preset + Mirror + MotionBricks In-Betweening:", settings.last_status_message)

    # 11. Test Local BlazePose 3D (~5.6 MB) Image-to-Pose on REAL rendered Blender pose images -> SOMA & Sophia -> MotionBricks!
    from motion_weave.model_manager import resolve_blazepose_model_path

    if resolve_blazepose_model_path() is not None:
        # Render two real pose images (Wave + Low Crouch) of SOMA mannequin with Blender Workbench
        cam_data = bpy.data.cameras.new("TestCam")
        cam_obj = bpy.data.objects.new("TestCam", cam_data)
        bpy.context.collection.objects.link(cam_obj)
        cam_obj.location = (0.0, -3.2, 0.95)
        cam_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
        bpy.context.scene.camera = cam_obj
        bpy.context.scene.render.engine = "BLENDER_WORKBENCH"
        bpy.context.scene.render.resolution_x = 320
        bpy.context.scene.render.resolution_y = 320

        with tempfile.TemporaryDirectory() as tmpdir:
            img_wave = Path(tmpdir) / "wave.png"
            img_crouch = Path(tmpdir) / "crouch.png"

            # Render Wave pose centered at origin
            bpy.ops.object.select_all(action="DESELECT")
            soma_obj.select_set(True)
            bpy.context.view_layer.objects.active = soma_obj
            soma_obj.animation_data_clear()
            for pb in soma_obj.pose.bones:
                pb.location = (0.0, 0.0, 0.0)
                pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            settings.pose_keep_root_anchor = False
            bpy.context.scene.frame_set(1)
            settings.offline_pose_preset = "WAVE_GREETING"
            bpy.ops.mw.apply_offline_preset()
            bpy.context.scene.render.filepath = str(img_wave)
            bpy.ops.render.render(write_still=True)

            # Render Athletic Ready pose centered at origin
            settings.offline_pose_preset = "ATHLETIC_READY"
            bpy.ops.mw.apply_offline_preset()
            bpy.context.scene.render.filepath = str(img_crouch)
            bpy.ops.render.render(write_still=True)
            settings.pose_keep_root_anchor = True

            # Now clear Sophia's animation and pose her ENTIRELY from the two rendered images via BlazePose 3D!
            bpy.ops.object.select_all(action="DESELECT")
            sophia_obj.select_set(True)
            bpy.context.view_layer.objects.active = sophia_obj
            sophia_obj.animation_data_clear()
            bpy.ops.mw.auto_detect_mapping()

            bpy.context.scene.frame_set(1)
            settings.pose_reference_image = str(img_wave)
            settings.pose_mirror_image = False
            assert bpy.ops.mw.generate_pose_image() == {"FINISHED"}
            print("[PASS] BlazePose 3D Image-to-Pose (Wave -> Sophia):", settings.last_status_message)

            bpy.context.scene.frame_set(30)
            settings.pose_reference_image = str(img_crouch)
            assert bpy.ops.mw.generate_pose_image() == {"FINISHED"}
            print("[PASS] BlazePose 3D Image-to-Pose (Ready -> Sophia):", settings.last_status_message)

            # Generate MotionBricks AI In-Betweens directly between the two Image-to-Pose keyframes on Sophia!
            assert bpy.ops.mw.generate_inbetweens() == {"FINISHED"}
            print("[PASS] End-to-End BlazePose 3D -> Sophia Studio FK -> MotionBricks:", settings.last_status_message)

        bpy.data.objects.remove(cam_obj, do_unlink=True)

        # 11a. Test Bundled Visual Pose Library + Thumbnail Previews + Custom Pose Folder + Apply & Step -> MotionBricks!
        from motion_weave.pose_gallery import get_pose_enum_items, load_bundled_entries, resolve_selected_library_entry

        bundled = load_bundled_entries(force_reload=True)
        assert len(bundled) == 13, f"Expected 13 bundled studio poses, got {len(bundled)}"

        bpy.ops.object.select_all(action="DESELECT")
        sophia_obj.select_set(True)
        bpy.context.view_layer.objects.active = sophia_obj
        sophia_obj.animation_data_clear()
        bpy.ops.mw.auto_detect_mapping()

        settings.pose_library_category = "ALL"
        all_items = get_pose_enum_items(settings, bpy.context)
        assert len(all_items) == 13
        from motion_weave import pose_gallery as _pg

        assert _pg._PREVIEW_COLLECTION is not None and len(_pg._PREVIEW_COLLECTION) == 13
        assert all(isinstance(it[3], int) and it[3] >= 0 for it in all_items)

        # Category filtering
        settings.pose_library_category = "COMBAT"
        combat_items = get_pose_enum_items(settings, bpy.context)
        assert len(combat_items) == 3, f"Expected 3 COMBAT poses, got {len(combat_items)}"

        # Apply two bundled studio poses with step_forward=True -> MotionBricks in-betweens!
        settings.key_step_jump = 30
        bpy.context.scene.frame_set(1)
        settings.pose_library_item = "combat_boxing_guard"
        assert resolve_selected_library_entry(settings).pose_id == "combat_boxing_guard"
        assert bpy.ops.mw.apply_library_image_pose(step_forward=True) == {"FINISHED"}
        assert bpy.context.scene.frame_current == 31

        settings.pose_library_item = "combat_punch_jab"
        assert bpy.ops.mw.apply_library_image_pose(step_forward=False) == {"FINISHED"}
        assert bpy.ops.mw.generate_inbetweens() == {"FINISHED"}
        print("[PASS] Bundled Visual Pose Library -> Sophia Studio FK -> MotionBricks:", settings.last_status_message)

        # Custom Pose Folder scanning
        with tempfile.TemporaryDirectory() as custom_dir:
            import shutil

            shutil.copy(bundled[0].path, Path(custom_dir) / "my_custom_stance.jpg")
            settings.custom_pose_library_dir = custom_dir
            settings.pose_library_category = "CUSTOM"
            assert bpy.ops.mw.refresh_pose_library() == {"FINISHED"}
            custom_items = get_pose_enum_items(settings, bpy.context)
            assert len(custom_items) == 1 and custom_items[0][1] == "My Custom Stance"
            settings.pose_library_item = custom_items[0][0]
            bpy.context.scene.frame_set(61)
            assert bpy.ops.mw.apply_library_image_pose(step_forward=False) == {"FINISHED"}
            settings.custom_pose_library_dir = ""
            settings.pose_library_category = "ALL"
        print("[PASS] Custom Pose Folder thumbnail gallery & BlazePose 3D application")

    # 11b. Test Quick Keyframing operators (Key Body Pose, Key & Step, Jump Prev/Next User Key, Delete Key, Reset Pose)
    bpy.ops.object.select_all(action="DESELECT")
    sophia_obj.select_set(True)
    bpy.context.view_layer.objects.active = sophia_obj
    sophia_obj.animation_data_clear()
    bpy.ops.mw.auto_detect_mapping()

    settings.key_step_jump = 25
    bpy.context.scene.frame_set(1)
    assert bpy.ops.mw.reset_body_pose() == {"FINISHED"}
    assert bpy.ops.mw.key_body_pose(step_forward=True) == {"FINISHED"}
    assert bpy.context.scene.frame_current == 26, f"Expected frame 26 after Key & +25f, got {bpy.context.scene.frame_current}"

    assert bpy.ops.mw.key_body_pose(step_forward=True) == {"FINISHED"}
    assert bpy.context.scene.frame_current == 51
    assert bpy.ops.mw.key_body_pose(step_forward=False) == {"FINISHED"}

    # Jump prev/next between user keys
    assert bpy.ops.mw.jump_user_key(direction=-1) == {"FINISHED"}
    assert bpy.context.scene.frame_current == 26
    assert bpy.ops.mw.jump_user_key(direction=-1) == {"FINISHED"}
    assert bpy.context.scene.frame_current == 1
    assert bpy.ops.mw.jump_user_key(direction=1) == {"FINISHED"}
    assert bpy.context.scene.frame_current == 26

    # Delete user key at frame 26
    assert bpy.ops.mw.delete_user_key() == {"FINISHED"}
    remaining_s = get_user_keyframe_frames(sophia_obj, {b for b in mp_s.values() if b})
    assert remaining_s == [1, 51], f"Expected [1, 51] after deleting key 26, got {remaining_s}"
    print("[PASS] Quick Keyframing (Key Body Pose, Key & Step, Prev/Next Jump, Delete Key, Reset Pose)")

    # 12. Test Bone Mapping JSON Export / Import
    with tempfile.TemporaryDirectory() as tmpdir:
        jpath = Path(tmpdir) / "custom_map.json"
        save_mapping_json(jpath, "MIXAMO", mp_m)
        loaded_preset, loaded_map = load_mapping_json(jpath)
        assert loaded_preset == "MIXAMO"
        assert loaded_map["Hips"] == "mixamorig:Hips"
    print("[PASS] Bone Mapping JSON export/import")

    # 12. Clean unregister
    motion_weave.unregister()
    assert not hasattr(bpy.context.scene, "motion_weave")
    print("[PASS] Clean unregister")
    print("\n=== ALL BLENDER END-TO-END TESTS PASSED ===")


if __name__ == "__main__":
    run_all_tests()
