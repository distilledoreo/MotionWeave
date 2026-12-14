"""Blender operators for Text-to-Pose, LLM System Prompt copying, Clipboard JSON, and Offline Pose Library."""

from __future__ import annotations

import json
import bpy
import numpy as np
from bpy.types import Operator

from .anatomical_pose import (
    OFFLINE_POSE_PRESETS,
    POSE_SYSTEM_PROMPT,
    anatomical_pose_to_soma,
    extract_json_object,
    mirror_anatomical_pose,
    soma_pose_to_anatomical,
)
from .blazepose_3d import GLOBAL_BLAZEPOSE_SESSION, load_image_rgb_float
from .model_manager import (
    is_onnxruntime_available,
    resolve_blazepose_model_path,
    start_blazepose_download_async,
)
from .pose_gallery import refresh_previews, resolve_selected_library_entry
from .preferences import get_addon_prefs
from .properties import get_active_mapping_dict
from .retargeter import (
    apply_soma_clip_to_armature,
    calibrate_rig,
    ensure_fk_mode,
    extract_soma_pose_at_frame,
)
from .soma_math import heading_from_hip_positions, fk_soma_world_positions
from .soma_constants import SOMA_LEFT_LEG_INDEX, SOMA_RIGHT_LEG_INDEX


def _ground_rig_to_floor(
    arm_obj: bpy.types.Object,
    calib,
    mapping: dict[str, str],
    frame: int,
) -> None:
    """Measure this character's own foot/toe bones against rest clearances and ground to z = 0."""
    bpy.context.view_layer.update()
    foot_joints = ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")
    diffs = []
    for fj in foot_joints:
        bname = mapping.get(fj, "")
        if not bname or bname not in arm_obj.data.bones:
            continue
        rest_b = arm_obj.data.bones[bname]
        pb = arm_obj.pose.bones[bname]
        rest_head_z = (calib.arm_world_mat @ rest_b.head_local).z
        rest_tail_z = (calib.arm_world_mat @ rest_b.tail_local).z
        cur_head_z = (calib.arm_world_mat @ pb.head).z
        cur_tail_z = (calib.arm_world_mat @ pb.tail).z
        diffs.append(cur_head_z - rest_head_z)
        diffs.append(cur_tail_z - rest_tail_z)
    if diffs:
        z_delta = -min(diffs)
        if abs(z_delta) > 1e-4:
            hips_pb = arm_obj.pose.bones[mapping["Hips"]]
            w_mat = calib.arm_world_mat @ hips_pb.matrix
            w_mat.translation.z += z_delta
            p_mat = calib.arm_world_inv @ w_mat
            loc_mat = arm_obj.convert_space(
                pose_bone=hips_pb, matrix=p_mat, from_space="POSE", to_space="LOCAL"
            )
            hips_pb.location = loc_mat.to_translation()
            hips_pb.keyframe_insert(data_path="location", frame=frame)
            action = arm_obj.animation_data.action if arm_obj.animation_data else None
            if action is not None:
                for fc in action.fcurves:
                    if fc.data_path == f'pose.bones["{hips_pb.name}"].location':
                        for kp in fc.keyframe_points:
                            if abs(kp.co.x - frame) < 0.01:
                                kp.type = "KEYFRAME"


def _apply_anatomical_dict_to_current_frame(
    context: bpy.types.Context,
    arm_obj: bpy.types.Object,
    pose_dict: dict,
    relative_to_current_root: bool = True,
    clamp_limits: bool = True,
) -> None:
    """Convert anatomical pose JSON -> SomaPose and write as a permanent user keyframe at current frame."""
    scene = context.scene
    settings = scene.motion_weave
    mapping = get_active_mapping_dict(settings, arm_obj)
    if not mapping.get("Hips") or mapping["Hips"] not in arm_obj.data.bones:
        raise ValueError("Hips bone is not mapped. Run Auto-Detect or map Hips first.")

    calib = calibrate_rig(
        arm_obj,
        mapping,
        auto_apose_compensation=settings.auto_apose_compensation,
        scale_height=settings.scale_height,
    )

    # Ensure limb IK/FK switches are in FK mode (Rigify, Studio FK / Sophia, Auto-Rig Pro)
    ensure_fk_mode(arm_obj, {b for b in mapping.values() if b})

    frame = scene.frame_current
    base_xz = (0.0, 0.0)
    base_yaw_deg = 0.0
    if relative_to_current_root:
        cur_soma = extract_soma_pose_at_frame(context, calib, frame)
        base_xz = (float(cur_soma.root_pos[0]), float(cur_soma.root_pos[2]))
        wpos = fk_soma_world_positions(cur_soma.root_pos, cur_soma.global_rot_mats)
        import math

        base_yaw_deg = math.degrees(
            heading_from_hip_positions(wpos[SOMA_RIGHT_LEG_INDEX], wpos[SOMA_LEFT_LEG_INDEX])
        )

    soma_pose = anatomical_pose_to_soma(
        pose_dict,
        base_root_xz=base_xz,
        base_facing_yaw_deg=base_yaw_deg,
        clamp_limits=clamp_limits,
    )
    apply_soma_clip_to_armature(
        arm_obj=arm_obj,
        calib=calib,
        root_positions_soma=soma_pose.root_pos[None, :],
        global_rot_mats_soma=soma_pose.global_rot_mats[None, :, :, :],
        frames=[frame],
        keyframe_type="KEYFRAME",  # Permanent user keyframe so MotionBricks in-betweens to/from it!
        skip_endpoints=False,
        frame_step=1,
    )

    # Rig-native auto-grounding: measure this character's OWN actual foot/toe bones
    # against their rest-pose floor clearances (works cleanly for child, stylized, or giant rigs!)
    root_in = pose_dict.get("root", {}) if isinstance(pose_dict.get("root"), dict) else {}
    hh = root_in.get("hips_height", "auto")
    if isinstance(hh, str) and hh.strip().lower() == "auto":
        _ground_rig_to_floor(arm_obj, calib, mapping, frame)

    scene.frame_set(frame)


LAST_COPIED_TEXT: str = ""


class MW_OT_CopySystemPrompt(Operator):
    bl_idname = "mw.copy_system_prompt"
    bl_label = "Copy System Prompt"
    bl_description = "Copy the LLM Text-to-Pose system prompt to your clipboard (paste into ChatGPT, Claude, Gemini, etc.)"

    def execute(self, context: bpy.types.Context) -> set[str]:
        global LAST_COPIED_TEXT
        LAST_COPIED_TEXT = POSE_SYSTEM_PROMPT
        context.window_manager.clipboard = POSE_SYSTEM_PROMPT
        context.scene.motion_weave.last_status_message = "Copied LLM system prompt to clipboard!"
        self.report({"INFO"}, "Copied MotionWeave LLM system prompt to clipboard.")
        return {"FINISHED"}


class MW_OT_CopyCurrentPosePrompt(Operator):
    bl_idname = "mw.copy_current_pose_prompt"
    bl_label = "Copy Pose + Prompt"
    bl_description = "Copy the current rig pose JSON (and your refinement prompt if entered) to clipboard for external LLM chat"

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first.")
            return {"CANCELLED"}
        settings = context.scene.motion_weave
        mapping = get_active_mapping_dict(settings, arm_obj)
        calib = calibrate_rig(
            arm_obj,
            mapping,
            auto_apose_compensation=settings.auto_apose_compensation,
            scale_height=settings.scale_height,
        )
        cur_soma = extract_soma_pose_at_frame(context, calib, context.scene.frame_current)
        cur_dict = soma_pose_to_anatomical(cur_soma)
        clip_text = json.dumps(cur_dict, indent=2)

        global LAST_COPIED_TEXT
        LAST_COPIED_TEXT = clip_text
        context.window_manager.clipboard = clip_text
        settings.last_status_message = "Copied current pose JSON to clipboard!"
        self.report({"INFO"}, "Copied current pose JSON to clipboard.")
        return {"FINISHED"}


class MW_OT_ApplyPoseFromClipboard(Operator):
    bl_idname = "mw.apply_pose_clipboard"
    bl_label = "Paste Pose JSON"
    bl_description = "Parse anatomical pose JSON from your clipboard (from any LLM chat) and keyframe it on the current frame"
    bl_options = {"REGISTER", "UNDO"}

    json_text: bpy.props.StringProperty(
        name="Pose JSON",
        description="Optional JSON string override (blank reads from system clipboard)",
        default="",
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first.")
            return {"CANCELLED"}
        raw = self.json_text or context.window_manager.clipboard or ""
        if not raw.strip():
            self.report({"ERROR"}, "Clipboard is empty. Copy a pose JSON response from your LLM first.")
            return {"CANCELLED"}
        settings = context.scene.motion_weave
        try:
            pose_dict = extract_json_object(raw)
            _apply_anatomical_dict_to_current_frame(
                context,
                arm_obj,
                pose_dict,
                relative_to_current_root=settings.pose_keep_root_anchor,
                clamp_limits=settings.pose_clamp_limits,
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Could not apply clipboard pose JSON: {exc}")
            return {"CANCELLED"}

        msg = f"Applied clipboard pose JSON at frame {context.scene.frame_current}."
        settings.last_status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class MW_OT_DownloadBlazePose(Operator):
    bl_idname = "mw.download_blazepose"
    bl_label = "Download BlazePose 3D (~5.6 MB)"
    bl_description = "Download MediaPipe BlazePose 3D ONNX (~5.6 MB, Apache 2.0) for fast offline Image-to-Pose"

    def execute(self, context: bpy.types.Context) -> set[str]:
        from .keyframe_ops import _schedule_ui_refresh_timer

        prefs = get_addon_prefs(context)
        cache_dir = prefs.custom_cache_dir if prefs else ""
        started = start_blazepose_download_async(cache_dir)
        if not started:
            self.report({"WARNING"}, "Another background setup task is already running.")
            return {"CANCELLED"}
        _schedule_ui_refresh_timer()
        self.report({"INFO"}, "Downloading MediaPipe BlazePose 3D ONNX (~5.6 MB)...")
        return {"FINISHED"}


def _apply_image_pose_to_current_frame(
    context: bpy.types.Context,
    arm_obj: bpy.types.Object,
    img_path: str,
    step_forward: bool = False,
) -> tuple[int, dict]:
    """Run BlazePose 3D on `img_path`, apply to `arm_obj` at current frame, and optionally step forward."""
    scene = context.scene
    settings = scene.motion_weave
    prefs = get_addon_prefs(context)
    cache_dir = prefs.custom_cache_dir if prefs else ""
    exec_provider = prefs.execution_provider if prefs else "CPU"
    num_threads = prefs.num_threads if prefs else 0

    mapping = get_active_mapping_dict(settings, arm_obj)
    if not mapping.get("Hips") or mapping["Hips"] not in arm_obj.data.bones:
        raise ValueError("Hips bone is not mapped. Run Auto-Detect or map Hips first.")

    ort_ok, ort_err = is_onnxruntime_available(cache_dir)
    if not ort_ok:
        raise RuntimeError(f"ONNX Runtime not installed ({ort_err}).")
    bp_path = resolve_blazepose_model_path(cache_dir)
    if bp_path is None:
        raise RuntimeError("BlazePose 3D model not downloaded yet. Click 'Download BlazePose 3D (~5.6 MB)'.")

    calib = calibrate_rig(
        arm_obj,
        mapping,
        auto_apose_compensation=settings.auto_apose_compensation,
        scale_height=settings.scale_height,
    )
    ensure_fk_mode(arm_obj, {b for b in mapping.values() if b})

    frame = scene.frame_current
    base_xz = (0.0, 0.0)
    base_yaw_deg = 0.0
    if settings.pose_keep_root_anchor:
        cur_soma = extract_soma_pose_at_frame(context, calib, frame)
        base_xz = (float(cur_soma.root_pos[0]), float(cur_soma.root_pos[2]))
        wpos = fk_soma_world_positions(cur_soma.root_pos, cur_soma.global_rot_mats)
        import math

        base_yaw_deg = math.degrees(
            heading_from_hip_positions(wpos[SOMA_RIGHT_LEG_INDEX], wpos[SOMA_LEFT_LEG_INDEX])
        )

    img_rgb = load_image_rgb_float(img_path, max_side=1024)
    soma_pose, stats = GLOBAL_BLAZEPOSE_SESSION.estimate_pose(
        model_path=bp_path,
        image_rgb=img_rgb,
        base_root_xz=base_xz,
        base_facing_yaw_deg=base_yaw_deg,
        mirror_lr=settings.pose_mirror_image,
        auto_crop_refine=True,
        provider_mode=exec_provider,
        num_threads=num_threads,
        custom_cache_dir=cache_dir,
    )
    apply_soma_clip_to_armature(
        arm_obj=arm_obj,
        calib=calib,
        root_positions_soma=soma_pose.root_pos[None, :],
        global_rot_mats_soma=soma_pose.global_rot_mats[None, :, :, :],
        frames=[frame],
        keyframe_type="KEYFRAME",
        skip_endpoints=False,
        frame_step=1,
    )
    if settings.pose_auto_ground:
        _ground_rig_to_floor(arm_obj, calib, mapping, frame)

    if step_forward:
        next_frame = frame + int(settings.key_step_jump)
        if next_frame > scene.frame_end:
            scene.frame_end = next_frame
        scene.frame_set(next_frame)
    else:
        scene.frame_set(frame)
    return frame, stats


class MW_OT_ApplyLibraryImagePose(Operator):
    bl_idname = "mw.apply_library_image_pose"
    bl_label = "Apply Library Pose"
    bl_description = "Pose the active character from the selected Visual Pose Library photo using BlazePose 3D"
    bl_options = {"REGISTER", "UNDO"}

    step_forward: bpy.props.BoolProperty(
        name="Step Forward",
        description="Jump ahead by the Quick Keyframing step after keying this pose",
        default=False,
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first.")
            return {"CANCELLED"}

        settings = context.scene.motion_weave
        entry = resolve_selected_library_entry(settings)
        if entry is None:
            self.report({"ERROR"}, "No pose reference image selected.")
            return {"CANCELLED"}

        try:
            keyed_frame, stats = _apply_image_pose_to_current_frame(
                context,
                arm_obj,
                str(entry.path),
                step_forward=self.step_forward,
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Library Pose failed: {exc}")
            return {"CANCELLED"}

        suffix = f" -> frame {context.scene.frame_current}" if self.step_forward else ""
        msg = (
            f"Applied '{entry.name}' at frame {keyed_frame}{suffix} "
            f"({stats['inference_ms']:.0f} ms, conf={stats['confidence']:.2f})."
        )
        settings.last_status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class MW_OT_RefreshPoseLibrary(Operator):
    bl_idname = "mw.refresh_pose_library"
    bl_label = "Refresh Pose Library"
    bl_description = "Reload thumbnails from the bundled library and custom pose folder"

    def execute(self, context: bpy.types.Context) -> set[str]:
        refresh_previews()
        self.report({"INFO"}, "Refreshed Visual Pose Library thumbnails.")
        return {"FINISHED"}


class MW_OT_GeneratePoseFromImage(Operator):
    bl_idname = "mw.generate_pose_image"
    bl_label = "Estimate 3D Pose from Image"
    bl_description = "Run MediaPipe BlazePose 3D locally (~15 ms on CPU) to pose your character from any photo or screenshot"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first.")
            return {"CANCELLED"}

        settings = context.scene.motion_weave
        img_path = bpy.path.abspath(settings.pose_reference_image).strip()
        if not img_path:
            self.report({"ERROR"}, "Select a Reference Image file first.")
            return {"CANCELLED"}

        try:
            keyed_frame, stats = _apply_image_pose_to_current_frame(
                context,
                arm_obj,
                img_path,
                step_forward=False,
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Image-to-Pose failed: {exc}")
            return {"CANCELLED"}

        msg = (
            f"Posed from image at frame {keyed_frame} "
            f"(BlazePose 3D: {stats['inference_ms']:.0f} ms, conf={stats['confidence']:.2f})."
        )
        settings.last_status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class MW_OT_ApplyOfflinePreset(Operator):
    bl_idname = "mw.apply_offline_preset"
    bl_label = "Apply Pose Preset"
    bl_description = "Apply a built-in offline anatomical pose preset at the current frame (no LLM required)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first.")
            return {"CANCELLED"}
        settings = context.scene.motion_weave
        key = settings.offline_pose_preset
        if key not in OFFLINE_POSE_PRESETS:
            self.report({"ERROR"}, f"Unknown pose preset: {key}")
            return {"CANCELLED"}
        label, pose_dict = OFFLINE_POSE_PRESETS[key]
        try:
            _apply_anatomical_dict_to_current_frame(
                context,
                arm_obj,
                pose_dict,
                relative_to_current_root=settings.pose_keep_root_anchor,
                clamp_limits=settings.pose_clamp_limits,
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Preset failed: {exc}")
            return {"CANCELLED"}

        msg = f"Applied preset '{label}' at frame {context.scene.frame_current}."
        settings.last_status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class MW_OT_MirrorCurrentPose(Operator):
    bl_idname = "mw.mirror_current_pose"
    bl_label = "Mirror Pose (L/R)"
    bl_description = "Mirror the active rig's current pose left <-> right and keyframe it at the current frame"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first.")
            return {"CANCELLED"}
        settings = context.scene.motion_weave
        mapping = get_active_mapping_dict(settings, arm_obj)
        calib = calibrate_rig(
            arm_obj,
            mapping,
            auto_apose_compensation=settings.auto_apose_compensation,
            scale_height=settings.scale_height,
        )
        cur_soma = extract_soma_pose_at_frame(context, calib, context.scene.frame_current)
        cur_dict = soma_pose_to_anatomical(cur_soma)
        mirrored = mirror_anatomical_pose(cur_dict)
        _apply_anatomical_dict_to_current_frame(
            context,
            arm_obj,
            mirrored,
            relative_to_current_root=False,
            clamp_limits=settings.pose_clamp_limits,
        )
        self.report({"INFO"}, f"Mirrored pose at frame {context.scene.frame_current}.")
        return {"FINISHED"}


CLASSES = (
    MW_OT_DownloadBlazePose,
    MW_OT_ApplyLibraryImagePose,
    MW_OT_RefreshPoseLibrary,
    MW_OT_CopySystemPrompt,
    MW_OT_CopyCurrentPosePrompt,
    MW_OT_ApplyPoseFromClipboard,
    MW_OT_GeneratePoseFromImage,
    MW_OT_ApplyOfflinePreset,
    MW_OT_MirrorCurrentPose,
)
