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
from .llm_client import build_user_prompt, request_pose_from_llm
from .local_vlm import GLOBAL_VLM_SESSION, load_image_rgb_float
from .model_manager import (
    is_onnxruntime_available,
    is_tokenizers_available,
    resolve_lfm3_vlm_dir,
    start_lfm3_vlm_download_async,
)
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
                # Keep the re-keyed location tagged as permanent user KEYFRAME
                action = arm_obj.animation_data.action if arm_obj.animation_data else None
                if action is not None:
                    for fc in action.fcurves:
                        if fc.data_path == f'pose.bones["{hips_pb.name}"].location':
                            for kp in fc.keyframe_points:
                                if abs(kp.co.x - frame) < 0.01:
                                    kp.type = "KEYFRAME"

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

        if settings.pose_prompt.strip():
            clip_text = build_user_prompt(settings.pose_prompt, current_pose=cur_dict)
        else:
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


class MW_OT_DownloadLfm3Vlm(Operator):
    bl_idname = "mw.download_lfm3_vlm"
    bl_label = "Download Built-In LFM3-VL-2B"
    bl_description = "Download LiquidAI/LFM3-VL-2B-ONNX (~1.69 GB) for offline Text-to-Pose & Image-to-Pose"

    def execute(self, context: bpy.types.Context) -> set[str]:
        from .keyframe_ops import _schedule_ui_refresh_timer

        prefs = get_addon_prefs(context)
        cache_dir = prefs.custom_cache_dir if prefs else ""
        started = start_lfm3_vlm_download_async(cache_dir)
        if not started:
            self.report({"WARNING"}, "Another background setup task is already running.")
            return {"CANCELLED"}
        _schedule_ui_refresh_timer()
        self.report({"INFO"}, "Downloading LiquidAI/LFM3-VL-2B-ONNX (~1.69 GB) in background...")
        return {"FINISHED"}


class MW_OT_UnloadVlm(Operator):
    bl_idname = "mw.unload_vlm"
    bl_label = "Unload VLM from Memory"
    bl_description = "Release the built-in LFM3-VL-2B ONNX sessions and KV cache from RAM"

    def execute(self, context: bpy.types.Context) -> set[str]:
        GLOBAL_VLM_SESSION.unload()
        self.report({"INFO"}, "Unloaded built-in LFM3-VL-2B model from RAM.")
        return {"FINISHED"}


class MW_OT_GeneratePoseFromText(Operator):
    bl_idname = "mw.generate_pose_text"
    bl_label = "Pose from Text"
    bl_description = "Use built-in LFM3-VL-2B ONNX (or configured API/Ollama) to pose the character at the current frame"
    bl_options = {"REGISTER", "UNDO"}

    refine_current: bpy.props.BoolProperty(
        name="Refine Current Pose",
        description="Send the current rig pose JSON so the model modifies it according to your prompt",
        default=False,
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first.")
            return {"CANCELLED"}

        settings = context.scene.motion_weave
        prefs = get_addon_prefs(context)
        if not settings.pose_prompt.strip():
            self.report({"ERROR"}, "Type a pose description first.")
            return {"CANCELLED"}

        provider = prefs.llm_provider if prefs else "BUILTIN_LFM3"
        cache_dir = prefs.custom_cache_dir if prefs else ""
        exec_provider = prefs.execution_provider if prefs else "CPU"
        num_threads = prefs.num_threads if prefs else 0
        temp = prefs.llm_temperature if prefs else 0.1

        current_pose_dict = None
        if self.refine_current:
            mapping = get_active_mapping_dict(settings, arm_obj)
            calib = calibrate_rig(
                arm_obj,
                mapping,
                auto_apose_compensation=settings.auto_apose_compensation,
                scale_height=settings.scale_height,
            )
            cur_soma = extract_soma_pose_at_frame(context, calib, context.scene.frame_current)
            current_pose_dict = soma_pose_to_anatomical(cur_soma)

        try:
            if provider == "BUILTIN_LFM3":
                ort_ok, ort_err = is_onnxruntime_available(cache_dir)
                if not ort_ok:
                    raise RuntimeError(f"ONNX Runtime not installed ({ort_err}).")
                tok_ok, tok_err = is_tokenizers_available(cache_dir)
                if not tok_ok:
                    raise RuntimeError(f"tokenizers wheel missing ({tok_err}). Click 'Download LFM3-VL-2B'.")
                vlm_dir = resolve_lfm3_vlm_dir(cache_dir)
                if vlm_dir is None:
                    raise RuntimeError("Built-in LFM3-VL-2B not downloaded yet. Click 'Download LFM3-VL-2B'.")
                pose_dict, _, stats = GLOBAL_VLM_SESSION.generate_pose(
                    model_dir=vlm_dir,
                    prompt_text=settings.pose_prompt,
                    image_rgb=None,
                    current_pose=current_pose_dict,
                    enable_thinking=settings.pose_enable_thinking,
                    temperature=0.0 if temp <= 0.15 else temp,
                    provider_mode=exec_provider,
                    num_threads=num_threads,
                    custom_cache_dir=cache_dir,
                )
                extra = f" ({stats['total_ms'] / 1000.0:.1f}s, {stats['tok_per_sec']:.1f} tok/s)"
            else:
                pose_dict, _ = request_pose_from_llm(
                    prompt_text=settings.pose_prompt,
                    provider=provider,
                    base_url=prefs.llm_base_url if prefs else "",
                    model=prefs.llm_model if prefs else "",
                    api_key=prefs.llm_api_key if prefs else "",
                    current_pose=current_pose_dict,
                    temperature=temp,
                )
                extra = ""

            _apply_anatomical_dict_to_current_frame(
                context,
                arm_obj,
                pose_dict,
                relative_to_current_root=(not self.refine_current) and settings.pose_keep_root_anchor,
                clamp_limits=settings.pose_clamp_limits,
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Text-to-Pose failed: {exc}")
            return {"CANCELLED"}

        mode_label = "Refined" if self.refine_current else "Generated"
        msg = f"{mode_label} pose at frame {context.scene.frame_current} via {provider}{extra}."
        settings.last_status_message = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class MW_OT_GeneratePoseFromImage(Operator):
    bl_idname = "mw.generate_pose_image"
    bl_label = "Pose from Image (LFM3 Vision)"
    bl_description = "Analyze a reference photo/sketch locally using built-in LFM3-VL-2B Vision and pose the character"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first.")
            return {"CANCELLED"}

        settings = context.scene.motion_weave
        prefs = get_addon_prefs(context)
        cache_dir = prefs.custom_cache_dir if prefs else ""
        exec_provider = prefs.execution_provider if prefs else "CPU"
        num_threads = prefs.num_threads if prefs else 0
        temp = prefs.llm_temperature if prefs else 0.1

        img_path = bpy.path.abspath(settings.pose_reference_image).strip()
        if not img_path:
            self.report({"ERROR"}, "Select a Reference Image file first.")
            return {"CANCELLED"}

        try:
            ort_ok, ort_err = is_onnxruntime_available(cache_dir)
            if not ort_ok:
                raise RuntimeError(f"ONNX Runtime not installed ({ort_err}).")
            tok_ok, tok_err = is_tokenizers_available(cache_dir)
            if not tok_ok:
                raise RuntimeError(f"tokenizers wheel missing ({tok_err}). Click 'Download LFM3-VL-2B'.")
            vlm_dir = resolve_lfm3_vlm_dir(cache_dir)
            if vlm_dir is None:
                raise RuntimeError("Built-in LFM3-VL-2B not downloaded yet. Click 'Download LFM3-VL-2B'.")

            img_rgb = load_image_rgb_float(img_path, max_pixels=320 * 320)
            pose_dict, _, stats = GLOBAL_VLM_SESSION.generate_pose(
                model_dir=vlm_dir,
                prompt_text=settings.pose_prompt,
                image_rgb=img_rgb,
                current_pose=None,
                enable_thinking=settings.pose_enable_thinking,
                temperature=0.0 if temp <= 0.15 else temp,
                provider_mode=exec_provider,
                num_threads=num_threads,
                custom_cache_dir=cache_dir,
            )
            _apply_anatomical_dict_to_current_frame(
                context,
                arm_obj,
                pose_dict,
                relative_to_current_root=settings.pose_keep_root_anchor,
                clamp_limits=settings.pose_clamp_limits,
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Image-to-Pose failed: {exc}")
            return {"CANCELLED"}

        msg = (
            f"Posed from image at frame {context.scene.frame_current} "
            f"(vision {stats['vision_ms']:.0f}ms, total {stats['total_ms'] / 1000.0:.1f}s)."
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
    MW_OT_DownloadLfm3Vlm,
    MW_OT_UnloadVlm,
    MW_OT_CopySystemPrompt,
    MW_OT_CopyCurrentPosePrompt,
    MW_OT_ApplyPoseFromClipboard,
    MW_OT_GeneratePoseFromText,
    MW_OT_GeneratePoseFromImage,
    MW_OT_ApplyOfflinePreset,
    MW_OT_MirrorCurrentPose,
)
