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
from .preferences import get_addon_prefs
from .properties import get_active_mapping_dict
from .retargeter import apply_soma_clip_to_armature, calibrate_rig, extract_soma_pose_at_frame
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


class MW_OT_GeneratePoseFromText(Operator):
    bl_idname = "mw.generate_pose_text"
    bl_label = "Pose from Text (LLM)"
    bl_description = "Call your configured LLM (Ollama, Gemini, OpenAI, Claude, OpenRouter) to pose the character at the current frame"
    bl_options = {"REGISTER", "UNDO"}

    refine_current: bpy.props.BoolProperty(
        name="Refine Current Pose",
        description="Send the current rig pose JSON to the LLM so it modifies it according to your prompt",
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

        provider = prefs.llm_provider if prefs else "OPENAI_COMPAT"
        base_url = prefs.llm_base_url if prefs else ""
        model = prefs.llm_model if prefs else ""
        api_key = prefs.llm_api_key if prefs else ""
        temp = prefs.llm_temperature if prefs else 0.2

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
            pose_dict, _ = request_pose_from_llm(
                prompt_text=settings.pose_prompt,
                provider=provider,
                base_url=base_url,
                model=model,
                api_key=api_key,
                current_pose=current_pose_dict,
                temperature=temp,
            )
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
        msg = f"{mode_label} pose at frame {context.scene.frame_current} via {provider}."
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
    MW_OT_CopySystemPrompt,
    MW_OT_CopyCurrentPosePrompt,
    MW_OT_ApplyPoseFromClipboard,
    MW_OT_GeneratePoseFromText,
    MW_OT_ApplyOfflinePreset,
    MW_OT_MirrorCurrentPose,
)
