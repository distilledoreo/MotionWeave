"""Blender View3D N-Panel UI for MotionWeave."""

from __future__ import annotations

import bpy
from bpy.types import Panel, UIList

from .keyframe_ops import get_user_keyframe_frames
from .local_vlm import GLOBAL_VLM_SESSION
from .model_manager import (
    TASK_STATE,
    is_onnxruntime_available,
    is_tokenizers_available,
    resolve_lfm3_vlm_dir,
    resolve_model_path,
)
from .preferences import get_addon_prefs
from .properties import get_active_mapping_dict
from .soma_constants import SOMA_JOINT_NAMES


class MW_UL_BoneMappingList(UIList):
    """Scrollable editable list of SOMA -> Rig bone mappings."""

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        arm_obj = context.active_object
        row = layout.row(align=True)
        split = row.split(factor=0.45, align=True)
        split.label(text=item.soma_joint, icon="BONE_DATA")
        if arm_obj is not None and arm_obj.type == "ARMATURE":
            split.prop_search(item, "rig_bone", arm_obj.data, "bones", text="")
        else:
            split.prop(item, "rig_bone", text="")


class MW_PT_MainPanel(Panel):
    bl_label = "MotionWeave AI"
    bl_idname = "MW_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MotionWeave"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        scene = context.scene
        settings = scene.motion_weave
        prefs = get_addon_prefs(context)

        cache_dir = prefs.custom_cache_dir if prefs else ""
        variant = prefs.model_variant if prefs else "fp16"
        custom_model = prefs.custom_model_path if prefs else ""

        ort_ok, ort_info = is_onnxruntime_available(cache_dir)
        model_path = resolve_model_path(variant, custom_model, cache_dir)
        snap = TASK_STATE.snapshot()

        # --- Setup Banner (only prominent if something is missing or downloading) ---
        if not ort_ok or model_path is None or snap["running"]:
            box = layout.box()
            box.label(text="One-Time Local Setup", icon="TOOL_SETTINGS")
            if not ort_ok:
                row = box.row(align=True)
                row.operator("mw.install_onnxruntime", text="1. Install ONNX Runtime", icon="IMPORT")
            else:
                box.label(text=f"ONNX Runtime v{ort_info} ready", icon="CHECKMARK")

            if model_path is None:
                row = box.row(align=True)
                row.operator(
                    "mw.download_model",
                    text=f"2. Download SOMA Model ({variant.upper()})",
                    icon="IMPORT",
                )
            else:
                box.label(text=f"Model ready: {model_path.name}", icon="CHECKMARK")

            if snap["running"]:
                row = box.row(align=True)
                row.label(text=f"{snap['message']} ({int(snap['progress'] * 100)}%)", icon="TIME")
                row.operator("mw.cancel_task", text="", icon="CANCEL")
            elif snap["error"]:
                box.label(text=snap["message"], icon="ERROR")

        # --- Active Armature Status ---
        arm_obj = context.active_object
        info_box = layout.box()
        if arm_obj is None or arm_obj.type != "ARMATURE":
            info_box.label(text="Select an Armature to animate", icon="OUTLINER_OB_ARMATURE")
            info_box.operator("mw.create_soma_rig", text="Create SOMA Rig", icon="ARMATURE_DATA")
            return

        # Show detected rig & keyframe count (read-only inside draw)
        mapped_bones = {item.rig_bone for item in settings.bone_mappings if item.rig_bone} if settings.mapped_armature_name == arm_obj.name else set()
        user_frames = get_user_keyframe_frames(arm_obj, mapped_bones)
        spans_count = max(0, len(user_frames) - 1)

        row = info_box.row(align=True)
        row.label(text=f"Rig: {arm_obj.name}", icon="ARMATURE_DATA")
        if settings.detected_rig_label and settings.mapped_armature_name == arm_obj.name:
            row.label(text=f"[{settings.detected_rig_label}]")

        info_box.label(
            text=f"User Key Poses: {len(user_frames)} ({spans_count} span{'s' if spans_count != 1 else ''})",
            icon="KEY_HLT",
        )

        # --- Primary Action Buttons ---
        col = layout.column(align=True)
        big_row = col.row(align=True)
        big_row.scale_y = 1.5
        big_row.enabled = ort_ok and (model_path is not None) and (not snap["running"])
        big_row.operator("mw.generate_inbetweens", text="Generate In-Betweens", icon="PLAY")

        sub = col.row(align=True)
        sub.operator("mw.clear_generated", text="Clear Generated", icon="TRASH")
        sub.operator("mw.promote_frame_to_user", text="Lock Frame", icon="LOCKED")

        if settings.last_status_message:
            layout.label(text=settings.last_status_message, icon="INFO")

        # --- Core Timing & Motion Options ---
        opt = layout.box()
        opt.label(text="Timing & Motion", icon="TIME")
        opt.prop(settings, "timing_mode")
        opt.prop(settings, "generation_scope")
        opt.prop(settings, "context_mode")
        opt.prop(settings, "frame_step")

        # --- Collapsible Advanced Controls ---
        adv = layout.box()
        row = adv.row()
        row.prop(
            settings,
            "show_advanced",
            text="Advanced & Physics",
            icon="TRIA_DOWN" if settings.show_advanced else "TRIA_RIGHT",
            emboss=False,
        )
        if settings.show_advanced:
            row = adv.row(align=True)
            row.prop(settings, "min_tokens")
            row.prop(settings, "max_tokens")
            adv.prop(settings, "correct_endpoints")
            if settings.correct_endpoints:
                adv.prop(settings, "endpoint_curve")
            adv.separator()
            adv.prop(settings, "apply_ground_clamp")
            if settings.apply_ground_clamp:
                row = adv.row(align=True)
                row.prop(settings, "ground_floor_z")
                row.prop(settings, "ground_clamp_strength")
            adv.separator()
            adv.prop(settings, "auto_apose_compensation")
            adv.prop(settings, "scale_height")


class MW_PT_TextToPosePanel(Panel):
    bl_label = "Text & Image-to-Pose"
    bl_idname = "MW_PT_text_to_pose"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MotionWeave"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.motion_weave
        prefs = get_addon_prefs(context)
        cache_dir = prefs.custom_cache_dir if prefs else ""
        backend = prefs.llm_provider if prefs else "BUILTIN_LFM3"
        vlm_dir = resolve_lfm3_vlm_dir(cache_dir)
        tok_ok, _ = is_tokenizers_available(cache_dir)
        vlm_ready = (vlm_dir is not None) and tok_ok
        snap = TASK_STATE.snapshot()

        # 1. Built-In LFM3-VL-2B / Direct LLM Prompt
        llm_box = layout.box()
        header = llm_box.row(align=True)
        if backend == "BUILTIN_LFM3":
            header.label(text="Built-In LFM3-VL-2B (Offline)", icon="TEXT")
            if GLOBAL_VLM_SESSION.is_loaded():
                header.operator("mw.unload_vlm", text="", icon="TRASH")
        else:
            header.label(text=f"Direct LLM ({backend})", icon="TEXT")

        if backend == "BUILTIN_LFM3" and not vlm_ready:
            dl_row = llm_box.row(align=True)
            dl_row.enabled = not snap["running"]
            dl_row.operator("mw.download_lfm3_vlm", text="Download LFM3-VL-2B (~1.69 GB)", icon="IMPORT")

        llm_box.prop(settings, "pose_prompt", text="")
        row = llm_box.row(align=True)
        row.enabled = (not snap["running"]) and (backend != "BUILTIN_LFM3" or vlm_ready)
        op_new = row.operator("mw.generate_pose_text", text="Pose from Text", icon="POSE_HLT")
        op_new.refine_current = False
        op_ref = row.operator("mw.generate_pose_text", text="Refine Current", icon="MODIFIER")
        op_ref.refine_current = True

        # Image-to-Pose (Built-In LFM3-VL-2B Vision)
        img_box = layout.box()
        img_box.label(text="Image-to-Pose (LFM3-VL-2B Vision)", icon="IMAGE_DATA")
        img_box.prop(settings, "pose_reference_image", text="")
        img_row = img_box.row(align=True)
        img_row.enabled = (not snap["running"]) and vlm_ready
        img_row.operator("mw.generate_pose_image", text="Estimate Pose from Image", icon="VIEW_CAMERA")
        if not vlm_ready:
            img_box.operator("mw.download_lfm3_vlm", text="Download LFM3-VL-2B (~1.69 GB)", icon="IMPORT")

        opt_row = llm_box.row(align=True)
        opt_row.prop(settings, "pose_keep_root_anchor")
        opt_row.prop(settings, "pose_clamp_limits")
        if backend == "BUILTIN_LFM3":
            llm_box.prop(settings, "pose_enable_thinking")

        # 2. Copy-Paste Workflow (works with ANY frontier web LLM chat, zero API key!)
        clip_box = layout.box()
        clip_box.label(text="Any Frontier LLM Chat (Copy / Paste)", icon="COPYDOWN")
        row = clip_box.row(align=True)
        row.operator("mw.copy_system_prompt", text="Copy System Prompt", icon="COPYDOWN")
        row.operator("mw.copy_current_pose_prompt", text="Copy Current Pose", icon="EXPORT")
        paste_row = clip_box.row(align=True)
        paste_row.scale_y = 1.15
        paste_row.operator("mw.apply_pose_clipboard", text="Paste Pose JSON at Current Frame", icon="PASTEDOWN")

        # 3. Offline Pose Library (Zero AI!)
        pre_box = layout.box()
        pre_box.label(text="Offline Pose Library", icon="PRESET")
        row = pre_box.row(align=True)
        row.prop(settings, "offline_pose_preset", text="")
        row.operator("mw.apply_offline_preset", text="Apply", icon="CHECKMARK")
        pre_box.operator("mw.mirror_current_pose", text="Mirror Current Pose (L/R)", icon="MOD_MIRROR")


class MW_PT_RigRetargetPanel(Panel):
    bl_label = "SOMA Rig & Retargeting"
    bl_idname = "MW_PT_rig_retarget"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MotionWeave"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.motion_weave

        # Quick SOMA Setup
        box = layout.box()
        box.label(text="Quick Start SOMA Rig", icon="ARMATURE_DATA")
        box.prop(settings, "add_mannequin_mesh")
        row = box.row(align=True)
        row.operator("mw.create_soma_rig", text="Create SOMA Rig", icon="ADD")
        row.operator("mw.create_demo_keyposes", text="Demo Poses", icon="POSE_HLT")

        # One-Click Retarget
        rbox = layout.box()
        rbox.label(text="One-Click Retarget (Mixamo / Rigify / Studio / VRM)", icon="CONSTRAINT_BONE")
        rbox.prop(settings, "retarget_source")
        rbox.prop(settings, "retarget_target")
        rbox.prop(settings, "retarget_use_scene_range")
        if not settings.retarget_use_scene_range:
            row = rbox.row(align=True)
            row.prop(settings, "retarget_frame_start")
            row.prop(settings, "retarget_frame_end")
        row = rbox.row(align=True)
        row.scale_y = 1.25
        row.operator("mw.retarget_animation", text="Retarget Animation", icon="ANIM_DATA")
        rbox.operator("mw.switch_rigify_fk", text="Auto-Switch Limbs to FK", icon="BONE_DATA")


class MW_PT_BoneMappingPanel(Panel):
    bl_label = "Bone Mapping (Customizable)"
    bl_idname = "MW_PT_bone_mapping"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MotionWeave"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.motion_weave

        layout.prop(settings, "rig_preset")
        row = layout.row(align=True)
        row.operator("mw.auto_detect_mapping", text="Auto-Detect", icon="VIEWZOOM")
        row.operator("mw.import_mapping_json", text="Load JSON", icon="IMPORT")
        row.operator("mw.export_mapping_json", text="Save JSON", icon="EXPORT")

        if len(settings.bone_mappings) > 0:
            layout.template_list(
                "MW_UL_BoneMappingList",
                "",
                settings,
                "bone_mappings",
                settings,
                "bone_mapping_index",
                rows=8,
            )
        else:
            layout.label(text="Click 'Auto-Detect' with an armature selected.", icon="INFO")


CLASSES = (
    MW_UL_BoneMappingList,
    MW_PT_MainPanel,
    MW_PT_TextToPosePanel,
    MW_PT_RigRetargetPanel,
    MW_PT_BoneMappingPanel,
)
