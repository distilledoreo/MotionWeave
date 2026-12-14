"""Blender View3D N-Panel UI for MotionWeave."""

from __future__ import annotations

import bpy
from bpy.types import Panel, UIList

from .keyframe_ops import RETARGET_PROGRESS, get_user_keyframe_frames
from .model_manager import (
    TASK_STATE,
    is_onnxruntime_available,
    resolve_blazepose_model_path,
    resolve_model_path,
)
from .pose_gallery import resolve_selected_library_entry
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

        # --- Quick Keyframing (One-Click Blocking) ---
        kf_box = layout.box()
        kf_box.label(text=f"Quick Keyframing (Frame {scene.frame_current})", icon="KEYFRAME_HLT")
        krow = kf_box.row(align=True)
        krow.scale_y = 1.25
        op_k = krow.operator("mw.key_body_pose", text="Key Body Pose", icon="KEY_HLT")
        op_k.step_forward = False
        op_ks = krow.operator("mw.key_body_pose", text=f"Key & +{settings.key_step_jump}f", icon="NEXT_KEYFRAME")
        op_ks.step_forward = True

        srow = kf_box.row(align=True)
        srow.prop(settings, "key_step_jump", text="Step")
        op_prev = srow.operator("mw.jump_user_key", text="", icon="PREV_KEYFRAME")
        op_prev.direction = -1
        op_next = srow.operator("mw.jump_user_key", text="", icon="NEXT_KEYFRAME")
        op_next.direction = 1
        srow.operator("mw.delete_user_key", text="", icon="X")
        srow.operator("mw.reset_body_pose", text="", icon="LOOP_BACK")

        # --- Primary AI In-Betweening Buttons ---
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
    bl_label = "Image-to-Pose & Pose Tools"
    bl_idname = "MW_PT_text_to_pose"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MotionWeave"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.motion_weave
        prefs = get_addon_prefs(context)
        cache_dir = prefs.custom_cache_dir if prefs else ""
        ort_ok, _ = is_onnxruntime_available(cache_dir)
        bp_ready = resolve_blazepose_model_path(cache_dir) is not None
        snap = TASK_STATE.snapshot()

        # 1. Bundled Visual Pose Library (Royalty-Free Studio Photos + BlazePose 3D)
        lib_box = layout.box()
        lib_box.label(text="Visual Pose Library (BlazePose 3D)", icon="ASSET_MANAGER")
        if not bp_ready:
            dl_row = lib_box.row(align=True)
            dl_row.enabled = not snap["running"]
            dl_row.operator("mw.download_blazepose", text="Download BlazePose 3D (~5.6 MB)", icon="IMPORT")

        cat_row = lib_box.row(align=True)
        cat_row.prop(settings, "pose_library_category", text="")
        cat_row.operator("mw.refresh_pose_library", text="", icon="FILE_REFRESH")

        lib_box.template_icon_view(
            settings,
            "pose_library_item",
            show_labels=True,
            scale=5.5,
            scale_popup=5.0,
        )

        entry = resolve_selected_library_entry(settings)
        if entry is not None:
            lib_box.label(text=entry.name, icon="POSE_HLT")

        trow = lib_box.row(align=True)
        trow.prop(settings, "pose_mirror_image", text="Mirror L/R")
        trow.prop(settings, "pose_auto_ground", text="Auto-Ground")

        arow = lib_box.row(align=True)
        arow.scale_y = 1.25
        arow.enabled = ort_ok and bp_ready and (not snap["running"]) and (entry is not None)
        op_apply = arow.operator("mw.apply_library_image_pose", text="Apply Pose", icon="CHECKMARK")
        op_apply.step_forward = False
        op_step = arow.operator(
            "mw.apply_library_image_pose",
            text=f"Apply & +{settings.key_step_jump}f",
            icon="NEXT_KEYFRAME",
        )
        op_step.step_forward = True

        frow = lib_box.row(align=True)
        frow.prop(settings, "custom_pose_library_dir", text="Custom Dir")

        # 2. Custom Single Image-to-Pose (Any Photo or Screenshot)
        img_box = layout.box()
        img_box.label(text="Custom Image-to-Pose", icon="IMAGE_DATA")
        img_box.prop(settings, "pose_reference_image", text="")
        img_row = img_box.row(align=True)
        img_row.scale_y = 1.15
        img_row.enabled = ort_ok and bp_ready and (not snap["running"])
        img_row.operator("mw.generate_pose_image", text="Estimate 3D Pose from Image", icon="VIEW_CAMERA")

        # 3. Frontier LLM Chat (Copy / Paste — Zero API Key!)
        clip_box = layout.box()
        clip_box.label(text="Frontier LLM Chat (Copy / Paste)", icon="COPYDOWN")
        row = clip_box.row(align=True)
        row.operator("mw.copy_system_prompt", text="Copy System Prompt", icon="COPYDOWN")
        row.operator("mw.copy_current_pose_prompt", text="Copy Current Pose", icon="EXPORT")
        paste_row = clip_box.row(align=True)
        paste_row.scale_y = 1.15
        paste_row.operator("mw.apply_pose_clipboard", text="Paste Pose JSON at Current Frame", icon="PASTEDOWN")
        opt_row = clip_box.row(align=True)
        opt_row.prop(settings, "pose_keep_root_anchor")
        opt_row.prop(settings, "pose_clamp_limits")

        # 4. Offline Parametric Pose Presets (Zero AI!)
        pre_box = layout.box()
        pre_box.label(text="Offline Parametric Presets", icon="PRESET")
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
        rbox.prop(settings, "retarget_range_mode")
        if settings.retarget_range_mode == "CUSTOM":
            row = rbox.row(align=True)
            row.prop(settings, "retarget_frame_start")
            row.prop(settings, "retarget_frame_end")
        rbox.prop(settings, "retarget_keep_target_xy")

        if RETARGET_PROGRESS["running"]:
            prow = rbox.row(align=True)
            prow.label(text=RETARGET_PROGRESS["label"] or "Retargeting...", icon="TIME")
            prow.operator("mw.cancel_retarget", text="", icon="CANCEL")
        else:
            row = rbox.row(align=True)
            row.scale_y = 1.25
            row.operator("mw.retarget_animation", text="Retarget Animation", icon="ANIM_DATA")

        trow = rbox.row(align=True)
        trow.operator("mw.switch_rigify_fk", text="Switch Limbs to FK", icon="BONE_DATA")
        trow.operator("mw.copy_rig_diagnostic", text="Copy Rig Debug", icon="COPYDOWN")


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
