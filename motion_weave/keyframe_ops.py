"""Blender operators for AI motion in-betweening, keyframe management, model setup, and retargeting."""

from __future__ import annotations

import math
import time
import bpy
from bpy.props import StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper, ImportHelper

from .inference import GLOBAL_SESSION, GenerationConfig, SomaPose
from .model_manager import (
    TASK_STATE,
    is_onnxruntime_available,
    resolve_model_path,
    start_model_download_async,
    start_onnxruntime_install_async,
)
from .preferences import get_addon_prefs
from .properties import get_active_mapping_dict, sync_bone_mapping_collection
from .retargeter import (
    apply_soma_clip_to_armature,
    calibrate_rig,
    ensure_fk_mode,
    extract_soma_clip_for_frames,
    extract_soma_pose_at_frame,
    get_action_fcurves,
    get_generated_keyframe_type,
    restore_rig_deformers,
    suspend_rig_deformers,
)
from .rig_presets import detect_rig_preset, load_mapping_json, save_mapping_json
from .soma_constants import MODEL_POSES_PER_TOKEN, SOMA_JOINT_NAMES
from .soma_rig import create_demo_keyposes, create_soma_armature


def _redraw_ui() -> None:
    for wm in bpy.data.window_managers:
        for win in wm.windows:
            for area in win.screen.areas:
                if area.type in ("VIEW_3D", "PREFERENCES", "DOPESHEET_EDITOR", "GRAPH_EDITOR"):
                    area.tag_redraw()


def _schedule_ui_refresh_timer() -> None:
    def _tick() -> float | None:
        _redraw_ui()
        if TASK_STATE.snapshot()["running"]:
            return 0.25
        return None

    try:
        bpy.app.timers.register(_tick, first_interval=0.2)
    except Exception:
        pass


def get_user_keyframe_frames(arm_obj: bpy.types.Object, mapped_bones: set[str]) -> list[int]:
    """Return sorted integer frames where mapped bones have at least one non-generated keyframe."""
    if arm_obj.animation_data is None or arm_obj.animation_data.action is None:
        return []
    gen_type = get_generated_keyframe_type()
    frames: set[int] = set()
    for fc in get_action_fcurves(arm_obj):
        if not fc.data_path.startswith('pose.bones["'):
            continue
        bname = fc.data_path.split('"', 2)[1]
        if mapped_bones and bname not in mapped_bones:
            continue
        for kp in fc.keyframe_points:
            if kp.type != gen_type:
                frames.add(int(round(kp.co.x)))
    return sorted(frames)


def clear_generated_keyframes(
    arm_obj: bpy.types.Object,
    mapped_bones: set[str] | None = None,
    frame_min: int | None = None,
    frame_max: int | None = None,
) -> int:
    """Remove only AI-generated keyframes from `arm_obj`, leaving all user keyframes untouched."""
    if arm_obj.animation_data is None or arm_obj.animation_data.action is None:
        return 0
    gen_type = get_generated_keyframe_type()
    removed = 0
    for fc in get_action_fcurves(arm_obj):
        if not fc.data_path.startswith('pose.bones["'):
            continue
        bname = fc.data_path.split('"', 2)[1]
        if mapped_bones and bname not in mapped_bones:
            continue
        # Remove in reverse order so indices stay valid
        for idx in range(len(fc.keyframe_points) - 1, -1, -1):
            kp = fc.keyframe_points[idx]
            if kp.type != gen_type:
                continue
            f_int = int(round(kp.co.x))
            if frame_min is not None and f_int < frame_min:
                continue
            if frame_max is not None and f_int > frame_max:
                continue
            fc.keyframe_points.remove(kp, fast=True)
            removed += 1
        fc.update()
    return removed


def _shift_keyframes_from(
    arm_obj: bpy.types.Object,
    from_frame: int,
    delta: int,
    mapped_bones: set[str] | None = None,
) -> None:
    """Shift all keyframes at or after `from_frame` by `delta` frames (used in AI_AUTO timing mode)."""
    if delta == 0 or arm_obj.animation_data is None or arm_obj.animation_data.action is None:
        return
    for fc in get_action_fcurves(arm_obj):
        if not fc.data_path.startswith('pose.bones["'):
            continue
        bname = fc.data_path.split('"', 2)[1]
        if mapped_bones and bname not in mapped_bones:
            continue
        for kp in fc.keyframe_points:
            if kp.co.x >= from_frame - 0.01:
                kp.co.x += delta
                kp.handle_left.x += delta
                kp.handle_right.x += delta
        fc.update()


# ---------------------------------------------------------------------------
# Dependency & Model Setup Operators
# ---------------------------------------------------------------------------


class MW_OT_InstallOnnxRuntime(Operator):
    bl_idname = "mw.install_onnxruntime"
    bl_label = "Install ONNX Runtime"
    bl_description = "Install onnxruntime locally for Blender's Python (runs in background)"

    package_name: StringProperty(default="onnxruntime")

    def execute(self, context: bpy.types.Context) -> set[str]:
        prefs = get_addon_prefs(context)
        cache_dir = prefs.custom_cache_dir if prefs else ""
        started = start_onnxruntime_install_async(self.package_name, cache_dir)
        if not started:
            self.report({"WARNING"}, "Another background setup task is already running.")
            return {"CANCELLED"}
        _schedule_ui_refresh_timer()
        self.report({"INFO"}, f"Installing {self.package_name} in background...")
        return {"FINISHED"}


class MW_OT_DownloadModel(Operator):
    bl_idname = "mw.download_model"
    bl_label = "Download MotionBricks Model"
    bl_description = "Download NVIDIA MotionBricks SOMA ONNX weights (NVIDIA Open Model Agreement)"

    def execute(self, context: bpy.types.Context) -> set[str]:
        prefs = get_addon_prefs(context)
        variant = prefs.model_variant if prefs else "fp16"
        cache_dir = prefs.custom_cache_dir if prefs else ""
        started = start_model_download_async(variant, cache_dir)
        if not started:
            self.report({"WARNING"}, "Another background setup task is already running.")
            return {"CANCELLED"}
        _schedule_ui_refresh_timer()
        self.report({"INFO"}, f"Downloading MotionBricks SOMA ({variant.upper()}) in background...")
        return {"FINISHED"}


class MW_OT_CancelTask(Operator):
    bl_idname = "mw.cancel_task"
    bl_label = "Cancel Download"
    bl_description = "Cancel the active background download"

    def execute(self, context: bpy.types.Context) -> set[str]:
        TASK_STATE.request_cancel()
        return {"FINISHED"}


class MW_OT_UnloadModel(Operator):
    bl_idname = "mw.unload_model"
    bl_label = "Unload Model from Memory"
    bl_description = "Release the cached ONNX Runtime session from RAM"

    def execute(self, context: bpy.types.Context) -> set[str]:
        GLOBAL_SESSION.unload()
        self.report({"INFO"}, "Unloaded MotionBricks ONNX session from memory.")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Rig Spawning & Bone Mapping Operators
# ---------------------------------------------------------------------------


class MW_OT_CreateSomaRig(Operator):
    bl_idname = "mw.create_soma_rig"
    bl_label = "Create SOMA Rig"
    bl_description = "Create a native 30-joint NVIDIA SOMA armature ready for AI in-betweening"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.motion_weave
        arm_obj = create_soma_armature(
            context,
            name="SOMA_Rig",
            add_mannequin_mesh=settings.add_mannequin_mesh,
        )
        sync_bone_mapping_collection(settings, arm_obj, force_preset="SOMA")
        settings.retarget_source = arm_obj
        self.report({"INFO"}, f"Created SOMA armature '{arm_obj.name}'.")
        return {"FINISHED"}


class MW_OT_CreateDemoKeyposes(Operator):
    bl_idname = "mw.create_demo_keyposes"
    bl_label = "Create Demo Keyposes"
    bl_description = "Create 3 sample key poses (frames 1, 35, 70) on the active SOMA rig"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            settings = context.scene.motion_weave
            arm_obj = create_soma_armature(context, name="SOMA_Rig", add_mannequin_mesh=settings.add_mannequin_mesh)
            sync_bone_mapping_collection(settings, arm_obj, force_preset="SOMA")
        frames = create_demo_keyposes(context, arm_obj)
        self.report({"INFO"}, f"Created demo keyposes at frames {frames}. Click Generate In-Betweens!")
        return {"FINISHED"}


class MW_OT_AutoDetectMapping(Operator):
    bl_idname = "mw.auto_detect_mapping"
    bl_label = "Auto-Detect Bones"
    bl_description = "Automatically detect the rig type (SOMA, Mixamo, Rigify, VRM, UE) and populate bone mapping"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first.")
            return {"CANCELLED"}
        settings = context.scene.motion_weave
        detected, mp = sync_bone_mapping_collection(settings, arm_obj, force_preset="AUTO")
        mapped_count = sum(1 for v in mp.values() if v)
        self.report({"INFO"}, f"Detected {detected} ({mapped_count}/{len(SOMA_JOINT_NAMES)} joints mapped).")
        return {"FINISHED"}


class MW_OT_ExportMappingJSON(Operator, ExportHelper):
    bl_idname = "mw.export_mapping_json"
    bl_label = "Export Bone Mapping"
    bl_description = "Save current bone mapping to a JSON file"
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.motion_weave
        mp = {item.soma_joint: item.rig_bone for item in settings.bone_mappings}
        save_mapping_json(self.filepath, settings.detected_rig_label or "CUSTOM", mp)
        self.report({"INFO"}, f"Saved bone mapping to {self.filepath}")
        return {"FINISHED"}


class MW_OT_ImportMappingJSON(Operator, ImportHelper):
    bl_idname = "mw.import_mapping_json"
    bl_label = "Import Bone Mapping"
    bl_description = "Load a bone mapping from a JSON file"
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.motion_weave
        preset, mp = load_mapping_json(self.filepath)
        settings.rig_preset = "CUSTOM"
        settings.bone_mappings.clear()
        for jname in SOMA_JOINT_NAMES:
            item = settings.bone_mappings.add()
            item.soma_joint = jname
            item.rig_bone = mp.get(jname, "")
        settings.detected_rig_label = preset
        if context.active_object and context.active_object.type == "ARMATURE":
            settings.mapped_armature_name = context.active_object.name
        self.report({"INFO"}, f"Loaded bone mapping ({preset}) from {self.filepath}")
        return {"FINISHED"}


class MW_OT_SwitchRigifyToFK(Operator):
    bl_idname = "mw.switch_rigify_fk"
    bl_label = "Set Rig Limbs to FK"
    bl_description = "Auto-detect and switch IK/FK limb properties to FK mode (Rigify, Studio FK / RIG_*, Auto-Rig Pro)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature first.")
            return {"CANCELLED"}
        settings = context.scene.motion_weave
        mapping = get_active_mapping_dict(settings, arm_obj)
        mapped_bones = {b for b in mapping.values() if b}
        changed = ensure_fk_mode(arm_obj, mapped_bones)
        self.report({"INFO"}, f"Switched {changed} limb controller(s) to FK mode.")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Main AI In-Betweening & Keyframe Management Operators
# ---------------------------------------------------------------------------


class MW_OT_GenerateInbetweens(Operator):
    bl_idname = "mw.generate_inbetweens"
    bl_label = "Generate In-Betweens"
    bl_description = "Run NVIDIA MotionBricks AI locally to generate natural motion between your user key poses"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        t_total = time.perf_counter()
        scene = context.scene
        settings = scene.motion_weave
        prefs = get_addon_prefs(context)

        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first.")
            return {"CANCELLED"}

        cache_dir = prefs.custom_cache_dir if prefs else ""
        variant = prefs.model_variant if prefs else "fp16"
        custom_model = prefs.custom_model_path if prefs else ""
        provider_mode = prefs.execution_provider if prefs else "CPU"
        num_threads = prefs.num_threads if prefs else 0

        ort_ok, ort_err = is_onnxruntime_available(cache_dir)
        if not ort_ok:
            self.report({"ERROR"}, f"ONNX Runtime not installed. Click 'Install ONNX Runtime' first. ({ort_err})")
            return {"CANCELLED"}

        model_path = resolve_model_path(variant, custom_model, cache_dir)
        if model_path is None:
            self.report({"ERROR"}, "MotionBricks ONNX model not found. Click 'Download Model' first.")
            return {"CANCELLED"}

        mapping = get_active_mapping_dict(settings, arm_obj)
        mapped_bones = {b for b in mapping.values() if b and b in arm_obj.data.bones}
        if not mapping.get("Hips") or mapping["Hips"] not in arm_obj.data.bones:
            self.report({"ERROR"}, "Hips bone is not mapped. Run Auto-Detect or map Hips in Bone Mapping.")
            return {"CANCELLED"}

        user_frames = get_user_keyframe_frames(arm_obj, mapped_bones)
        if len(user_frames) < 2:
            self.report({"ERROR"}, "Set at least 2 user key poses on the timeline before generating.")
            return {"CANCELLED"}

        # Determine which (start_frame, end_frame) spans to generate
        all_spans = [(user_frames[i], user_frames[i + 1]) for i in range(len(user_frames) - 1)]
        if settings.generation_scope == "CURRENT_SPAN":
            cur_f = scene.frame_current
            spans = [sp for sp in all_spans if sp[0] <= cur_f <= sp[1]]
            if not spans:
                # Pick nearest span
                spans = [min(all_spans, key=lambda sp: min(abs(sp[0] - cur_f), abs(sp[1] - cur_f)))]
        elif settings.generation_scope == "FRAME_RANGE":
            spans = [sp for sp in all_spans if sp[1] >= scene.frame_start and sp[0] <= scene.frame_end]
        else:
            spans = all_spans

        spans = [sp for sp in spans if sp[1] - sp[0] >= 2]
        if not spans:
            self.report({"WARNING"}, "No keyframe spans with at least 1 empty frame between them.")
            return {"CANCELLED"}

        calib = calibrate_rig(
            arm_obj,
            mapping,
            auto_apose_compensation=settings.auto_apose_compensation,
            scale_height=settings.scale_height,
        )
        ensure_fk_mode(arm_obj, mapped_bones)

        # Save user's current frame so we can restore it cleanly
        saved_frame = scene.frame_current
        scene_fps = float(scene.render.fps) / max(float(scene.render.fps_base), 1e-6)

        gen_cfg = GenerationConfig(
            min_tokens=min(settings.min_tokens, settings.max_tokens),
            max_tokens=max(settings.min_tokens, settings.max_tokens),
            correct_endpoints=settings.correct_endpoints,
            endpoint_curve=settings.endpoint_curve,
            apply_ground_clamp=settings.apply_ground_clamp,
            ground_floor_y=float((settings.ground_floor_z - calib.rig_floor_z) * calib.scale_rig_to_soma),
            ground_clamp_strength=settings.ground_clamp_strength,
        )

        # First extract exact user poses BEFORE clearing old generated frames
        user_poses: dict[int, SomaPose] = {}
        needed_user_frames = sorted({f for sp in spans for f in sp})
        for uf in needed_user_frames:
            user_poses[uf] = extract_soma_pose_at_frame(context, calib, uf)

        total_infer_ms = 0.0
        total_written = 0
        cumulative_shift = 0
        prev_tail_poses: list[SomaPose] | None = None

        for sp_idx, (orig_f0, orig_f1) in enumerate(spans):
            f0 = orig_f0 + cumulative_shift
            f1 = orig_f1 + cumulative_shift

            # Clear any previous GENERATED keyframes strictly inside (f0, f1)
            clear_generated_keyframes(arm_obj, mapped_bones, frame_min=f0 + 1, frame_max=f1 - 1)

            # Build context poses (up to 4 trailing frames for momentum chaining)
            if settings.context_mode == "CHAIN_MOTION" and prev_tail_poses is not None and sp_idx > 0 and spans[sp_idx - 1][1] == orig_f0:
                context_poses = prev_tail_poses
            else:
                context_poses = [user_poses[orig_f0]]

            target_poses = [user_poses[orig_f1]]
            target_len = (f1 - f0) + 1

            try:
                clip = GLOBAL_SESSION.generate_fitted_span(
                    model_path=model_path,
                    context_poses=context_poses,
                    target_poses=target_poses,
                    target_frame_count=target_len,
                    scene_fps=scene_fps,
                    config=gen_cfg,
                    timing_mode=settings.timing_mode,
                    provider_mode=provider_mode,
                    num_threads=num_threads,
                    custom_cache_dir=cache_dir,
                )
            except Exception as exc:
                scene.frame_set(saved_frame)
                self.report({"ERROR"}, f"MotionBricks inference failed on span {orig_f0}->{orig_f1}: {exc}")
                return {"CANCELLED"}

            total_infer_ms += clip.inference_ms
            gen_len = clip.root_positions.shape[0]

            # In AI_AUTO timing mode, shift subsequent keyframes to match AI's natural duration
            if settings.timing_mode == "AI_AUTO" and gen_len != target_len:
                delta = gen_len - target_len
                _shift_keyframes_from(arm_obj, f1, delta, mapped_bones)
                f1 += delta
                cumulative_shift += delta

            frame_list = list(range(f0, f0 + gen_len))
            written = apply_soma_clip_to_armature(
                arm_obj=arm_obj,
                calib=calib,
                root_positions_soma=clip.root_positions,
                global_rot_mats_soma=clip.global_rot_mats,
                frames=frame_list,
                keyframe_type=get_generated_keyframe_type(),
                skip_endpoints=True,  # Keep animator's exact user keyframes untouched!
                frame_step=settings.frame_step,
            )
            total_written += written

            # Cache trailing 4 poses for smooth momentum into next span
            tail_n = min(MODEL_POSES_PER_TOKEN, gen_len)
            prev_tail_poses = [
                SomaPose(
                    root_pos=clip.root_positions[-tail_n + k],
                    global_rot_mats=clip.global_rot_mats[-tail_n + k],
                )
                for k in range(tail_n)
            ]

        scene.frame_set(saved_frame)
        total_ms = (time.perf_counter() - t_total) * 1000.0
        msg = (
            f"Generated {total_written} frames across {len(spans)} span(s) "
            f"(AI: {total_infer_ms:.0f} ms, total: {total_ms:.0f} ms)"
        )
        settings.last_status_message = msg
        self.report({"INFO"}, msg)
        _redraw_ui()
        return {"FINISHED"}


class MW_OT_ClearGenerated(Operator):
    bl_idname = "mw.clear_generated"
    bl_label = "Clear Generated"
    bl_description = "Remove all AI-generated keyframes while preserving your user key poses"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first.")
            return {"CANCELLED"}
        removed = clear_generated_keyframes(arm_obj)
        context.scene.motion_weave.last_status_message = f"Cleared {removed} generated keyframe points."
        self.report({"INFO"}, f"Cleared {removed} generated keyframe points (user keyframes preserved).")
        _redraw_ui()
        return {"FINISHED"}


class MW_OT_KeyBodyPose(Operator):
    bl_idname = "mw.key_body_pose"
    bl_label = "Key Body Pose"
    bl_description = "Insert a user keyframe on all mapped body bones at the current frame (leaves face/prop bones untouched)"
    bl_options = {"REGISTER", "UNDO"}

    step_forward: bpy.props.BoolProperty(
        name="Step Forward",
        description="Jump the playhead forward by the configured step after keyframing",
        default=False,
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first.")
            return {"CANCELLED"}

        scene = context.scene
        settings = scene.motion_weave
        mapping = get_active_mapping_dict(settings, arm_obj)
        mapped_bones = {b for b in mapping.values() if b and b in arm_obj.pose.bones}
        if not mapped_bones:
            self.report({"ERROR"}, "No mapped body bones found. Click Auto-Detect in Bone Mapping.")
            return {"CANCELLED"}

        if arm_obj.animation_data is None:
            arm_obj.animation_data_create()
        if arm_obj.animation_data.action is None:
            arm_obj.animation_data.action = bpy.data.actions.new(f"{arm_obj.name}_Action")

        frame = scene.frame_current
        hips_name = mapping.get("Hips", "")

        for bname in mapped_bones:
            pb = arm_obj.pose.bones[bname]
            if pb.rotation_mode == "QUATERNION":
                pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            elif pb.rotation_mode == "AXIS_ANGLE":
                pb.keyframe_insert(data_path="rotation_axis_angle", frame=frame)
            else:
                pb.keyframe_insert(data_path="rotation_euler", frame=frame)
            if bname == hips_name:
                pb.keyframe_insert(data_path="location", frame=frame)

        # Ensure all inserted points at this frame are marked as permanent user 'KEYFRAME'
        for fc in get_action_fcurves(arm_obj):
            if not fc.data_path.startswith('pose.bones["'):
                continue
            bname = fc.data_path.split('"', 2)[1]
            if bname not in mapped_bones:
                continue
            for kp in fc.keyframe_points:
                if abs(kp.co.x - frame) < 0.01:
                    kp.type = "KEYFRAME"

        if self.step_forward:
            next_frame = frame + max(1, int(settings.key_step_jump))
            scene.frame_set(next_frame)
            if next_frame > scene.frame_end:
                scene.frame_end = next_frame
            msg = f"Keyed {len(mapped_bones)} body bones at frame {frame} -> jumped to {next_frame}."
        else:
            msg = f"Keyed {len(mapped_bones)} body bones at frame {frame}."

        settings.last_status_message = msg
        self.report({"INFO"}, msg)
        _redraw_ui()
        return {"FINISHED"}


class MW_OT_JumpUserKey(Operator):
    bl_idname = "mw.jump_user_key"
    bl_label = "Jump User Key"
    bl_description = "Jump directly to the previous or next user key pose (skips AI-generated frames)"

    direction: bpy.props.IntProperty(default=1)

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first.")
            return {"CANCELLED"}
        scene = context.scene
        settings = scene.motion_weave
        mapping = get_active_mapping_dict(settings, arm_obj)
        mapped_bones = {b for b in mapping.values() if b and b in arm_obj.data.bones}
        user_frames = get_user_keyframe_frames(arm_obj, mapped_bones)
        if not user_frames:
            self.report({"INFO"}, "No user key poses found yet.")
            return {"CANCELLED"}

        cur = scene.frame_current
        if self.direction < 0:
            earlier = [f for f in user_frames if f < cur]
            target = earlier[-1] if earlier else user_frames[0]
        else:
            later = [f for f in user_frames if f > cur]
            target = later[0] if later else user_frames[-1]

        scene.frame_set(target)
        _redraw_ui()
        return {"FINISHED"}


class MW_OT_DeleteUserKey(Operator):
    bl_idname = "mw.delete_user_key"
    bl_label = "Delete Key at Frame"
    bl_description = "Delete all mapped body-bone keyframes at the current frame"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE" or arm_obj.animation_data is None or arm_obj.animation_data.action is None:
            self.report({"ERROR"}, "Select an animated Armature first.")
            return {"CANCELLED"}

        scene = context.scene
        settings = scene.motion_weave
        mapping = get_active_mapping_dict(settings, arm_obj)
        mapped_bones = {b for b in mapping.values() if b and b in arm_obj.data.bones}
        frame = scene.frame_current
        removed = 0
        for fc in get_action_fcurves(arm_obj):
            if not fc.data_path.startswith('pose.bones["'):
                continue
            bname = fc.data_path.split('"', 2)[1]
            if mapped_bones and bname not in mapped_bones:
                continue
            for idx in range(len(fc.keyframe_points) - 1, -1, -1):
                kp = fc.keyframe_points[idx]
                if abs(kp.co.x - frame) < 0.01:
                    fc.keyframe_points.remove(kp, fast=True)
                    removed += 1
            fc.update()

        msg = f"Deleted {removed} keyframe point(s) at frame {frame}."
        settings.last_status_message = msg
        self.report({"INFO"}, msg)
        _redraw_ui()
        return {"FINISHED"}


class MW_OT_ResetBodyPose(Operator):
    bl_idname = "mw.reset_body_pose"
    bl_label = "Reset Body Pose"
    bl_description = "Reset all mapped body bones to their rest pose (leaves facial/prop bones untouched)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first.")
            return {"CANCELLED"}

        settings = context.scene.motion_weave
        mapping = get_active_mapping_dict(settings, arm_obj)
        mapped_bones = {b for b in mapping.values() if b and b in arm_obj.pose.bones}
        for bname in mapped_bones:
            pb = arm_obj.pose.bones[bname]
            pb.location = (0.0, 0.0, 0.0)
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            pb.rotation_euler = (0.0, 0.0, 0.0)
            pb.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)
        bpy.context.view_layer.update()
        self.report({"INFO"}, f"Reset {len(mapped_bones)} mapped body bones to rest pose.")
        return {"FINISHED"}


class MW_OT_PromoteFrameToUserKey(Operator):
    bl_idname = "mw.promote_frame_to_user"
    bl_label = "Lock Current Frame as Key"
    bl_description = "Convert the current frame's AI-generated pose into a permanent user keyframe"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE" or arm_obj.animation_data is None or arm_obj.animation_data.action is None:
            self.report({"ERROR"}, "Select an animated Armature first.")
            return {"CANCELLED"}
        cur_f = context.scene.frame_current
        gen_type = get_generated_keyframe_type()
        count = 0
        for fc in get_action_fcurves(arm_obj):
            for kp in fc.keyframe_points:
                if abs(kp.co.x - cur_f) < 0.01 and kp.type == gen_type:
                    kp.type = "KEYFRAME"
                    count += 1
        self.report({"INFO"}, f"Locked frame {cur_f} as a permanent user keyframe ({count} channels).")
        _redraw_ui()
        return {"FINISHED"}


RETARGET_PROGRESS: dict = {
    "running": False,
    "done": 0,
    "total": 0,
    "label": "",
    "cancel_requested": False,
}


def _resolve_retarget_frame_range(
    scene: bpy.types.Scene,
    settings,
    src: bpy.types.Object,
) -> tuple[int, int]:
    """Determine (f_start, f_end) honoring retarget_range_mode and legacy retarget_use_scene_range."""
    if not settings.retarget_use_scene_range or settings.retarget_range_mode == "CUSTOM":
        return int(settings.retarget_frame_start), int(settings.retarget_frame_end)
    if settings.retarget_range_mode == "SOURCE_ACTION":
        fcs = get_action_fcurves(src)
        xs: list[float] = []
        for fc in fcs:
            for kp in fc.keyframe_points:
                xs.append(float(kp.co.x))
        if xs:
            return int(math.floor(min(xs))), int(math.ceil(max(xs)))
    return int(scene.frame_start), int(scene.frame_end)


class MW_OT_CancelRetarget(Operator):
    bl_idname = "mw.cancel_retarget"
    bl_label = "Cancel Retarget"
    bl_description = "Cancel the active retargeting job cleanly"

    def execute(self, context: bpy.types.Context) -> set[str]:
        RETARGET_PROGRESS["cancel_requested"] = True
        return {"FINISHED"}


class MW_OT_CopyRigDiagnostic(Operator):
    bl_idname = "mw.copy_rig_diagnostic"
    bl_label = "Copy Rig Diagnostic"
    bl_description = "Copy a compact diagnostic summary of the active rig's bone mapping, constraints, and IK/FK switches to clipboard"

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object first.")
            return {"CANCELLED"}
        settings = context.scene.motion_weave
        mapping = get_active_mapping_dict(settings, arm_obj)
        det_preset, _, core_hits = detect_rig_preset([b.name for b in arm_obj.data.bones])
        calib = calibrate_rig(
            arm_obj,
            mapping,
            auto_apose_compensation=settings.auto_apose_compensation,
            scale_height=settings.scale_height,
        )
        lines = [
            f"Rig: {arm_obj.name} | Blender {bpy.app.version_string} | Bones: {len(arm_obj.data.bones)}",
            f"Preset: {settings.rig_preset} (detected={det_preset}, core={core_hits}/11)",
            f"World scale: {tuple(round(x, 4) for x in arm_obj.scale)} | hip_h={calib.rig_hip_height:.4f}m floor_z={calib.rig_floor_z:.4f}m",
            "Mapped bones:",
        ]
        for _, sname, bname in calib.ordered_mapped_joints:
            b = arm_obj.data.bones[bname]
            pb = arm_obj.pose.bones[bname]
            cons = [f"{c.type}({getattr(c, 'subtarget', '')},inf={c.influence:.2f}{',MUTE' if c.mute else ''})" for c in pb.constraints]
            par = b.parent.name if b.parent else "None"
            lines.append(
                f"  {sname:14s} -> {bname:18s} parent={par:16s} rot={pb.rotation_mode:10s} inh_rot={b.use_inherit_rotation} cons={cons}"
            )
        lines.append("IK/FK properties:")
        for pb in arm_obj.pose.bones:
            for k in pb.keys():
                if any(tok in k.lower() for tok in ("ik", "fk", "hinge", "follow", "iso")):
                    val = pb[k]
                    if isinstance(val, (int, float, bool)):
                        lines.append(f"  {pb.name}[{k!r}] = {val!r}")
        report = "\n".join(lines)
        context.window_manager.clipboard = report
        settings.last_status_message = "Copied rig diagnostic to clipboard!"
        self.report({"INFO"}, f"Copied rig diagnostic for '{arm_obj.name}' to clipboard.")
        return {"FINISHED"}


def _apply_retarget_xy_anchor(
    root_arr,
    dst_calib,
    keep_target_xy: bool,
):
    """If `keep_target_xy`, shift root XZ so frame 0 starts at the target rig's own world XY."""
    if not keep_target_xy or root_arr.shape[0] == 0:
        return root_arr
    import numpy as np
    from .soma_math import R_BLENDER_TO_SOMA

    hips_name = dst_calib.mapping.get("Hips", "")
    if not hips_name or hips_name not in dst_calib.arm_obj.data.bones:
        return root_arr
    rest_world = dst_calib.arm_world_mat @ dst_calib.arm_obj.data.bones[hips_name].matrix_local
    p_b = np.array([rest_world.translation.x, rest_world.translation.y, 0.0], dtype=np.float32) * dst_calib.scale_rig_to_soma
    target_xz_soma = R_BLENDER_TO_SOMA @ p_b
    out = root_arr.copy()
    out[:, 0] += float(target_xz_soma[0] - out[0, 0])
    out[:, 2] += float(target_xz_soma[2] - out[0, 2])
    return out


class MW_OT_RetargetAnimation(Operator):
    bl_idname = "mw.retarget_animation"
    bl_label = "Retarget Animation"
    bl_description = "One-click retarget animation from Source Rig (e.g. SOMA) to Target Rig (Mixamo, Rigify, Studio FK, VRM)"
    bl_options = {"REGISTER", "UNDO"}

    def _prepare(self, context: bpy.types.Context) -> dict | None:
        scene = context.scene
        settings = scene.motion_weave
        src = settings.retarget_source
        dst = settings.retarget_target

        if src is None or dst is None or src.type != "ARMATURE" or dst.type != "ARMATURE":
            self.report({"ERROR"}, "Choose both a Source Armature and a Target Armature.")
            return None
        if src == dst:
            self.report({"ERROR"}, "Source and Target armatures must be different objects.")
            return None

        if context.mode.startswith("EDIT"):
            try:
                bpy.ops.object.mode_set(mode="OBJECT")
            except Exception:
                self.report({"ERROR"}, "Exit Edit Mode before retargeting animation.")
                return None

        src_preset, src_map, _ = detect_rig_preset([b.name for b in src.data.bones])
        if settings.rig_preset == "CUSTOM" and settings.mapped_armature_name == dst.name:
            dst_preset = "CUSTOM"
            dst_map = get_active_mapping_dict(settings, dst)
        else:
            dst_preset, dst_map, _ = detect_rig_preset([b.name for b in dst.data.bones])

        if not src_map.get("Hips") or not dst_map.get("Hips"):
            self.report({"ERROR"}, f"Could not auto-map Hips on source ({src_preset}) or target ({dst_preset}).")
            return None

        f_start, f_end = _resolve_retarget_frame_range(scene, settings, src)
        if f_end < f_start:
            self.report({"ERROR"}, "End frame must be >= Start frame.")
            return None

        src_calib = calibrate_rig(
            src,
            src_map,
            auto_apose_compensation=settings.auto_apose_compensation,
            scale_height=settings.scale_height,
        )
        dst_calib = calibrate_rig(
            dst,
            dst_map,
            auto_apose_compensation=settings.auto_apose_compensation,
            scale_height=settings.scale_height,
        )

        frames = list(range(f_start, f_end + 1, max(1, settings.frame_step)))
        return {
            "src": src,
            "dst": dst,
            "src_preset": src_preset,
            "dst_preset": dst_preset,
            "dst_map": dst_map,
            "src_calib": src_calib,
            "dst_calib": dst_calib,
            "frames": frames,
            "saved_frame": scene.frame_current,
        }

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Synchronous execution path (used by scripts and headless tests)."""
        job = self._prepare(context)
        if job is None:
            return {"CANCELLED"}
        scene = context.scene
        settings = scene.motion_weave
        dst = job["dst"]
        frames = job["frames"]

        saved_mods = suspend_rig_deformers(dst)
        try:
            root_arr, rot_arr = extract_soma_clip_for_frames(context, job["src_calib"], frames)
            root_arr = _apply_retarget_xy_anchor(root_arr, job["dst_calib"], settings.retarget_keep_target_xy)
            ensure_fk_mode(dst, {b for b in job["dst_map"].values() if b}, keyframe_at_frame=frames[0])
            written = apply_soma_clip_to_armature(
                arm_obj=dst,
                calib=job["dst_calib"],
                root_positions_soma=root_arr,
                global_rot_mats_soma=rot_arr,
                frames=frames,
                keyframe_type="KEYFRAME",
                skip_endpoints=False,
                frame_step=1,
            )
            scene.frame_set(job["saved_frame"])
        finally:
            restore_rig_deformers(saved_mods)

        msg = f"Retargeted {written} frames: {job['src'].name} ({job['src_preset']}) -> {dst.name} ({job['dst_preset']})"
        settings.last_status_message = msg
        self.report({"INFO"}, msg)
        _redraw_ui()
        return {"FINISHED"}

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        """Non-blocking modal execution with live progress bar and ESC cancel in interactive Blender."""
        if bpy.app.background or context.window is None:
            return self.execute(context)
        if RETARGET_PROGRESS["running"]:
            self.report({"WARNING"}, "A retargeting job is already running.")
            return {"CANCELLED"}

        job = self._prepare(context)
        if job is None:
            return {"CANCELLED"}

        self._job = job
        self._saved_mods = suspend_rig_deformers(job["dst"])
        self._cursor = 0
        self._written = 0
        self._extracted = False
        self._root_arr = None
        self._rot_arr = None
        self._t0 = time.perf_counter()

        total = len(job["frames"])
        RETARGET_PROGRESS.update(
            {
                "running": True,
                "done": 0,
                "total": total,
                "label": f"Preparing {job['dst'].name} ({total} frames)...",
                "cancel_requested": False,
            }
        )
        wm = context.window_manager
        wm.progress_begin(0, max(1, total))
        self._timer = wm.event_timer_add(0.01, window=context.window)
        wm.modal_handler_add(self)
        _redraw_ui()
        return {"RUNNING_MODAL"}

    def _finish_modal(self, context: bpy.types.Context, cancelled: bool = False, error: str = "") -> set[str]:
        wm = context.window_manager
        if getattr(self, "_timer", None) is not None:
            try:
                wm.event_timer_remove(self._timer)
            except Exception:
                pass
            self._timer = None
        try:
            wm.progress_end()
        except Exception:
            pass
        try:
            restore_rig_deformers(getattr(self, "_saved_mods", []))
        except Exception:
            pass
        try:
            context.scene.frame_set(self._job["saved_frame"])
        except Exception:
            pass

        RETARGET_PROGRESS.update(
            {
                "running": False,
                "done": self._written,
                "total": len(self._job["frames"]),
                "label": "",
                "cancel_requested": False,
            }
        )
        settings = context.scene.motion_weave
        if error:
            settings.last_status_message = f"Retarget failed: {error}"
            self.report({"ERROR"}, f"Retarget failed: {error}")
            _redraw_ui()
            return {"CANCELLED"}
        if cancelled:
            msg = f"Retarget cancelled after {self._written}/{len(self._job['frames'])} frames."
            settings.last_status_message = msg
            self.report({"WARNING"}, msg)
            _redraw_ui()
            return {"CANCELLED"}

        dt = time.perf_counter() - self._t0
        msg = (
            f"Retargeted {self._written} frames in {dt:.2f}s: "
            f"{self._job['src'].name} ({self._job['src_preset']}) -> {self._job['dst'].name} ({self._job['dst_preset']})"
        )
        settings.last_status_message = msg
        self.report({"INFO"}, msg)
        _redraw_ui()
        return {"FINISHED"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if event.type == "ESC" or RETARGET_PROGRESS.get("cancel_requested"):
            return self._finish_modal(context, cancelled=True)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        job = self._job
        frames = job["frames"]
        total = len(frames)
        try:
            if not self._extracted:
                self._root_arr, self._rot_arr = extract_soma_clip_for_frames(context, job["src_calib"], frames)
                self._root_arr = _apply_retarget_xy_anchor(
                    self._root_arr, job["dst_calib"], context.scene.motion_weave.retarget_keep_target_xy
                )
                ensure_fk_mode(job["dst"], {b for b in job["dst_map"].values() if b}, keyframe_at_frame=frames[0])
                self._extracted = True
                RETARGET_PROGRESS["label"] = f"Retargeting 0 / {total} (0%)..."
                _redraw_ui()
                return {"RUNNING_MODAL"}

            # Process a small time-budgeted slice (~60 ms per tick) so Blender stays smooth & responsive
            tick_start = time.perf_counter()
            while self._cursor < total and (time.perf_counter() - tick_start) < 0.06:
                end = min(total, self._cursor + 6)
                w = apply_soma_clip_to_armature(
                    arm_obj=job["dst"],
                    calib=job["dst_calib"],
                    root_positions_soma=self._root_arr[self._cursor : end],
                    global_rot_mats_soma=self._rot_arr[self._cursor : end],
                    frames=frames[self._cursor : end],
                    keyframe_type="KEYFRAME",
                    skip_endpoints=False,
                    frame_step=1,
                )
                self._written += w
                self._cursor = end

            pct = int(100.0 * self._cursor / max(1, total))
            RETARGET_PROGRESS["done"] = self._cursor
            RETARGET_PROGRESS["label"] = f"Retargeting {self._cursor} / {total} ({pct}%) — ESC to cancel"
            context.window_manager.progress_update(self._cursor)
            _redraw_ui()

            if self._cursor >= total:
                return self._finish_modal(context, cancelled=False)
            return {"RUNNING_MODAL"}
        except Exception as exc:
            return self._finish_modal(context, error=str(exc))


CLASSES = (
    MW_OT_InstallOnnxRuntime,
    MW_OT_DownloadModel,
    MW_OT_CancelTask,
    MW_OT_UnloadModel,
    MW_OT_CreateSomaRig,
    MW_OT_CreateDemoKeyposes,
    MW_OT_AutoDetectMapping,
    MW_OT_ExportMappingJSON,
    MW_OT_ImportMappingJSON,
    MW_OT_SwitchRigifyToFK,
    MW_OT_GenerateInbetweens,
    MW_OT_ClearGenerated,
    MW_OT_KeyBodyPose,
    MW_OT_JumpUserKey,
    MW_OT_DeleteUserKey,
    MW_OT_ResetBodyPose,
    MW_OT_PromoteFrameToUserKey,
    MW_OT_CancelRetarget,
    MW_OT_CopyRigDiagnostic,
    MW_OT_RetargetAnimation,
)
