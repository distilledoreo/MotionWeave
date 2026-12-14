"""Addon Preferences for MotionWeave: ONNX Runtime setup, model download, and performance options."""

from __future__ import annotations

import bpy
from bpy.props import EnumProperty, IntProperty, StringProperty
from bpy.types import AddonPreferences

from .model_manager import (
    TASK_STATE,
    default_cache_dir,
    get_available_providers,
    is_onnxruntime_available,
    resolve_blazepose_model_path,
    resolve_model_path,
)
from .soma_constants import MODEL_VARIANTS


def get_addon_prefs(context: bpy.types.Context | None = None) -> "MW_AddonPreferences | None":
    """Fetch AddonPreferences safely across both legacy Add-ons and Blender 4.2+ Extensions."""
    ctx = context or bpy.context
    if ctx is None or not hasattr(ctx, "preferences"):
        return None
    addons = ctx.preferences.addons
    pkg = __package__ or "motion_weave"
    entry = addons.get(pkg)
    if entry is not None:
        return entry.preferences
    # Fallback search for extension namespace (e.g. bl_ext.user_default.motion_weave)
    for key, mod in addons.items():
        if key.endswith(".motion_weave") or key == "motion_weave":
            return mod.preferences
    return None


class MW_AddonPreferences(AddonPreferences):
    bl_idname = __package__ or "motion_weave"

    model_variant: EnumProperty(
        name="Model Precision",
        description="MotionBricks SOMA ONNX checkpoint precision",
        items=[
            ("fp16", MODEL_VARIANTS["fp16"]["label"], "Half download size (~380 MB), fast CPU & GPU inference"),
            ("fp32", MODEL_VARIANTS["fp32"]["label"], "Full FP32 precision (~758 MB)"),
        ],
        default="fp16",
    )

    execution_provider: EnumProperty(
        name="Execution Provider",
        description="ONNX Runtime hardware backend (CPU works everywhere in ~50ms per transition)",
        items=[
            ("CPU", "CPU (Universal)", "Run locally on CPU — fast (~50ms/span) and works without a GPU"),
            ("AUTO", "Auto (GPU if available)", "Prefer CUDA / DirectML / CoreML if installed, else CPU"),
            ("CUDA", "NVIDIA CUDA", "Use CUDAExecutionProvider if onnxruntime-gpu is installed"),
            ("DML", "DirectML (Windows)", "Use DmlExecutionProvider if onnxruntime-directml is installed"),
            ("COREML", "CoreML (macOS)", "Use CoreMLExecutionProvider on Apple Silicon / macOS"),
        ],
        default="CPU",
    )

    num_threads: IntProperty(
        name="CPU Threads",
        description="Intra-op CPU threads for ONNX Runtime (0 = automatic)",
        default=0,
        min=0,
        max=64,
    )

    custom_cache_dir: StringProperty(
        name="Cache Folder",
        description="Optional folder for downloaded ONNX models and deps (blank = default user cache)",
        default="",
        subtype="DIR_PATH",
    )

    custom_model_path: StringProperty(
        name="Custom ONNX File",
        description="Optional path to a local mmm_v6_soma_*.onnx file (overrides cached download)",
        default="",
        subtype="FILE_PATH",
    )

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout

        # 1. Runtime & Model Status
        box = layout.box()
        box.label(text="Dependencies & AI Model (NVIDIA MotionBricks SOMA)", icon="PREFERENCES")

        ort_ok, ort_info = is_onnxruntime_available(self.custom_cache_dir)
        row = box.row(align=True)
        if ort_ok:
            providers = ", ".join(get_available_providers(self.custom_cache_dir))
            row.label(text=f"ONNX Runtime: v{ort_info} ({providers})", icon="CHECKMARK")
        else:
            row.label(text="ONNX Runtime: Not installed", icon="ERROR")
            row.operator("mw.install_onnxruntime", text="Install ONNX Runtime", icon="IMPORT")

        model_path = resolve_model_path(self.model_variant, self.custom_model_path, self.custom_cache_dir)
        row = box.row(align=True)
        if model_path is not None:
            size_mb = model_path.stat().st_size / 1e6
            row.label(text=f"Model Ready: {model_path.name} ({size_mb:.0f} MB)", icon="CHECKMARK")
            row.operator("mw.unload_model", text="Unload RAM", icon="TRASH")
        else:
            row.label(text="Model: Not downloaded", icon="ERROR")
            row.operator("mw.download_model", text=f"Download {self.model_variant.upper()} Model", icon="IMPORT")

        # BlazePose 3D Image-to-Pose model status (~5.6 MB)
        bp_path = resolve_blazepose_model_path(self.custom_cache_dir)
        bprow = box.row(align=True)
        if bp_path is not None:
            bprow.label(text=f"Image-to-Pose Ready: BlazePose 3D ({bp_path.stat().st_size / 1e6:.1f} MB)", icon="CHECKMARK")
        else:
            bprow.label(text="Image-to-Pose (BlazePose 3D, ~5.6 MB): Not downloaded", icon="INFO")
            bprow.operator("mw.download_blazepose", text="Download BlazePose 3D", icon="IMPORT")

        snap = TASK_STATE.snapshot()
        if snap["running"]:
            prow = box.row(align=True)
            prow.label(text=f"{snap['message']} ({int(snap['progress'] * 100)}%)", icon="TIME")
            prow.operator("mw.cancel_task", text="Cancel", icon="CANCEL")
        elif snap["error"]:
            box.label(text=snap["message"], icon="ERROR")
        elif snap["message"]:
            box.label(text=snap["message"], icon="INFO")

        # 2. Configuration
        cfg = layout.box()
        cfg.label(text="Inference & Storage Settings", icon="SETTINGS")
        cfg.prop(self, "model_variant")
        cfg.prop(self, "execution_provider")
        cfg.prop(self, "num_threads")
        cfg.prop(self, "custom_model_path")
        cfg.prop(self, "custom_cache_dir")
        cfg.label(text=f"Default cache: {default_cache_dir()}", icon="FILE_FOLDER")


CLASSES = (MW_AddonPreferences,)
