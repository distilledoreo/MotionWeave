"""MotionWeave — Free, open-source AI Motion In-Betweening for Blender powered by NVIDIA MotionBricks."""

from __future__ import annotations

bl_info = {
    "name": "MotionWeave — AI Motion In-Betweening",
    "author": "MotionWeave Contributors",
    "version": (1, 2, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar (N) > MotionWeave",
    "description": "Free, customizable local AI motion in-betweening (MotionBricks) + built-in offline Text & Image-to-Pose (LFM3-VL-2B)",
    "category": "Animation",
}

try:
    import bpy
except ImportError:
    bpy = None  # Allows importing pure-Python engine/math modules outside Blender for testing.


def register() -> None:
    if bpy is None:
        return
    from . import keyframe_ops, pose_ops, preferences, properties, ui
    from .model_manager import ensure_deps_on_sys_path

    for cls in (*preferences.CLASSES, *properties.CLASSES, *keyframe_ops.CLASSES, *pose_ops.CLASSES, *ui.CLASSES):
        bpy.utils.register_class(cls)
    bpy.types.Scene.motion_weave = bpy.props.PointerProperty(type=properties.MW_SceneSettings)
    ensure_deps_on_sys_path()


def unregister() -> None:
    if bpy is None:
        return
    from . import keyframe_ops, pose_ops, preferences, properties, ui
    from .inference import GLOBAL_SESSION
    from .local_vlm import GLOBAL_VLM_SESSION

    GLOBAL_SESSION.unload()
    GLOBAL_VLM_SESSION.unload()
    if hasattr(bpy.types.Scene, "motion_weave"):
        del bpy.types.Scene.motion_weave
    for cls in reversed((*preferences.CLASSES, *properties.CLASSES, *keyframe_ops.CLASSES, *pose_ops.CLASSES, *ui.CLASSES)):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
