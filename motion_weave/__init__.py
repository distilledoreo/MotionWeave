"""MotionWeave — Free, open-source AI Motion In-Betweening for Blender powered by NVIDIA MotionBricks."""

from __future__ import annotations

bl_info = {
    "name": "MotionWeave — AI Motion In-Betweening",
    "author": "MotionWeave Contributors",
    "version": (1, 5, 4),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar (N) > MotionWeave",
    "description": "Local AI motion in-betweening (MotionBricks), quick keyframing, visual studio pose library + BlazePose 3D, and LLM Copy/Paste posing",
    "category": "Animation",
}

try:
    import bpy
except ImportError:
    bpy = None  # Allows importing pure-Python engine/math modules outside Blender for testing.


def register() -> None:
    if bpy is None:
        return
    from . import keyframe_ops, pose_gallery, pose_ops, preferences, properties, ui
    from .model_manager import ensure_deps_on_sys_path

    pose_gallery.register_previews()
    for cls in (*preferences.CLASSES, *properties.CLASSES, *keyframe_ops.CLASSES, *pose_ops.CLASSES, *ui.CLASSES):
        bpy.utils.register_class(cls)
    bpy.types.Scene.motion_weave = bpy.props.PointerProperty(type=properties.MW_SceneSettings)
    ensure_deps_on_sys_path()


def unregister() -> None:
    if bpy is None:
        return
    from . import keyframe_ops, pose_gallery, pose_ops, preferences, properties, ui
    from .blazepose_3d import GLOBAL_BLAZEPOSE_SESSION
    from .inference import GLOBAL_SESSION

    GLOBAL_SESSION.unload()
    GLOBAL_BLAZEPOSE_SESSION.unload()
    if hasattr(bpy.types.Scene, "motion_weave"):
        del bpy.types.Scene.motion_weave
    for cls in reversed((*preferences.CLASSES, *properties.CLASSES, *keyframe_ops.CLASSES, *pose_ops.CLASSES, *ui.CLASSES)):
        bpy.utils.unregister_class(cls)
    pose_gallery.unregister_previews()


if __name__ == "__main__":
    register()
