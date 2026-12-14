"""Scene and bone-mapping Blender properties for MotionWeave."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import PropertyGroup

from .anatomical_pose import OFFLINE_POSE_PRESETS
from .pose_gallery import CATEGORY_ITEMS, get_pose_enum_items, refresh_previews
from .rig_presets import build_mapping_for_preset, detect_rig_preset
from .soma_constants import SOMA_JOINT_NAMES


def _poll_armature(self, obj: bpy.types.Object) -> bool:
    return obj is not None and obj.type == "ARMATURE"


def sync_bone_mapping_collection(
    settings: "MW_SceneSettings",
    arm_obj: bpy.types.Object | None,
    force_preset: str | None = None,
) -> tuple[str, dict[str, str]]:
    """Populate settings.bone_mappings for `arm_obj` using auto-detect or chosen preset."""
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return "CUSTOM", {n: "" for n in SOMA_JOINT_NAMES}

    bone_names = [b.name for b in arm_obj.data.bones]
    preset = force_preset or settings.rig_preset
    if preset == "AUTO":
        detected, mapping, _ = detect_rig_preset(bone_names)
    elif preset == "CUSTOM":
        # Preserve existing entries if already populated for this rig
        existing = {item.soma_joint: item.rig_bone for item in settings.bone_mappings}
        if existing and any(v in bone_names for v in existing.values() if v):
            return "CUSTOM", {n: existing.get(n, "") for n in SOMA_JOINT_NAMES}
        detected, mapping, _ = detect_rig_preset(bone_names)
    else:
        detected = preset
        mapping = build_mapping_for_preset(preset, bone_names)

    settings.bone_mappings.clear()
    for jname in SOMA_JOINT_NAMES:
        item = settings.bone_mappings.add()
        item.soma_joint = jname
        item.rig_bone = mapping.get(jname, "")
    settings.detected_rig_label = detected
    settings.mapped_armature_name = arm_obj.name
    return detected, mapping


def get_active_mapping_dict(
    settings: "MW_SceneSettings",
    arm_obj: bpy.types.Object,
) -> dict[str, str]:
    """Return the active SOMA -> Blender bone mapping for `arm_obj`, auto-syncing if needed."""
    if settings.mapped_armature_name != arm_obj.name or len(settings.bone_mappings) != len(SOMA_JOINT_NAMES):
        _, mp = sync_bone_mapping_collection(settings, arm_obj)
        return mp
    return {item.soma_joint: item.rig_bone for item in settings.bone_mappings}


def _on_preset_changed(self, context: bpy.types.Context) -> None:
    obj = context.active_object
    if obj is not None and obj.type == "ARMATURE":
        if self.rig_preset != "CUSTOM":
            sync_bone_mapping_collection(self, obj, force_preset=self.rig_preset)


def _on_pose_library_filter_changed(self, context: bpy.types.Context) -> None:
    items = get_pose_enum_items(self, context)
    if items:
        try:
            self.pose_library_item = items[0][0]
        except Exception:
            pass


def _on_custom_pose_dir_changed(self, context: bpy.types.Context) -> None:
    refresh_previews()
    _on_pose_library_filter_changed(self, context)


class MW_BoneMappingItem(PropertyGroup):
    soma_joint: StringProperty(name="SOMA Joint", default="")
    rig_bone: StringProperty(name="Rig Bone", default="")


class MW_SceneSettings(PropertyGroup):
    # --- Generation Controls ---
    timing_mode: EnumProperty(
        name="Timing Mode",
        description="How AI transition duration maps onto your timeline keyframes",
        items=[
            (
                "FIT_KEYFRAMES",
                "Fit to Keyframes",
                "Keep your keyframe positions fixed and fit AI motion cleanly between them",
            ),
            (
                "AI_AUTO",
                "AI Natural Pacing",
                "Let the AI choose the most natural duration and shift subsequent keyframes if needed",
            ),
        ],
        default="FIT_KEYFRAMES",
    )

    generation_scope: EnumProperty(
        name="Scope",
        description="Which keyframe spans to generate in-betweens for",
        items=[
            ("ALL_SPANS", "All Keyframe Spans", "Generate in-betweens across every pair of user keyframes"),
            ("CURRENT_SPAN", "Current Span (Playhead)", "Only generate between the user keyframes surrounding the playhead"),
            ("FRAME_RANGE", "Scene Frame Range", "Only generate spans within the scene's Start..End frame range"),
        ],
        default="ALL_SPANS",
    )

    context_mode: EnumProperty(
        name="Context",
        description="How the 4-frame context window before each keyframe is constructed",
        items=[
            (
                "CHAIN_MOTION",
                "Chain Momentum",
                "Use trailing motion from the previous span for smooth continuous momentum",
            ),
            (
                "STATIC_KEYFRAME",
                "Static Start Pose",
                "Treat each user keyframe as a stationary pose (comes to rest at every key)",
            ),
        ],
        default="CHAIN_MOTION",
    )

    min_tokens: IntProperty(
        name="Min Tokens",
        description="Minimum MotionBricks duration tokens (6 tokens = 18 frames @ 30fps ≈ 0.6s)",
        default=8,
        min=6,
        max=16,
    )

    max_tokens: IntProperty(
        name="Max Tokens",
        description="Maximum MotionBricks duration tokens (16 tokens = 58 frames @ 30fps ≈ 1.9s)",
        default=14,
        min=6,
        max=16,
    )

    correct_endpoints: BoolProperty(
        name="Exact Endpoint Lock",
        description="Blend out residual offset so generated motion hits your start & end key poses exactly",
        default=True,
    )

    endpoint_curve: EnumProperty(
        name="Blend Curve",
        description="Easing curve for endpoint correction blending",
        items=[
            ("smoothstep", "Smoothstep", "Gentle ease-in / ease-out (recommended)"),
            ("linear", "Linear", "Matches NVIDIA MotionBricks default linear blend"),
            ("smootherstep", "Smootherstep", "Extra-soft C2 ease-in / ease-out"),
        ],
        default="smoothstep",
    )

    apply_ground_clamp: BoolProperty(
        name="Floor Contact Clamp",
        description="Use AI-predicted foot contacts to prevent feet from penetrating below the floor",
        default=False,
    )

    ground_floor_z: FloatProperty(
        name="Floor Z",
        description="World Z height of the ground plane in Blender meters",
        default=0.0,
        unit="LENGTH",
    )

    ground_clamp_strength: FloatProperty(
        name="Clamp Strength",
        description="How strongly to enforce floor contact on interior frames",
        default=0.7,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )

    frame_step: IntProperty(
        name="Keyframe Step",
        description="Insert generated keyframes every N frames (1 = every frame, 2 = on twos)",
        default=1,
        min=1,
        max=6,
    )

    # --- Rig & Retarget Controls ---
    rig_preset: EnumProperty(
        name="Rig Profile",
        description="Bone mapping profile for the active armature",
        items=[
            ("AUTO", "Auto-Detect", "Automatically detect SOMA, Mixamo, Rigify, Studio FK, Auto-Rig Pro, VRM, or UE"),
            ("SOMA", "SOMA (Native)", "Native 30-joint NVIDIA SOMA skeleton"),
            ("MIXAMO", "Mixamo", "Adobe Mixamo humanoid skeleton (with or without mixamorig: prefix)"),
            ("RIGIFY_FK", "Rigify (FK Controls)", "Blender Rigify generated rig FK control bones"),
            ("RIGIFY_DEF", "Rigify (DEF / Metarig)", "Blender Rigify deform bones or metarig"),
            ("STUDIO_FK", "Studio FK (RIG_*_ctr)", "Custom studio character control rigs (e.g. RIG_root_ctr, ArmUp_fk.L, LegUp_fk.L)"),
            ("AUTO_RIG_PRO", "Auto-Rig Pro (FK)", "Auto-Rig Pro c_*_fk control bones"),
            ("VRM", "VRM / Unity Humanoid", "VRM (J_Bip_*) or Unity Humanoid rigs"),
            ("UE_MANNEQUIN", "Unreal Mannequin", "Unreal Engine Manny / Quinn skeleton"),
            ("CUSTOM", "Custom", "Manually customized bone mapping"),
        ],
        default="AUTO",
        update=_on_preset_changed,
    )

    auto_apose_compensation: BoolProperty(
        name="Auto A-Pose Compensation",
        description="Automatically compensate for A-pose rest arms (Rigify, VRM, UE) relative to SOMA T-pose",
        default=True,
    )

    scale_height: BoolProperty(
        name="Auto Scale Height",
        description="Normalize character hip height to SOMA's 1.01m proportions during AI inference",
        default=True,
    )

    add_mannequin_mesh: BoolProperty(
        name="Add Proxy Mannequin",
        description="Attach lightweight shaded proxy limbs when creating a new SOMA rig",
        default=True,
    )

    # One-click retargeting between two rigs
    retarget_source: PointerProperty(
        name="Source Rig",
        description="Animated source armature (e.g., SOMA_Rig)",
        type=bpy.types.Object,
        poll=_poll_armature,
    )

    retarget_target: PointerProperty(
        name="Target Rig",
        description="Target character armature (e.g., Mixamo or Rigify rig)",
        type=bpy.types.Object,
        poll=_poll_armature,
    )

    retarget_range_mode: EnumProperty(
        name="Frame Range",
        description="Which frames to retarget from Source Rig to Target Rig",
        items=[
            (
                "SOURCE_ACTION",
                "Source Action Range",
                "Automatically use only the animated keyframe range of the Source Rig (fastest)",
            ),
            ("SCENE", "Scene Frame Range", "Use Scene Start..End frame range"),
            ("CUSTOM", "Custom Range", "Manually specify Start and End frames"),
        ],
        default="SOURCE_ACTION",
    )

    retarget_use_scene_range: BoolProperty(
        name="Use Scene Frame Range",
        description="Legacy flag: uncheck to use Custom Start..End range",
        default=True,
    )

    retarget_keep_target_xy: BoolProperty(
        name="Keep Target Start XY",
        description="Animate the target character in place where it currently stands instead of teleporting onto the Source Rig",
        default=True,
    )

    retarget_frame_start: IntProperty(name="Start", default=1, min=0)
    retarget_frame_end: IntProperty(name="End", default=100, min=1)

    # Bone mapping collection
    bone_mappings: CollectionProperty(type=MW_BoneMappingItem)
    bone_mapping_index: IntProperty(default=0)
    detected_rig_label: StringProperty(default="")
    mapped_armature_name: StringProperty(default="")

    # --- Quick Keyframing Controls ---
    key_step_jump: IntProperty(
        name="Step",
        description="Frames to jump forward when clicking 'Key & Step'",
        default=30,
        min=1,
        max=300,
    )

    # --- Visual Pose Library, Image-to-Pose, Copy/Paste Pose & Offline Presets ---
    pose_library_category: EnumProperty(
        name="Category",
        description="Filter the Visual Pose Library by pose category or custom folder",
        items=CATEGORY_ITEMS,
        default="ALL",
        update=_on_pose_library_filter_changed,
    )

    pose_library_item: EnumProperty(
        name="Pose Reference",
        description="Royalty-free studio reference image (click to choose a pose for BlazePose 3D)",
        items=get_pose_enum_items,
    )

    custom_pose_library_dir: StringProperty(
        name="Custom Pose Folder",
        description="Optional folder of your own .jpg/.png full-body reference photos to browse in the gallery",
        default="",
        subtype="DIR_PATH",
        update=_on_custom_pose_dir_changed,
    )

    pose_reference_image: StringProperty(
        name="Reference Image",
        description="Photo or screenshot for local BlazePose 3D Image-to-Pose (~15 ms on CPU)",
        default="",
        subtype="FILE_PATH",
    )

    pose_mirror_image: BoolProperty(
        name="Mirror Photo (L/R)",
        description="Flip left/right when posing from a mirrored selfie or flipped reference image",
        default=False,
    )

    pose_auto_ground: BoolProperty(
        name="Auto-Ground Feet",
        description="Automatically align lowest foot/toe to the floor (uncheck for airborne jumps or elevated seats)",
        default=True,
    )

    pose_keep_root_anchor: BoolProperty(
        name="Relative to Current Root",
        description="Apply root offsets/yaw relative to the character's current position and facing direction",
        default=True,
    )

    pose_clamp_limits: BoolProperty(
        name="Clamp Anatomical Limits",
        description="Prevent elbows/knees from hyperextending beyond realistic human joint ranges",
        default=True,
    )

    offline_pose_preset: EnumProperty(
        name="Offline Pose",
        description="Built-in anatomical pose preset (works offline with no LLM)",
        items=[(k, label, f"Apply {label} pose") for k, (label, _) in OFFLINE_POSE_PRESETS.items()],
        default="ATHLETIC_READY",
    )

    # UI foldouts & status
    show_advanced: BoolProperty(name="Advanced Settings", default=False)
    last_status_message: StringProperty(default="")


CLASSES = (
    MW_BoneMappingItem,
    MW_SceneSettings,
)
