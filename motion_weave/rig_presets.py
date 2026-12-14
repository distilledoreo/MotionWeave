"""Built-in rig bone mapping presets (SOMA, Mixamo, Rigify, VRM, UE) and auto-detection."""

from __future__ import annotations

import json
from pathlib import Path

from .soma_constants import SOMA_JOINT_NAMES

# Maps SOMA joint name -> list of candidate bone names (ordered by priority).
RIG_PRESETS: dict[str, dict[str, tuple[str, ...]]] = {
    "SOMA": {name: (name,) for name in SOMA_JOINT_NAMES},
    "MIXAMO": {
        "Hips": ("mixamorig:Hips", "Hips"),
        "Spine1": ("mixamorig:Spine", "Spine"),
        "Spine2": ("mixamorig:Spine1", "Spine1"),
        "Chest": ("mixamorig:Spine2", "Spine2"),
        "Neck1": ("mixamorig:Neck", "Neck"),
        "Neck2": (),
        "Head": ("mixamorig:Head", "Head"),
        "Jaw": (),
        "LeftEye": ("mixamorig:LeftEye", "LeftEye"),
        "RightEye": ("mixamorig:RightEye", "RightEye"),
        "LeftShoulder": ("mixamorig:LeftShoulder", "LeftShoulder"),
        "LeftArm": ("mixamorig:LeftArm", "LeftArm"),
        "LeftForeArm": ("mixamorig:LeftForeArm", "LeftForeArm"),
        "LeftHand": ("mixamorig:LeftHand", "LeftHand"),
        "LeftHandThumbEnd": ("mixamorig:LeftHandThumb3", "mixamorig:LeftHandThumb4", "LeftHandThumb3"),
        "LeftHandMiddleEnd": ("mixamorig:LeftHandMiddle3", "mixamorig:LeftHandMiddle4", "LeftHandMiddle3"),
        "RightShoulder": ("mixamorig:RightShoulder", "RightShoulder"),
        "RightArm": ("mixamorig:RightArm", "RightArm"),
        "RightForeArm": ("mixamorig:RightForeArm", "RightForeArm"),
        "RightHand": ("mixamorig:RightHand", "RightHand"),
        "RightHandThumbEnd": ("mixamorig:RightHandThumb3", "mixamorig:RightHandThumb4", "RightHandThumb3"),
        "RightHandMiddleEnd": ("mixamorig:RightHandMiddle3", "mixamorig:RightHandMiddle4", "RightHandMiddle3"),
        "LeftLeg": ("mixamorig:LeftUpLeg", "LeftUpLeg"),
        "LeftShin": ("mixamorig:LeftLeg", "LeftLeg"),
        "LeftFoot": ("mixamorig:LeftFoot", "LeftFoot"),
        "LeftToeBase": ("mixamorig:LeftToeBase", "LeftToeBase"),
        "RightLeg": ("mixamorig:RightUpLeg", "RightUpLeg"),
        "RightShin": ("mixamorig:RightLeg", "RightLeg"),
        "RightFoot": ("mixamorig:RightFoot", "RightFoot"),
        "RightToeBase": ("mixamorig:RightToeBase", "RightToeBase"),
    },
    "RIGIFY_FK": {
        "Hips": ("torso", "hips", "DEF-spine", "spine"),
        "Spine1": ("spine_fk.001", "spine_fk", "DEF-spine.001"),
        "Spine2": ("spine_fk.002", "DEF-spine.002"),
        "Chest": ("spine_fk.003", "chest", "DEF-spine.003"),
        "Neck1": ("neck", "DEF-spine.004"),
        "Neck2": ("DEF-spine.005",),
        "Head": ("head", "DEF-spine.006"),
        "Jaw": ("jaw_master", "jaw"),
        "LeftEye": ("eye.L",),
        "RightEye": ("eye.R",),
        "LeftShoulder": ("shoulder.L", "DEF-shoulder.L"),
        "LeftArm": ("upper_arm_fk.L", "DEF-upper_arm.L"),
        "LeftForeArm": ("forearm_fk.L", "DEF-forearm.L"),
        "LeftHand": ("hand_fk.L", "DEF-hand.L"),
        "LeftHandThumbEnd": ("thumb.03.L", "f_thumb.03.L"),
        "LeftHandMiddleEnd": ("f_middle.03.L",),
        "RightShoulder": ("shoulder.R", "DEF-shoulder.R"),
        "RightArm": ("upper_arm_fk.R", "DEF-upper_arm.R"),
        "RightForeArm": ("forearm_fk.R", "DEF-forearm.R"),
        "RightHand": ("hand_fk.R", "DEF-hand.R"),
        "RightHandThumbEnd": ("thumb.03.R", "f_thumb.03.R"),
        "RightHandMiddleEnd": ("f_middle.03.R",),
        "LeftLeg": ("thigh_fk.L", "DEF-thigh.L"),
        "LeftShin": ("shin_fk.L", "DEF-shin.L"),
        "LeftFoot": ("foot_fk.L", "DEF-foot.L"),
        "LeftToeBase": ("toe_fk.L", "toe.L", "DEF-toe.L"),
        "RightLeg": ("thigh_fk.R", "DEF-thigh.R"),
        "RightShin": ("shin_fk.R", "DEF-shin.R"),
        "RightFoot": ("foot_fk.R", "DEF-foot.R"),
        "RightToeBase": ("toe_fk.R", "toe.R", "DEF-toe.R"),
    },
    "RIGIFY_DEF": {
        "Hips": ("DEF-spine", "spine"),
        "Spine1": ("DEF-spine.001", "spine.001"),
        "Spine2": ("DEF-spine.002", "spine.002"),
        "Chest": ("DEF-spine.003", "spine.003"),
        "Neck1": ("DEF-spine.004", "spine.004"),
        "Neck2": ("DEF-spine.005", "spine.005"),
        "Head": ("DEF-spine.006", "spine.006"),
        "Jaw": ("DEF-jaw",),
        "LeftEye": ("DEF-eye.L",),
        "RightEye": ("DEF-eye.R",),
        "LeftShoulder": ("DEF-shoulder.L", "shoulder.L"),
        "LeftArm": ("DEF-upper_arm.L", "upper_arm.L"),
        "LeftForeArm": ("DEF-forearm.L", "forearm.L"),
        "LeftHand": ("DEF-hand.L", "hand.L"),
        "LeftHandThumbEnd": ("DEF-thumb.03.L", "thumb.03.L"),
        "LeftHandMiddleEnd": ("DEF-f_middle.03.L", "f_middle.03.L"),
        "RightShoulder": ("DEF-shoulder.R", "shoulder.R"),
        "RightArm": ("DEF-upper_arm.R", "upper_arm.R"),
        "RightForeArm": ("DEF-forearm.R", "forearm.R"),
        "RightHand": ("DEF-hand.R", "hand.R"),
        "RightHandThumbEnd": ("DEF-thumb.03.R", "thumb.03.R"),
        "RightHandMiddleEnd": ("DEF-f_middle.03.R", "f_middle.03.R"),
        "LeftLeg": ("DEF-thigh.L", "thigh.L"),
        "LeftShin": ("DEF-shin.L", "shin.L"),
        "LeftFoot": ("DEF-foot.L", "foot.L"),
        "LeftToeBase": ("DEF-toe.L", "toe.L"),
        "RightLeg": ("DEF-thigh.R", "thigh.R"),
        "RightShin": ("DEF-shin.R", "shin.R"),
        "RightFoot": ("DEF-foot.R", "foot.R"),
        "RightToeBase": ("DEF-toe.R", "toe.R"),
    },
    "VRM": {
        "Hips": ("J_Bip_C_Hips", "hips", "Hips"),
        "Spine1": ("J_Bip_C_Spine", "spine", "Spine"),
        "Spine2": ("J_Bip_C_Chest", "chest", "Chest"),
        "Chest": ("J_Bip_C_UpperChest", "upperChest", "UpperChest"),
        "Neck1": ("J_Bip_C_Neck", "neck", "Neck"),
        "Neck2": (),
        "Head": ("J_Bip_C_Head", "head", "Head"),
        "Jaw": ("J_Adj_C_Jaw", "jaw"),
        "LeftEye": ("J_Adj_L_FaceEye", "leftEye"),
        "RightEye": ("J_Adj_R_FaceEye", "rightEye"),
        "LeftShoulder": ("J_Bip_L_Shoulder", "leftShoulder", "Shoulder.L"),
        "LeftArm": ("J_Bip_L_UpperArm", "leftUpperArm", "UpperArm.L"),
        "LeftForeArm": ("J_Bip_L_LowerArm", "leftLowerArm", "LowerArm.L"),
        "LeftHand": ("J_Bip_L_Hand", "leftHand", "Hand.L"),
        "LeftHandThumbEnd": ("J_Bip_L_Thumb3",),
        "LeftHandMiddleEnd": ("J_Bip_L_Middle3",),
        "RightShoulder": ("J_Bip_R_Shoulder", "rightShoulder", "Shoulder.R"),
        "RightArm": ("J_Bip_R_UpperArm", "rightUpperArm", "UpperArm.R"),
        "RightForeArm": ("J_Bip_R_LowerArm", "rightLowerArm", "LowerArm.R"),
        "RightHand": ("J_Bip_R_Hand", "rightHand", "Hand.R"),
        "RightHandThumbEnd": ("J_Bip_R_Thumb3",),
        "RightHandMiddleEnd": ("J_Bip_R_Middle3",),
        "LeftLeg": ("J_Bip_L_UpperLeg", "leftUpperLeg", "UpperLeg.L"),
        "LeftShin": ("J_Bip_L_LowerLeg", "leftLowerLeg", "LowerLeg.L"),
        "LeftFoot": ("J_Bip_L_Foot", "leftFoot", "Foot.L"),
        "LeftToeBase": ("J_Bip_L_ToeBase", "leftToes", "ToeBase.L"),
        "RightLeg": ("J_Bip_R_UpperLeg", "rightUpperLeg", "UpperLeg.R"),
        "RightShin": ("J_Bip_R_LowerLeg", "rightLowerLeg", "LowerLeg.R"),
        "RightFoot": ("J_Bip_R_Foot", "rightFoot", "Foot.R"),
        "RightToeBase": ("J_Bip_R_ToeBase", "rightToes", "ToeBase.R"),
    },
    "UE_MANNEQUIN": {
        "Hips": ("pelvis",),
        "Spine1": ("spine_01",),
        "Spine2": ("spine_02",),
        "Chest": ("spine_03",),
        "Neck1": ("neck_01",),
        "Neck2": ("neck_02",),
        "Head": ("head",),
        "Jaw": (),
        "LeftEye": (),
        "RightEye": (),
        "LeftShoulder": ("clavicle_l",),
        "LeftArm": ("upperarm_l",),
        "LeftForeArm": ("lowerarm_l",),
        "LeftHand": ("hand_l",),
        "LeftHandThumbEnd": ("thumb_03_l",),
        "LeftHandMiddleEnd": ("middle_03_l",),
        "RightShoulder": ("clavicle_r",),
        "RightArm": ("upperarm_r",),
        "RightForeArm": ("lowerarm_r",),
        "RightHand": ("hand_r",),
        "RightHandThumbEnd": ("thumb_03_r",),
        "RightHandMiddleEnd": ("middle_03_r",),
        "LeftLeg": ("thigh_l",),
        "LeftShin": ("calf_l",),
        "LeftFoot": ("foot_l",),
        "LeftToeBase": ("ball_l",),
        "RightLeg": ("thigh_r",),
        "RightShin": ("calf_r",),
        "RightFoot": ("foot_r",),
        "RightToeBase": ("ball_r",),
    },
    "STUDIO_FK": {
        "Hips": ("RIG_root_ctr", "root_ctr", "Pelvis", "pelvis_ctr", "hips_ctr"),
        "Spine1": ("RIG_spine01_ctr", "spine01_ctr", "Spine01"),
        "Spine2": ("RIG_spine02_ctr", "spine02_ctr", "Spine02"),
        "Chest": ("RIG_spine03_ctr", "spine03_ctr", "Spine03", "Chest_ctr"),
        "Neck1": ("Neck", "neck_ctr", "RIG_neck_ctr"),
        "Neck2": ("Neck02",),
        "Head": ("Head", "head_ctr", "RIG_head_ctr"),
        "Jaw": ("Jaw", "jaw_ctr"),
        "LeftEye": ("Eye.L", "eye.L"),
        "RightEye": ("Eye.R", "eye.R"),
        "LeftShoulder": ("ArmClavicle.L", "clavicle.L", "Shoulder.L"),
        "LeftArm": ("ArmUp_fk.L", "ArmUp.L"),
        "LeftForeArm": ("ArmLow_fk.L", "ArmLow.L"),
        "LeftHand": ("ArmWrist_fk.L", "ArmHand_fk.L", "ArmWrist.L"),
        "LeftHandThumbEnd": ("Thumb03.L", "thumb_03.L"),
        "LeftHandMiddleEnd": ("Middle03.L", "middle_03.L"),
        "RightShoulder": ("ArmClavicle.R", "clavicle.R", "Shoulder.R"),
        "RightArm": ("ArmUp_fk.R", "ArmUp.R"),
        "RightForeArm": ("ArmLow_fk.R", "ArmLow.R"),
        "RightHand": ("ArmWrist_fk.R", "ArmHand_fk.R", "ArmWrist.R"),
        "RightHandThumbEnd": ("Thumb03.R", "thumb_03.R"),
        "RightHandMiddleEnd": ("Middle03.R", "middle_03.R"),
        "LeftLeg": ("LegUp_fk.L", "LegUp.L"),
        "LeftShin": ("LegLow_fk.L", "LegLow.L"),
        "LeftFoot": ("LegFoot_fk.L", "LegFoot.L"),
        "LeftToeBase": ("LegToes_fk.L", "LegToes.L", "LegToe_fk.L"),
        "RightLeg": ("LegUp_fk.R", "LegUp.R"),
        "RightShin": ("LegLow_fk.R", "LegLow.R"),
        "RightFoot": ("LegFoot_fk.R", "LegFoot.R"),
        "RightToeBase": ("LegToes_fk.R", "LegToes.R", "LegToe_fk.R"),
    },
    "AUTO_RIG_PRO": {
        "Hips": ("c_root_master.x", "c_root.x", "root.x"),
        "Spine1": ("c_spine_01.x", "spine_01.x"),
        "Spine2": ("c_spine_02.x", "spine_02.x"),
        "Chest": ("c_spine_03.x", "spine_03.x"),
        "Neck1": ("c_neck.x", "neck.x"),
        "Neck2": (),
        "Head": ("c_head.x", "head.x"),
        "Jaw": ("c_jawbone.x",),
        "LeftEye": ("c_eye.l",),
        "RightEye": ("c_eye.r",),
        "LeftShoulder": ("c_shoulder.l",),
        "LeftArm": ("c_arm_fk.l", "arm_stretch.l"),
        "LeftForeArm": ("c_forearm_fk.l", "forearm_stretch.l"),
        "LeftHand": ("c_hand_fk.l", "hand.l"),
        "LeftHandThumbEnd": ("c_thumb3.l",),
        "LeftHandMiddleEnd": ("c_middle3.l",),
        "RightShoulder": ("c_shoulder.r",),
        "RightArm": ("c_arm_fk.r", "arm_stretch.r"),
        "RightForeArm": ("c_forearm_fk.r", "forearm_stretch.r"),
        "RightHand": ("c_hand_fk.r", "hand.r"),
        "RightHandThumbEnd": ("c_thumb3.r",),
        "RightHandMiddleEnd": ("c_middle3.r",),
        "LeftLeg": ("c_thigh_fk.l", "thigh_stretch.l"),
        "LeftShin": ("c_leg_fk.l", "leg_stretch.l"),
        "LeftFoot": ("c_foot_fk.l", "foot.l"),
        "LeftToeBase": ("c_toes_fk.l", "toes_01.l"),
        "RightLeg": ("c_thigh_fk.r", "thigh_stretch.r"),
        "RightShin": ("c_leg_fk.r", "leg_stretch.r"),
        "RightFoot": ("c_foot_fk.r", "foot.r"),
        "RightToeBase": ("c_toes_fk.r", "toes_01.r"),
    },
}

# Core joints required for reliable pose extraction and heading estimation.
CORE_SOMA_JOINTS = (
    "Hips",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "LeftArm",
    "LeftForeArm",
    "RightArm",
    "RightForeArm",
)


def _match_bone_name(candidates: tuple[str, ...], bone_names: set[str], lower_map: dict[str, str]) -> str:
    """Resolve the best matching bone name in an armature, supporting namespaces like mixamorig1:."""
    for cand in candidates:
        if cand in bone_names:
            return cand
    # Try case-insensitive match
    for cand in candidates:
        low = cand.lower()
        if low in lower_map:
            return lower_map[low]
    # Try stripping namespace prefixes (e.g. mixamorig2:Hips -> Hips)
    stripped_map: dict[str, str] = {}
    for bn in bone_names:
        if ":" in bn:
            stripped_map.setdefault(bn.rsplit(":", 1)[-1].lower(), bn)
    for cand in candidates:
        tail = cand.rsplit(":", 1)[-1].lower()
        if tail in stripped_map:
            return stripped_map[tail]
    return ""


def build_mapping_for_preset(preset_name: str, bone_names: list[str] | set[str]) -> dict[str, str]:
    """Build a SOMA_joint -> rig_bone_name mapping for a given preset and set of armature bone names."""
    preset = RIG_PRESETS.get(preset_name, RIG_PRESETS["SOMA"])
    bset = set(bone_names)
    lower_map = {b.lower(): b for b in bset}
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for soma_joint in SOMA_JOINT_NAMES:
        cands = preset.get(soma_joint, ())
        matched = _match_bone_name(cands, bset, lower_map)
        if matched and matched not in used:
            mapping[soma_joint] = matched
            used.add(matched)
        else:
            mapping[soma_joint] = ""
    return mapping


def detect_rig_preset(bone_names: list[str] | set[str]) -> tuple[str, dict[str, str], int]:
    """Auto-detect the best matching rig preset for an armature.

    Returns:
        (preset_name, mapping_dict, core_match_count)
    """
    bset = set(bone_names)

    # Check exact SOMA first (if LeftShin + RightShin + Spine1 + Hips exist -> native SOMA)
    soma_map = build_mapping_for_preset("SOMA", bset)
    soma_hits = sum(1 for v in soma_map.values() if v)
    if soma_hits >= 22 and soma_map.get("LeftShin") and soma_map.get("RightShin"):
        core_hits = sum(1 for k in CORE_SOMA_JOINTS if soma_map.get(k))
        return "SOMA", soma_map, core_hits

    best_name = "CUSTOM"
    best_map: dict[str, str] = {n: "" for n in SOMA_JOINT_NAMES}
    best_score = (-1, -1)

    for pname in ("MIXAMO", "RIGIFY_FK", "STUDIO_FK", "AUTO_RIG_PRO", "RIGIFY_DEF", "VRM", "UE_MANNEQUIN", "SOMA"):
        mp = build_mapping_for_preset(pname, bset)
        core_hits = sum(1 for k in CORE_SOMA_JOINTS if mp.get(k))
        total_hits = sum(1 for v in mp.values() if v)
        # Prefer FK animator control presets over raw deform bones when both match equally
        bonus = 1 if (
            (pname == "RIGIFY_FK" and "thigh_fk.L" in bset)
            or (pname == "STUDIO_FK" and ("ArmUp_fk.L" in bset or "RIG_root_ctr" in bset))
            or (pname == "AUTO_RIG_PRO" and "c_thigh_fk.l" in bset)
        ) else 0
        score = (core_hits, total_hits + bonus)
        if score > best_score:
            best_score = score
            best_name = pname
            best_map = mp

    if best_score[0] < 5:
        return "CUSTOM", best_map, max(0, best_score[0])
    return best_name, best_map, best_score[0]


def save_mapping_json(filepath: str | Path, preset_name: str, mapping: dict[str, str]) -> None:
    """Save a bone mapping dictionary to a JSON file for sharing/customization."""
    payload = {
        "schema": "motion_weave_bone_mapping_v1",
        "preset": preset_name,
        "mapping": {k: mapping.get(k, "") for k in SOMA_JOINT_NAMES},
    }
    Path(filepath).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_mapping_json(filepath: str | Path) -> tuple[str, dict[str, str]]:
    """Load a bone mapping dictionary from a JSON file."""
    data = json.loads(Path(filepath).read_text(encoding="utf-8"))
    raw = data.get("mapping", data)
    mapping = {k: str(raw.get(k, "")) for k in SOMA_JOINT_NAMES}
    return str(data.get("preset", "CUSTOM")), mapping
