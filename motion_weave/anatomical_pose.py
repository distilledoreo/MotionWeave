"""Anatomical JSON <-> SOMA pose solver, LLM system prompt, and offline pose library."""

from __future__ import annotations

import copy
import json
import math
import re
from typing import Any

import numpy as np

from .inference import SomaPose
from .soma_constants import (
    SOMA_DEFAULT_HIP_HEIGHT,
    SOMA_JOINT_INDEX,
    SOMA_LOCAL_OFFSETS,
    SOMA_NUM_JOINTS,
    SOMA_PARENT_INDICES,
    SOMA_TPOSE_GLOBAL_ROTATIONS,
)
from .soma_math import fk_soma_world_positions

# Copyable system prompt for any frontier or local LLM (ChatGPT, Claude, Gemini, Ollama, etc.)
POSE_SYSTEM_PROMPT = """You are an expert 3D character animator and biomechanics rigger.
Your task is to convert a natural-language pose description (and optionally a current pose JSON to refine) into a single, physically plausible 3D human key pose expressed as anatomical joint angles in degrees.

OUTPUT RULES:
- Return ONLY a single valid JSON object. No markdown fences, no explanations, no trailing commas.
- Include all top-level keys, OR when refining a provided current_pose, return the full updated JSON object.
- All angles are in DEGREES. All positions are in METERS.

COORDINATE & NEUTRAL POSE CONVENTION (0 deg everywhere):
- Character stands upright on the ground plane (floor = 0.0 m), facing FORWARD, feet hip-width apart, legs straight, spine upright, head level, and arms hanging straight down by the sides with palms facing inward toward the thighs.
- Relative root placement (keep at 0 unless the prompt specifies movement/turning):
  - "offset_forward": meters forward (+ = forward, - = backward)
  - "offset_left": meters sideways (+ = character's left, - = character's right)
  - "facing_yaw": degrees turning whole body around vertical axis (+ = turn left / CCW from above, - = turn right / CW)
  - "hips_height": "auto" (automatically places the lowest foot on the floor) OR a float in meters (standing ~0.98, crouch ~0.55-0.70, airborne jump ~1.15-1.50)

JOINT ANGLE CONVENTIONS & ANATOMICAL LIMITS (DEGREES):
1. "pelvis" (tilt of hips relative to vertical):
   - "pitch": [-45, 60]  (+ = tilt pelvis / lean torso forward, - = tilt backward)
   - "roll":  [-30, 30]  (+ = drop right hip / lift left hip, - = drop left hip)
   - "yaw":   [-45, 45]  (+ = twist hips left relative to facing_yaw, - = twist right)

2. "spine" (total bend distributed smoothly across Spine1, Spine2, Chest):
   - "pitch": [-35, 70]  (+ = flex / hunch forward, - = arch backward)
   - "roll":  [-35, 35]  (+ = lean torso to character's left, - = lean to character's right)
   - "yaw":   [-55, 55]  (+ = twist chest left, - = twist chest right)

3. "neck_head" (distributed across Neck and Head):
   - "pitch": [-45, 50]  (+ = chin down / look down, - = chin up / look up)
   - "roll":  [-35, 35]  (+ = tilt left ear toward left shoulder, - = right ear toward right shoulder)
   - "yaw":   [-70, 70]  (+ = look left, - = look right)

4. "left_arm" and "right_arm" (mirrored symmetrically so positive means the SAME anatomical action on both sides):
   - "clavicle_raise":   [-10, 30]   (+ = shrug shoulder up, - = depress shoulder)
   - "clavicle_forward": [-15, 25]   (+ = protract shoulder forward, - = pull shoulder blade back)
   - "shoulder_pitch":   [-50, 175]  (+ = swing arm forward & overhead, - = swing arm backward)
   - "shoulder_abduct":  [-20, 165]  (+ = raise arm sideways away from body; 90 = T-pose)
   - "shoulder_twist":   [-80, 80]   (+ = external rotation / thumb outward, - = internal rotation)
   - "elbow_bend":       [0, 145]    (+ = flex elbow; 0 = straight, 90 = right angle)
   - "forearm_twist":    [-80, 80]   (+ = supinate / palm up-forward, - = pronate / palm down-back)
   - "wrist_pitch":      [-65, 65]   (+ = bend palm toward inner forearm, - = bend back of hand)
   - "wrist_yaw":        [-25, 35]   (+ = angle hand toward pinky side, - = toward thumb side)

5. "left_leg" and "right_leg" (mirrored symmetrically so positive means the SAME anatomical action on both sides):
   - "hip_pitch":   [-35, 125]  (+ = swing thigh forward / lift knee, - = extend thigh backward)
   - "hip_abduct":  [-20, 65]   (+ = spread leg sideways outward, - = cross leg inward)
   - "hip_twist":   [-45, 45]   (+ = turn knee/toes outward, - = turn inward)
   - "knee_bend":   [0, 145]    (+ = flex knee backward; 0 = straight leg)
   - "ankle_pitch": [-50, 40]   (+ = dorsiflex / pull toes up, - = plantarflex / point toes down)
   - "ankle_roll":  [-25, 25]   (+ = tilt sole inward, - = tilt sole outward)
   - "toe_bend":    [-20, 55]   (+ = bend toes upward as when pushing off)

BIOMECHANICAL POSING GUIDELINES:
- Distribute posture naturally: engage pelvis, spine, and clavicles during dynamic poses.
- When raising an arm above 75 deg (shoulder_pitch or shoulder_abduct), add 8-20 deg of clavicle_raise.
- Keep standing/crouching feet flat on the ground: compensate shin tilt with ankle_pitch (~ knee_bend - hip_pitch - pelvis.pitch).
- Use contrapposto and counter-rotation (spine counter-twists pelvis; opposite arm swings with opposite leg).
- Counter-pitch neck_head negatively when torso leans forward so the character looks ahead.
- If a current_pose JSON is provided, preserve unspecified joints and modify only what the user asked to change.

JSON SCHEMA EXAMPLE (relaxed athletic ready stance):
{
  "root": { "offset_forward": 0.0, "offset_left": 0.0, "facing_yaw": 0.0, "hips_height": "auto" },
  "pelvis": { "pitch": 12.0, "roll": 0.0, "yaw": -10.0 },
  "spine": { "pitch": 14.0, "roll": 0.0, "yaw": 12.0 },
  "neck_head": { "pitch": -18.0, "roll": 0.0, "yaw": -4.0 },
  "left_arm": { "clavicle_raise": 4.0, "clavicle_forward": 8.0, "shoulder_pitch": 42.0, "shoulder_abduct": 22.0, "shoulder_twist": -15.0, "elbow_bend": 85.0, "forearm_twist": 10.0, "wrist_pitch": 0.0, "wrist_yaw": 0.0 },
  "right_arm": { "clavicle_raise": 4.0, "clavicle_forward": 6.0, "shoulder_pitch": 28.0, "shoulder_abduct": 20.0, "shoulder_twist": -12.0, "elbow_bend": 95.0, "forearm_twist": 10.0, "wrist_pitch": 0.0, "wrist_yaw": 0.0 },
  "left_leg": { "hip_pitch": 34.0, "hip_abduct": 12.0, "hip_twist": 10.0, "knee_bend": 48.0, "ankle_pitch": 14.0, "ankle_roll": 0.0, "toe_bend": 0.0 },
  "right_leg": { "hip_pitch": -14.0, "hip_abduct": 14.0, "hip_twist": 18.0, "knee_bend": 36.0, "ankle_pitch": 22.0, "ankle_roll": 0.0, "toe_bend": 12.0 }
}"""

# Anatomical joint limits (min_deg, max_deg)
LIMITS: dict[str, dict[str, tuple[float, float]]] = {
    "pelvis": {"pitch": (-45.0, 60.0), "roll": (-30.0, 30.0), "yaw": (-45.0, 45.0)},
    "spine": {"pitch": (-35.0, 70.0), "roll": (-35.0, 35.0), "yaw": (-55.0, 55.0)},
    "neck_head": {"pitch": (-45.0, 50.0), "roll": (-35.0, 35.0), "yaw": (-70.0, 70.0)},
    "arm": {
        "clavicle_raise": (-10.0, 30.0),
        "clavicle_forward": (-15.0, 25.0),
        "shoulder_pitch": (-50.0, 175.0),
        "shoulder_abduct": (-20.0, 165.0),
        "shoulder_twist": (-80.0, 80.0),
        "elbow_bend": (0.0, 145.0),
        "forearm_twist": (-80.0, 80.0),
        "wrist_pitch": (-65.0, 65.0),
        "wrist_yaw": (-25.0, 35.0),
    },
    "leg": {
        "hip_pitch": (-35.0, 125.0),
        "hip_abduct": (-20.0, 65.0),
        "hip_twist": (-45.0, 45.0),
        "knee_bend": (0.0, 145.0),
        "ankle_pitch": (-50.0, 40.0),
        "ankle_roll": (-25.0, 25.0),
        "toe_bend": (-20.0, 55.0),
    },
}


def default_anatomical_pose() -> dict[str, Any]:
    """Return a clean zeroed neutral anatomical pose dict (arms hanging by sides)."""
    arm_zero = {k: 0.0 for k in LIMITS["arm"]}
    leg_zero = {k: 0.0 for k in LIMITS["leg"]}
    return {
        "root": {"offset_forward": 0.0, "offset_left": 0.0, "facing_yaw": 0.0, "hips_height": "auto"},
        "pelvis": {"pitch": 0.0, "roll": 0.0, "yaw": 0.0},
        "spine": {"pitch": 0.0, "roll": 0.0, "yaw": 0.0},
        "neck_head": {"pitch": 0.0, "roll": 0.0, "yaw": 0.0},
        "left_arm": dict(arm_zero),
        "right_arm": dict(arm_zero),
        "left_leg": dict(leg_zero),
        "right_leg": dict(leg_zero),
    }


def _rx(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def _ry(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _rz(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _build_neutral_arms_down_rotations() -> np.ndarray:
    """Compute canonical arms-down standing SOMA global rotations (30, 3, 3)."""
    rots = SOMA_TPOSE_GLOBAL_ROTATIONS.copy()
    r_left_down = _rz(-90.0)
    r_right_down = _rz(90.0)
    for name in ("LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd"):
        j = SOMA_JOINT_INDEX[name]
        rots[j] = r_left_down @ rots[j]
    for name in ("RightArm", "RightForeArm", "RightHand", "RightHandThumbEnd", "RightHandMiddleEnd"):
        j = SOMA_JOINT_INDEX[name]
        rots[j] = r_right_down @ rots[j]
    return rots


NEUTRAL_ARMS_DOWN_ROTATIONS = _build_neutral_arms_down_rotations()

# T-pose foot sole clearances in SOMA Y-up meters (from SOMA rest pose)
_FOOT_ANKLE_HEIGHT = 0.0747
_TOE_HEIGHT = 0.0241


def _clamp(val: Any, lo: float, hi: float, clamp_enabled: bool = True) -> float:
    try:
        f = float(val)
        if not math.isfinite(f):
            f = 0.0
    except (TypeError, ValueError):
        f = 0.0
    if clamp_enabled:
        return max(lo, min(hi, f))
    return f


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly parse the first complete JSON pose object from raw LLM output."""
    raw = text.strip()
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()

    start = raw.find("{")
    if start == -1:
        raise ValueError("No JSON object found in model output.")
    candidate = raw[start:]
    # Remove trailing commas before } or ] (common LLM slip)
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)

    decoder = json.JSONDecoder()
    try:
        data, _ = decoder.raw_decode(candidate)
    except json.JSONDecodeError:
        # Fallback: slice up to last '}'
        end = candidate.rfind("}")
        if end == -1:
            raise
        data = json.loads(candidate[: end + 1])

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object describing the pose.")
    return data


def sanitize_anatomical_pose(pose_dict: dict[str, Any], clamp_limits: bool = True) -> dict[str, Any]:
    """Fill missing keys with neutral defaults and optionally clamp to anatomical limits."""
    out = default_anatomical_pose()

    root_in = pose_dict.get("root", {}) if isinstance(pose_dict.get("root"), dict) else {}
    out["root"]["offset_forward"] = _clamp(root_in.get("offset_forward", 0.0), -20.0, 20.0, clamp_limits)
    out["root"]["offset_left"] = _clamp(root_in.get("offset_left", 0.0), -20.0, 20.0, clamp_limits)
    out["root"]["facing_yaw"] = _clamp(root_in.get("facing_yaw", 0.0), -360.0, 360.0, clamp_limits)
    hh = root_in.get("hips_height", "auto")
    if isinstance(hh, str) and hh.strip().lower() == "auto":
        out["root"]["hips_height"] = "auto"
    else:
        out["root"]["hips_height"] = _clamp(hh, 0.15, 2.5, clamp_limits)

    for grp in ("pelvis", "spine", "neck_head"):
        src = pose_dict.get(grp, {}) if isinstance(pose_dict.get(grp), dict) else {}
        for k, (lo, hi) in LIMITS[grp].items():
            out[grp][k] = _clamp(src.get(k, 0.0), lo, hi, clamp_limits)

    for grp in ("left_arm", "right_arm"):
        src = pose_dict.get(grp, {}) if isinstance(pose_dict.get(grp), dict) else {}
        for k, (lo, hi) in LIMITS["arm"].items():
            out[grp][k] = _clamp(src.get(k, 0.0), lo, hi, clamp_limits)

    for grp in ("left_leg", "right_leg"):
        src = pose_dict.get(grp, {}) if isinstance(pose_dict.get(grp), dict) else {}
        for k, (lo, hi) in LIMITS["leg"].items():
            out[grp][k] = _clamp(src.get(k, 0.0), lo, hi, clamp_limits)

    return out


def mirror_anatomical_pose(pose_dict: dict[str, Any]) -> dict[str, Any]:
    """Mirror an anatomical pose left <-> right (swaps arms/legs, negates roll/yaw/offset_left)."""
    p = sanitize_anatomical_pose(pose_dict, clamp_limits=False)
    out = copy.deepcopy(p)
    out["root"]["offset_left"] = -p["root"]["offset_left"]
    out["root"]["facing_yaw"] = -p["root"]["facing_yaw"]
    for grp in ("pelvis", "spine", "neck_head"):
        out[grp]["roll"] = -p[grp]["roll"]
        out[grp]["yaw"] = -p[grp]["yaw"]
    out["left_arm"], out["right_arm"] = copy.deepcopy(p["right_arm"]), copy.deepcopy(p["left_arm"])
    out["left_leg"], out["right_leg"] = copy.deepcopy(p["right_leg"]), copy.deepcopy(p["left_leg"])
    return out


def anatomical_pose_to_soma(
    pose_dict: dict[str, Any],
    base_root_xz: tuple[float, float] = (0.0, 0.0),
    base_facing_yaw_deg: float = 0.0,
    clamp_limits: bool = True,
) -> SomaPose:
    """Convert an anatomical JSON pose dictionary into a canonical SOMA SomaPose (Y-up meters).

    Args:
        pose_dict: Anatomical pose dict matching POSE_SYSTEM_PROMPT schema.
        base_root_xz: Optional starting (x, z) ground coordinates in SOMA space to add offsets onto.
        base_facing_yaw_deg: Optional base heading in degrees (0 = +Z forward).
        clamp_limits: Clamp joint angles to anatomical ranges.
    """
    p = sanitize_anatomical_pose(pose_dict, clamp_limits=clamp_limits)

    # Per-joint delta rotations in character-aligned upright space (I = neutral arms-down standing)
    joint_deltas = [np.eye(3, dtype=np.float32) for _ in range(SOMA_NUM_JOINTS)]

    total_yaw = base_facing_yaw_deg + p["root"]["facing_yaw"]
    pel = p["pelvis"]
    joint_deltas[SOMA_JOINT_INDEX["Hips"]] = (
        _ry(total_yaw) @ _ry(pel["yaw"]) @ _rz(pel["roll"]) @ _rx(pel["pitch"])
    )

    # Spine distributed smoothly across Spine1 (30%), Spine2 (35%), Chest (35%)
    sp = p["spine"]
    for name, w in (("Spine1", 0.30), ("Spine2", 0.35), ("Chest", 0.35)):
        joint_deltas[SOMA_JOINT_INDEX[name]] = _ry(w * sp["yaw"]) @ _rz(-w * sp["roll"]) @ _rx(w * sp["pitch"])

    # Neck & Head distributed across Neck1 (25%), Neck2 (25%), Head (50%)
    nh = p["neck_head"]
    for name, w in (("Neck1", 0.25), ("Neck2", 0.25), ("Head", 0.50)):
        joint_deltas[SOMA_JOINT_INDEX[name]] = _ry(w * nh["yaw"]) @ _rz(-w * nh["roll"]) @ _rx(w * nh["pitch"])

    # Arms (side = +1 for Left, -1 for Right)
    for side, prefix, key in ((1.0, "Left", "left_arm"), (-1.0, "Right", "right_arm")):
        arm = p[key]
        joint_deltas[SOMA_JOINT_INDEX[f"{prefix}Shoulder"]] = (
            _rz(side * arm["clavicle_raise"]) @ _ry(-side * arm["clavicle_forward"])
        )
        joint_deltas[SOMA_JOINT_INDEX[f"{prefix}Arm"]] = (
            _rx(-arm["shoulder_pitch"])
            @ _rz(side * arm["shoulder_abduct"])
            @ _ry(side * arm["shoulder_twist"])
        )
        joint_deltas[SOMA_JOINT_INDEX[f"{prefix}ForeArm"]] = (
            _rx(-arm["elbow_bend"]) @ _ry(side * arm["forearm_twist"])
        )
        joint_deltas[SOMA_JOINT_INDEX[f"{prefix}Hand"]] = (
            _rz(-side * arm["wrist_pitch"]) @ _rx(arm["wrist_yaw"])
        )

    # Legs (side = +1 for Left, -1 for Right)
    for side, prefix, key in ((1.0, "Left", "left_leg"), (-1.0, "Right", "right_leg")):
        leg = p[key]
        joint_deltas[SOMA_JOINT_INDEX[f"{prefix}Leg"]] = (
            _rx(-leg["hip_pitch"])
            @ _rz(side * leg["hip_abduct"])
            @ _ry(side * leg["hip_twist"])
        )
        joint_deltas[SOMA_JOINT_INDEX[f"{prefix}Shin"]] = _rx(leg["knee_bend"])
        joint_deltas[SOMA_JOINT_INDEX[f"{prefix}Foot"]] = (
            _rx(-leg["ankle_pitch"]) @ _rz(-side * leg["ankle_roll"])
        )
        joint_deltas[SOMA_JOINT_INDEX[f"{prefix}ToeBase"]] = _rx(-leg["toe_bend"])

    # Propagate deltas down the 30-joint hierarchy and apply to neutral arms-down basis
    accum_deltas = np.empty((SOMA_NUM_JOINTS, 3, 3), dtype=np.float32)
    global_rots = np.empty((SOMA_NUM_JOINTS, 3, 3), dtype=np.float32)
    accum_deltas[0] = joint_deltas[0]
    global_rots[0] = accum_deltas[0] @ NEUTRAL_ARMS_DOWN_ROTATIONS[0]

    for j in range(1, SOMA_NUM_JOINTS):
        parent = SOMA_PARENT_INDICES[j]
        accum_deltas[j] = accum_deltas[parent] @ joint_deltas[j]
        global_rots[j] = accum_deltas[j] @ NEUTRAL_ARMS_DOWN_ROTATIONS[j]

    # Root XZ placement (offsets applied in base_facing_yaw frame)
    rad = math.radians(base_facing_yaw_deg)
    fwd_vec = np.array([math.sin(rad), 0.0, math.cos(rad)], dtype=np.float32)
    left_vec = np.array([math.cos(rad), 0.0, -math.sin(rad)], dtype=np.float32)
    root_xz = (
        np.array([base_root_xz[0], 0.0, base_root_xz[1]], dtype=np.float32)
        + p["root"]["offset_forward"] * fwd_vec
        + p["root"]["offset_left"] * left_vec
    )

    # Root height: auto-ground places lowest foot sole cleanly at y = 0.0
    if p["root"]["hips_height"] == "auto":
        tentative_root = np.array([root_xz[0], SOMA_DEFAULT_HIP_HEIGHT, root_xz[2]], dtype=np.float32)
        wpos = fk_soma_world_positions(tentative_root, global_rots, SOMA_LOCAL_OFFSETS)
        foot_clearances = [
            float(wpos[SOMA_JOINT_INDEX["LeftFoot"], 1]) - _FOOT_ANKLE_HEIGHT,
            float(wpos[SOMA_JOINT_INDEX["RightFoot"], 1]) - _FOOT_ANKLE_HEIGHT,
            float(wpos[SOMA_JOINT_INDEX["LeftToeBase"], 1]) - _TOE_HEIGHT,
            float(wpos[SOMA_JOINT_INDEX["RightToeBase"], 1]) - _TOE_HEIGHT,
        ]
        min_y = min(foot_clearances)
        root_y = max(0.15, SOMA_DEFAULT_HIP_HEIGHT - min_y)
    else:
        root_y = float(p["root"]["hips_height"])

    root_pos = np.array([root_xz[0], root_y, root_xz[2]], dtype=np.float32)
    return SomaPose(root_pos=root_pos, global_rot_mats=global_rots)


def _decompose_ry_rz_rx(R: np.ndarray) -> tuple[float, float, float]:
    """Decompose R = R_y(yaw) @ R_z(roll) @ R_x(pitch) into degrees (yaw, roll, pitch)."""
    # R[1, 0] = sin(roll) * cos(pitch)? Wait:
    # Let's compute exact R_y(a) @ R_z(b) @ R_x(c):
    # row 1 (y): [ sin(b),  cos(b)*cos(c),  -cos(b)*sin(c) ]
    # col 0 (x): [ cos(a)*cos(b),  sin(b),  -sin(a)*cos(b) ]
    sin_b = float(np.clip(R[1, 0], -1.0, 1.0))
    b = math.asin(sin_b)
    if abs(math.cos(b)) > 1e-4:
        a = math.atan2(-float(R[2, 0]), float(R[0, 0]))
        c = math.atan2(-float(R[1, 2]), float(R[1, 1]))
    else:
        a = math.atan2(float(R[0, 2]), float(R[2, 2]))
        c = 0.0
    return math.degrees(a), math.degrees(b), math.degrees(c)


def _decompose_rx_rz_ry(R: np.ndarray) -> tuple[float, float, float]:
    """Decompose R = R_x(a) @ R_z(b) @ R_y(c) into degrees (a, b, c)."""
    # R_x(a) @ R_z(b) @ R_y(c):
    # row 0: [ cos(b)*cos(c),  -sin(b),  cos(b)*sin(c) ]
    # col 1: [ -sin(b),  cos(a)*cos(b),  sin(a)*cos(b) ]
    sin_b = float(np.clip(-R[0, 1], -1.0, 1.0))
    b = math.asin(sin_b)
    if abs(math.cos(b)) > 1e-4:
        a = math.atan2(float(R[2, 1]), float(R[1, 1]))
        c = math.atan2(float(R[0, 2]), float(R[0, 0]))
    else:
        a = math.atan2(-float(R[1, 2]), float(R[2, 2]))
        c = 0.0
    return math.degrees(a), math.degrees(b), math.degrees(c)


def soma_pose_to_anatomical(pose: SomaPose) -> dict[str, Any]:
    """Reverse-extract an approximate anatomical JSON dict from any SomaPose (for LLM refinement)."""
    accum = np.einsum("jab,jcb->jac", pose.global_rot_mats, NEUTRAL_ARMS_DOWN_ROTATIONS)
    rel = [np.eye(3, dtype=np.float32) for _ in range(SOMA_NUM_JOINTS)]
    rel[0] = accum[0]
    for j in range(1, SOMA_NUM_JOINTS):
        p = SOMA_PARENT_INDICES[j]
        rel[j] = accum[p].T @ accum[j]

    out = default_anatomical_pose()
    hips_yaw, hips_roll, hips_pitch = _decompose_ry_rz_rx(rel[0])
    out["root"]["offset_forward"] = round(float(pose.root_pos[2]), 3)
    out["root"]["offset_left"] = round(float(pose.root_pos[0]), 3)
    out["root"]["facing_yaw"] = round(hips_yaw, 1)
    out["root"]["hips_height"] = round(float(pose.root_pos[1]), 3)
    out["pelvis"]["pitch"] = round(hips_pitch, 1)
    out["pelvis"]["roll"] = round(hips_roll, 1)
    out["pelvis"]["yaw"] = 0.0

    # Sum spine chain
    sp_net = rel[SOMA_JOINT_INDEX["Spine1"]] @ rel[SOMA_JOINT_INDEX["Spine2"]] @ rel[SOMA_JOINT_INDEX["Chest"]]
    sy, sr, sp = _decompose_ry_rz_rx(sp_net)
    out["spine"] = {"pitch": round(sp, 1), "roll": round(-sr, 1), "yaw": round(sy, 1)}

    # Sum neck+head chain
    nh_net = rel[SOMA_JOINT_INDEX["Neck1"]] @ rel[SOMA_JOINT_INDEX["Neck2"]] @ rel[SOMA_JOINT_INDEX["Head"]]
    ny, nr, np_ = _decompose_ry_rz_rx(nh_net)
    out["neck_head"] = {"pitch": round(np_, 1), "roll": round(-nr, 1), "yaw": round(ny, 1)}

    for side, prefix, key in ((1.0, "Left", "left_arm"), (-1.0, "Right", "right_arm")):
        _, cl_z, cl_y = _decompose_rx_rz_ry(rel[SOMA_JOINT_INDEX[f"{prefix}Shoulder"]])
        sh_x, sh_z, sh_y = _decompose_rx_rz_ry(rel[SOMA_JOINT_INDEX[f"{prefix}Arm"]])
        el_x, _, el_y = _decompose_rx_rz_ry(rel[SOMA_JOINT_INDEX[f"{prefix}ForeArm"]])
        wr_x, wr_z, _ = _decompose_rx_rz_ry(rel[SOMA_JOINT_INDEX[f"{prefix}Hand"]])
        out[key] = {
            "clavicle_raise": round(side * cl_z, 1),
            "clavicle_forward": round(-side * cl_y, 1),
            "shoulder_pitch": round(-sh_x, 1),
            "shoulder_abduct": round(side * sh_z, 1),
            "shoulder_twist": round(side * sh_y, 1),
            "elbow_bend": round(-el_x, 1),
            "forearm_twist": round(side * el_y, 1),
            "wrist_pitch": round(-side * wr_z, 1),
            "wrist_yaw": round(wr_x, 1),
        }

    for side, prefix, key in ((1.0, "Left", "left_leg"), (-1.0, "Right", "right_leg")):
        hp_x, hp_z, hp_y = _decompose_rx_rz_ry(rel[SOMA_JOINT_INDEX[f"{prefix}Leg"]])
        kn_x, _, _ = _decompose_rx_rz_ry(rel[SOMA_JOINT_INDEX[f"{prefix}Shin"]])
        an_x, an_z, _ = _decompose_rx_rz_ry(rel[SOMA_JOINT_INDEX[f"{prefix}Foot"]])
        to_x, _, _ = _decompose_rx_rz_ry(rel[SOMA_JOINT_INDEX[f"{prefix}ToeBase"]])
        out[key] = {
            "hip_pitch": round(-hp_x, 1),
            "hip_abduct": round(side * hp_z, 1),
            "hip_twist": round(side * hp_y, 1),
            "knee_bend": round(kn_x, 1),
            "ankle_pitch": round(-an_x, 1),
            "ankle_roll": round(-side * an_z, 1),
            "toe_bend": round(-to_x, 1),
        }

    return out


# Built-in offline anatomical pose library (works with zero LLM!)
OFFLINE_POSE_PRESETS: dict[str, tuple[str, dict[str, Any]]] = {
    "NEUTRAL_STAND": (
        "Relaxed Stand",
        {
            "root": {"offset_forward": 0.0, "offset_left": 0.0, "facing_yaw": 0.0, "hips_height": "auto"},
            "pelvis": {"pitch": 2.0, "roll": 3.0, "yaw": -4.0},
            "spine": {"pitch": 2.0, "roll": -2.0, "yaw": 4.0},
            "neck_head": {"pitch": -2.0, "roll": 0.0, "yaw": 0.0},
            "left_arm": {"shoulder_pitch": 4.0, "shoulder_abduct": 8.0, "elbow_bend": 12.0},
            "right_arm": {"shoulder_pitch": 2.0, "shoulder_abduct": 10.0, "elbow_bend": 15.0},
            "left_leg": {"hip_pitch": 4.0, "hip_abduct": 6.0, "hip_twist": 6.0, "knee_bend": 6.0, "ankle_pitch": 0.0},
            "right_leg": {"hip_pitch": -2.0, "hip_abduct": 7.0, "hip_twist": 8.0, "knee_bend": 4.0, "ankle_pitch": 4.0},
        },
    ),
    "ATHLETIC_READY": (
        "Athletic Ready",
        {
            "root": {"offset_forward": 0.0, "offset_left": 0.0, "facing_yaw": 0.0, "hips_height": "auto"},
            "pelvis": {"pitch": 12.0, "roll": 0.0, "yaw": -10.0},
            "spine": {"pitch": 14.0, "roll": 0.0, "yaw": 12.0},
            "neck_head": {"pitch": -18.0, "roll": 0.0, "yaw": -4.0},
            "left_arm": {"clavicle_raise": 4.0, "clavicle_forward": 8.0, "shoulder_pitch": 42.0, "shoulder_abduct": 22.0, "shoulder_twist": -15.0, "elbow_bend": 85.0},
            "right_arm": {"clavicle_raise": 4.0, "clavicle_forward": 6.0, "shoulder_pitch": 28.0, "shoulder_abduct": 20.0, "shoulder_twist": -12.0, "elbow_bend": 95.0},
            "left_leg": {"hip_pitch": 34.0, "hip_abduct": 12.0, "hip_twist": 10.0, "knee_bend": 48.0, "ankle_pitch": 14.0},
            "right_leg": {"hip_pitch": -14.0, "hip_abduct": 14.0, "hip_twist": 18.0, "knee_bend": 36.0, "ankle_pitch": 22.0, "toe_bend": 12.0},
        },
    ),
    "LOW_CROUCH": (
        "Low Stealth Crouch",
        {
            "root": {"offset_forward": 0.0, "offset_left": 0.0, "facing_yaw": 0.0, "hips_height": "auto"},
            "pelvis": {"pitch": 22.0, "roll": 0.0, "yaw": 0.0},
            "spine": {"pitch": 24.0, "roll": 0.0, "yaw": 0.0},
            "neck_head": {"pitch": -34.0, "roll": 0.0, "yaw": 0.0},
            "left_arm": {"clavicle_forward": 10.0, "shoulder_pitch": 38.0, "shoulder_abduct": 25.0, "elbow_bend": 75.0},
            "right_arm": {"clavicle_forward": 10.0, "shoulder_pitch": 32.0, "shoulder_abduct": 28.0, "elbow_bend": 80.0},
            "left_leg": {"hip_pitch": 78.0, "hip_abduct": 16.0, "hip_twist": 14.0, "knee_bend": 112.0, "ankle_pitch": 18.0},
            "right_leg": {"hip_pitch": 58.0, "hip_abduct": 16.0, "hip_twist": 16.0, "knee_bend": 115.0, "ankle_pitch": 25.0, "toe_bend": 25.0},
        },
    ),
    "GUARD_STANCE": (
        "Martial Arts Guard",
        {
            "root": {"offset_forward": 0.0, "offset_left": 0.0, "facing_yaw": 0.0, "hips_height": "auto"},
            "pelvis": {"pitch": 8.0, "roll": 0.0, "yaw": -28.0},
            "spine": {"pitch": 10.0, "roll": 0.0, "yaw": 22.0},
            "neck_head": {"pitch": -10.0, "roll": 0.0, "yaw": 8.0},
            "left_arm": {"clavicle_raise": 8.0, "clavicle_forward": 14.0, "shoulder_pitch": 62.0, "shoulder_abduct": 18.0, "shoulder_twist": -25.0, "elbow_bend": 105.0},
            "right_arm": {"clavicle_raise": 8.0, "clavicle_forward": 10.0, "shoulder_pitch": 45.0, "shoulder_abduct": 20.0, "shoulder_twist": -30.0, "elbow_bend": 120.0},
            "left_leg": {"hip_pitch": 36.0, "hip_abduct": 10.0, "hip_twist": 15.0, "knee_bend": 42.0, "ankle_pitch": 6.0},
            "right_leg": {"hip_pitch": -18.0, "hip_abduct": 18.0, "hip_twist": 30.0, "knee_bend": 30.0, "ankle_pitch": 15.0, "toe_bend": 10.0},
        },
    ),
    "WAVE_GREETING": (
        "Friendly Wave",
        {
            "root": {"offset_forward": 0.0, "offset_left": 0.0, "facing_yaw": 0.0, "hips_height": "auto"},
            "pelvis": {"pitch": 0.0, "roll": -4.0, "yaw": 6.0},
            "spine": {"pitch": -3.0, "roll": 5.0, "yaw": -6.0},
            "neck_head": {"pitch": -4.0, "roll": 8.0, "yaw": 4.0},
            "left_arm": {"shoulder_pitch": 4.0, "shoulder_abduct": 12.0, "elbow_bend": 18.0},
            "right_arm": {"clavicle_raise": 18.0, "shoulder_pitch": 25.0, "shoulder_abduct": 115.0, "shoulder_twist": 55.0, "elbow_bend": 82.0, "forearm_twist": 20.0},
            "left_leg": {"hip_pitch": 4.0, "hip_abduct": 8.0, "hip_twist": 8.0, "knee_bend": 6.0},
            "right_leg": {"hip_pitch": -4.0, "hip_abduct": 8.0, "hip_twist": 10.0, "knee_bend": 4.0, "ankle_pitch": 4.0},
        },
    ),
    "HERO_JUMP": (
        "Airborne Jump",
        {
            "root": {"offset_forward": 0.0, "offset_left": 0.0, "facing_yaw": 0.0, "hips_height": 1.38},
            "pelvis": {"pitch": 10.0, "roll": 0.0, "yaw": 0.0},
            "spine": {"pitch": 12.0, "roll": 0.0, "yaw": 0.0},
            "neck_head": {"pitch": -15.0, "roll": 0.0, "yaw": 0.0},
            "left_arm": {"clavicle_raise": 18.0, "shoulder_pitch": 135.0, "shoulder_abduct": 28.0, "elbow_bend": 35.0},
            "right_arm": {"clavicle_raise": 18.0, "shoulder_pitch": 125.0, "shoulder_abduct": 32.0, "elbow_bend": 40.0},
            "left_leg": {"hip_pitch": 62.0, "hip_abduct": 10.0, "knee_bend": 95.0, "ankle_pitch": -35.0},
            "right_leg": {"hip_pitch": 25.0, "hip_abduct": 10.0, "knee_bend": 70.0, "ankle_pitch": -38.0},
        },
    ),
    "SIT_CHAIR": (
        "Seated Pose",
        {
            "root": {"offset_forward": 0.0, "offset_left": 0.0, "facing_yaw": 0.0, "hips_height": "auto"},
            "pelvis": {"pitch": 6.0, "roll": 0.0, "yaw": 0.0},
            "spine": {"pitch": 6.0, "roll": 0.0, "yaw": 0.0},
            "neck_head": {"pitch": -6.0, "roll": 0.0, "yaw": 0.0},
            "left_arm": {"shoulder_pitch": 24.0, "shoulder_abduct": 10.0, "elbow_bend": 68.0},
            "right_arm": {"shoulder_pitch": 24.0, "shoulder_abduct": 10.0, "elbow_bend": 68.0},
            "left_leg": {"hip_pitch": 88.0, "hip_abduct": 10.0, "knee_bend": 92.0, "ankle_pitch": 2.0},
            "right_leg": {"hip_pitch": 88.0, "hip_abduct": 10.0, "knee_bend": 92.0, "ankle_pitch": 2.0},
        },
    ),
}
