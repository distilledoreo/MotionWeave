"""Lightweight local 3D Image-to-Pose engine using MediaPipe BlazePose 3D ONNX (~5.6 MB, ~10-20 ms on CPU).

Uses only onnxruntime + numpy (and Blender's built-in image loader inside Blender) —
no PyTorch, no OpenCV, no external servers, no API keys required.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from .inference import SomaPose
from .model_manager import ensure_deps_on_sys_path
from .soma_constants import (
    SOMA_DEFAULT_HIP_HEIGHT,
    SOMA_JOINT_INDEX,
    SOMA_LOCAL_OFFSETS,
    SOMA_NUM_JOINTS,
    SOMA_PARENT_INDICES,
    SOMA_TPOSE_GLOBAL_ROTATIONS,
)
from .soma_math import fk_soma_world_positions, mat_to_quat_wxyz, normalize, quat_slerp, quat_wxyz_to_mat

# MediaPipe 33-landmark indices
MP_NOSE = 0
MP_LEFT_EAR = 7
MP_RIGHT_EAR = 8
MP_LEFT_SHOULDER = 11
MP_RIGHT_SHOULDER = 12
MP_LEFT_ELBOW = 13
MP_RIGHT_ELBOW = 14
MP_LEFT_WRIST = 15
MP_RIGHT_WRIST = 16
MP_LEFT_PINKY = 17
MP_RIGHT_PINKY = 18
MP_LEFT_INDEX = 19
MP_RIGHT_INDEX = 20
MP_LEFT_HIP = 23
MP_RIGHT_HIP = 24
MP_LEFT_KNEE = 25
MP_RIGHT_KNEE = 26
MP_LEFT_ANKLE = 27
MP_RIGHT_ANKLE = 28
MP_LEFT_HEEL = 29
MP_RIGHT_HEEL = 30
MP_LEFT_TOE = 31
MP_RIGHT_TOE = 32

_FOOT_ANKLE_HEIGHT = 0.0747
_TOE_HEIGHT = 0.0241


def resize_rgb_bilinear(img_rgb: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Pure-NumPy bilinear resize for float32 RGB image (H, W, 3) in [0, 1]."""
    h, w, _ = img_rgb.shape
    if h == new_h and w == new_w:
        return img_rgb.astype(np.float32, copy=False)
    y = np.linspace(0.0, h - 1.0, new_h, dtype=np.float32)
    x = np.linspace(0.0, w - 1.0, new_w, dtype=np.float32)
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]
    top = img_rgb[y0[:, None], x0[None, :]] * (1.0 - wx) + img_rgb[y0[:, None], x1[None, :]] * wx
    bot = img_rgb[y1[:, None], x0[None, :]] * (1.0 - wx) + img_rgb[y1[:, None], x1[None, :]] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def letterbox_square_256(img_rgb: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Aspect-preserving resize + black pad to (256, 256, 3) float32 in [0, 1].

    Returns:
        (img_256, scale, pad_x, pad_y)
    """
    h, w, _ = img_rgb.shape
    scale = 256.0 / float(max(h, w, 1))
    nh = max(1, min(256, int(round(h * scale))))
    nw = max(1, min(256, int(round(w * scale))))
    resized = resize_rgb_bilinear(img_rgb, nh, nw)
    canvas = np.zeros((256, 256, 3), dtype=np.float32)
    pad_y = (256 - nh) // 2
    pad_x = (256 - nw) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def load_image_rgb_float(filepath: str | Path, max_side: int = 1024) -> np.ndarray:
    """Load an image file as float32 RGB (H, W, 3) in [0, 1] using Blender's native image loader."""
    path = Path(filepath).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Reference image not found: {path}")

    try:
        import bpy

        img = bpy.data.images.load(str(path), check_existing=False)
        try:
            w, h = int(img.size[0]), int(img.size[1])
            if w <= 0 or h <= 0:
                raise RuntimeError(f"Could not decode image dimensions for {path}")
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                w = max(1, int(round(w * scale)))
                h = max(1, int(round(h * scale)))
                img.scale(w, h)
            buf = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(buf)
            rgba = buf.reshape(h, w, 4)
            # Flip vertically from Blender's bottom-up storage to top-down RGB
            rgb = np.ascontiguousarray(rgba[::-1, :, :3], dtype=np.float32)
            return np.clip(rgb, 0.0, 1.0)
        finally:
            bpy.data.images.remove(img)
    except ImportError:
        from PIL import Image

        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BILINEAR)
            return np.asarray(im, dtype=np.float32) / 255.0


def _rot_between(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """3x3 shortest-arc rotation matrix rotating unit vector v_from onto v_to."""
    a = normalize(v_from.astype(np.float64))
    b = normalize(v_to.astype(np.float64))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.99995:
        return np.eye(3, dtype=np.float32)
    if dot < -0.99995:
        # Pick any orthogonal axis for 180-degree flip
        orth = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = normalize(np.cross(a, orth))
        x, y, z = axis
        return (2.0 * np.outer(axis, axis) - np.eye(3)).astype(np.float32)
    axis = np.cross(a, b)
    s = float(np.linalg.norm(axis))
    if s < 1e-7:
        return np.eye(3, dtype=np.float32)
    axis /= s
    angle = math.acos(dot)
    c = math.cos(angle)
    sn = math.sin(angle)
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return (np.eye(3) + sn * K + (1.0 - c) * (K @ K)).astype(np.float32)


def _axis_angle_mat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    if abs(angle_rad) < 1e-6:
        return np.eye(3, dtype=np.float32)
    ax = normalize(axis.astype(np.float64))
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    x, y, z = ax
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return (np.eye(3) + s * K + (1.0 - c) * (K @ K)).astype(np.float32)


def _slerp_mat3(R0: np.ndarray, R1: np.ndarray, t: float) -> np.ndarray:
    q0 = mat_to_quat_wxyz(R0)
    q1 = mat_to_quat_wxyz(R1)
    return quat_wxyz_to_mat(quat_slerp(q0, q1, float(t)))


def _make_frame_left_up(left_raw: np.ndarray, up_raw: np.ndarray) -> np.ndarray:
    """Build right-handed SOMA-aligned frame with columns [Left (+X), Up (+Y), Forward (+Z)]."""
    up = normalize(up_raw.astype(np.float64))
    fwd = np.cross(left_raw.astype(np.float64), up)
    if float(np.linalg.norm(fwd)) < 1e-5:
        return np.eye(3, dtype=np.float32)
    fwd = normalize(fwd)
    left = normalize(np.cross(up, fwd))
    return np.stack([left, up, fwd], axis=-1).astype(np.float32)


def _make_frame_left_fwd(left_raw: np.ndarray, fwd_raw: np.ndarray) -> np.ndarray:
    """Build right-handed SOMA-aligned frame with columns [Left (+X), Up (+Y), Forward (+Z)]."""
    fwd = normalize(fwd_raw.astype(np.float64))
    up = np.cross(fwd, left_raw.astype(np.float64))
    if float(np.linalg.norm(up)) < 1e-5:
        return np.eye(3, dtype=np.float32)
    up = normalize(up)
    left = normalize(np.cross(up, fwd))
    return np.stack([left, up, fwd], axis=-1).astype(np.float32)


def _solve_limb_bone(
    parent_delta: np.ndarray,
    tpose_dir: np.ndarray,
    obs_dir: np.ndarray,
    child_obs_dir: np.ndarray | None = None,
    tpose_hinge_axis: np.ndarray | None = None,
) -> np.ndarray:
    """Compute world-space delta rotation (relative to SOMA T-pose) for a limb bone.

    1. Applies minimum-twist swing from parent_delta @ tpose_dir onto obs_dir.
    2. When child_obs_dir & tpose_hinge_axis are supplied and the joint is bent (>15 deg),
       smoothly aligns the bone's hinge axis with the observed 3D bend plane normal.
    """
    obs_u = normalize(obs_dir)
    base_dir = parent_delta @ tpose_dir
    R_bone = _rot_between(base_dir, obs_u) @ parent_delta

    if child_obs_dir is not None and tpose_hinge_axis is not None:
        child_u = normalize(child_obs_dir)
        bend_normal = np.cross(obs_u, child_u)
        sin_bend = float(np.linalg.norm(bend_normal))
        # Blend in twist alignment smoothly between ~12 deg and ~35 deg of bend
        weight = max(0.0, min(1.0, (sin_bend - 0.20) / 0.35))
        if weight > 0.01:
            target_hinge = bend_normal / sin_bend
            cur_hinge = R_bone @ tpose_hinge_axis
            # Project both onto plane perpendicular to obs_u
            cur_p = cur_hinge - float(np.dot(cur_hinge, obs_u)) * obs_u
            tgt_p = target_hinge - float(np.dot(target_hinge, obs_u)) * obs_u
            n1 = float(np.linalg.norm(cur_p))
            n2 = float(np.linalg.norm(tgt_p))
            if n1 > 1e-5 and n2 > 1e-5:
                cur_p /= n1
                tgt_p /= n2
                cos_a = float(np.clip(np.dot(cur_p, tgt_p), -1.0, 1.0))
                sin_a = float(np.dot(obs_u, np.cross(cur_p, tgt_p)))
                twist_angle = math.atan2(sin_a, cos_a)
                # Clamp extreme twist snaps to +/- 75 deg for anatomical stability
                twist_angle = max(-math.radians(75.0), min(math.radians(75.0), twist_angle))
                R_bone = _axis_angle_mat(obs_u, twist_angle * weight) @ R_bone

    return R_bone.astype(np.float32)


def landmarks_3d_to_soma_pose(
    world_landmarks_mp: np.ndarray,
    visibilities: np.ndarray | None = None,
    base_root_xz: tuple[float, float] = (0.0, 0.0),
    base_facing_yaw_deg: float = 0.0,
    mirror_lr: bool = False,
) -> SomaPose:
    """Convert MediaPipe 33x3 3D world landmarks into a canonical SOMA SomaPose (Y-up meters).

    MediaPipe world coordinates (X=image right, Y=down, Z=away from camera) map via a proper
    180-deg X rotation (x, -y, -z) directly to SOMA Y-up (+X=character left, +Y=up, +Z=forward).
    """
    lm = np.asarray(world_landmarks_mp[:33], dtype=np.float32)
    pts = np.stack([lm[:, 0], -lm[:, 1], -lm[:, 2]], axis=-1)

    if mirror_lr:
        # Mirror across YZ plane and swap left/right landmark pairs
        pts[:, 0] = -pts[:, 0]
        swap_pairs = (
            (MP_LEFT_EAR, MP_RIGHT_EAR),
            (MP_LEFT_SHOULDER, MP_RIGHT_SHOULDER),
            (MP_LEFT_ELBOW, MP_RIGHT_ELBOW),
            (MP_LEFT_WRIST, MP_RIGHT_WRIST),
            (MP_LEFT_PINKY, MP_RIGHT_PINKY),
            (MP_LEFT_INDEX, MP_RIGHT_INDEX),
            (MP_LEFT_HIP, MP_RIGHT_HIP),
            (MP_LEFT_KNEE, MP_RIGHT_KNEE),
            (MP_LEFT_ANKLE, MP_RIGHT_ANKLE),
            (MP_LEFT_HEEL, MP_RIGHT_HEEL),
            (MP_LEFT_TOE, MP_RIGHT_TOE),
        )
        for a, b in swap_pairs:
            pts[[a, b]] = pts[[b, a]]
            if visibilities is not None:
                visibilities[[a, b]] = visibilities[[b, a]]

    vis = np.ones(33, dtype=np.float32) if visibilities is None else np.asarray(visibilities[:33], dtype=np.float32)

    mid_hip = 0.5 * (pts[MP_LEFT_HIP] + pts[MP_RIGHT_HIP])
    mid_sh = 0.5 * (pts[MP_LEFT_SHOULDER] + pts[MP_RIGHT_SHOULDER])
    spine_up = mid_sh - mid_hip

    # 1. Hips & Spine/Chest frames
    R_hips = _make_frame_left_up(pts[MP_LEFT_HIP] - pts[MP_RIGHT_HIP], spine_up)
    R_chest = _make_frame_left_up(pts[MP_LEFT_SHOULDER] - pts[MP_RIGHT_SHOULDER], spine_up)

    # Apply optional base facing yaw around Y
    if abs(base_facing_yaw_deg) > 1e-4:
        R_base = _axis_angle_mat(np.array([0.0, 1.0, 0.0]), math.radians(base_facing_yaw_deg))
        pts = np.einsum("ab,nb->na", R_base, pts)
        R_hips = R_base @ R_hips
        R_chest = R_base @ R_chest

    deltas = [np.eye(3, dtype=np.float32) for _ in range(SOMA_NUM_JOINTS)]
    deltas[SOMA_JOINT_INDEX["Hips"]] = R_hips
    deltas[SOMA_JOINT_INDEX["Spine1"]] = _slerp_mat3(R_hips, R_chest, 0.33)
    deltas[SOMA_JOINT_INDEX["Spine2"]] = _slerp_mat3(R_hips, R_chest, 0.66)
    deltas[SOMA_JOINT_INDEX["Chest"]] = R_chest

    # 2. Neck & Head
    mid_ear = 0.5 * (pts[MP_LEFT_EAR] + pts[MP_RIGHT_EAR])
    ear_left = pts[MP_LEFT_EAR] - pts[MP_RIGHT_EAR]
    nose_fwd = pts[MP_NOSE] - mid_ear
    if float(np.linalg.norm(ear_left)) > 0.03 and float(np.linalg.norm(nose_fwd)) > 0.02:
        R_head = _make_frame_left_fwd(ear_left, nose_fwd)
    else:
        R_head = R_chest
    deltas[SOMA_JOINT_INDEX["Neck1"]] = _slerp_mat3(R_chest, R_head, 0.33)
    deltas[SOMA_JOINT_INDEX["Neck2"]] = _slerp_mat3(R_chest, R_head, 0.66)
    for jn in ("Head", "Jaw", "LeftEye", "RightEye"):
        deltas[SOMA_JOINT_INDEX[jn]] = R_head

    # 3. Left & Right Arms (T-pose arm vectors are +X for Left, -X for Right)
    # In T-pose, elbow flexes forearm forward (+Z): cross((+1,0,0), (0,0,+1)) = (0,-1,0) for Left;
    # cross((-1,0,0), (0,0,+1)) = (0,+1,0) for Right!
    for prefix, tpose_dir, hinge_ax, sh_i, el_i, wr_i, idx_i, pnk_i in (
        ("Left", np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]),
         MP_LEFT_SHOULDER, MP_LEFT_ELBOW, MP_LEFT_WRIST, MP_LEFT_INDEX, MP_LEFT_PINKY),
        ("Right", np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
         MP_RIGHT_SHOULDER, MP_RIGHT_ELBOW, MP_RIGHT_WRIST, MP_RIGHT_INDEX, MP_RIGHT_PINKY),
    ):
        v_upper = pts[el_i] - pts[sh_i]
        v_lower = pts[wr_i] - pts[el_i]
        # Subtle clavicle follow-through (20% towards upper arm direction)
        R_arm_full = _solve_limb_bone(R_chest, tpose_dir, v_upper, v_lower, hinge_ax)
        R_clav = _slerp_mat3(R_chest, R_arm_full, 0.20)
        R_arm = _solve_limb_bone(R_clav, tpose_dir, v_upper, v_lower, hinge_ax)
        R_forearm = _solve_limb_bone(R_arm, tpose_dir, v_lower)

        mid_hand = 0.5 * (pts[idx_i] + pts[pnk_i])
        v_hand = mid_hand - pts[wr_i]
        if float(np.linalg.norm(v_hand)) > 0.03 and vis[idx_i] > 0.25:
            R_hand = _solve_limb_bone(R_forearm, tpose_dir, v_hand)
        else:
            R_hand = R_forearm

        deltas[SOMA_JOINT_INDEX[f"{prefix}Shoulder"]] = R_clav
        deltas[SOMA_JOINT_INDEX[f"{prefix}Arm"]] = R_arm
        deltas[SOMA_JOINT_INDEX[f"{prefix}ForeArm"]] = R_forearm
        for jn in (f"{prefix}Hand", f"{prefix}HandThumbEnd", f"{prefix}HandMiddleEnd"):
            deltas[SOMA_JOINT_INDEX[jn]] = R_hand

    # 4. Left & Right Legs (T-pose leg vectors point -Y; knee bends backward toward -Z:
    # cross((0,-1,0), (0,0,-1)) = (+1, 0, 0) for BOTH left and right knees!)
    tpose_leg_dir = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    tpose_knee_hinge = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    tpose_foot_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    for prefix, hip_i, knee_i, ank_i, heel_i, toe_i in (
        ("Left", MP_LEFT_HIP, MP_LEFT_KNEE, MP_LEFT_ANKLE, MP_LEFT_HEEL, MP_LEFT_TOE),
        ("Right", MP_RIGHT_HIP, MP_RIGHT_KNEE, MP_RIGHT_ANKLE, MP_RIGHT_HEEL, MP_RIGHT_TOE),
    ):
        v_thigh = pts[knee_i] - pts[hip_i]
        v_shin = pts[ank_i] - pts[knee_i]
        R_thigh = _solve_limb_bone(R_hips, tpose_leg_dir, v_thigh, v_shin, tpose_knee_hinge)
        R_shin = _solve_limb_bone(R_thigh, tpose_leg_dir, v_shin)

        v_foot = pts[toe_i] - pts[heel_i]
        if float(np.linalg.norm(v_foot)) > 0.04 and vis[toe_i] > 0.25:
            R_foot = _solve_limb_bone(R_shin, tpose_foot_dir, v_foot)
        else:
            R_foot = R_shin

        deltas[SOMA_JOINT_INDEX[f"{prefix}Leg"]] = R_thigh
        deltas[SOMA_JOINT_INDEX[f"{prefix}Shin"]] = R_shin
        deltas[SOMA_JOINT_INDEX[f"{prefix}Foot"]] = R_foot
        deltas[SOMA_JOINT_INDEX[f"{prefix}ToeBase"]] = R_foot

    # Convert T-pose world deltas into SOMA global rotation matrices
    global_rots = np.empty((SOMA_NUM_JOINTS, 3, 3), dtype=np.float32)
    for j in range(SOMA_NUM_JOINTS):
        global_rots[j] = deltas[j] @ SOMA_TPOSE_GLOBAL_ROTATIONS[j]

    # Auto-ground SOMA hips height so the lowest foot rests at y = 0.0
    tentative_root = np.array([base_root_xz[0], SOMA_DEFAULT_HIP_HEIGHT, base_root_xz[1]], dtype=np.float32)
    wpos = fk_soma_world_positions(tentative_root, global_rots, SOMA_LOCAL_OFFSETS)
    min_y = min(
        float(wpos[SOMA_JOINT_INDEX["LeftFoot"], 1]) - _FOOT_ANKLE_HEIGHT,
        float(wpos[SOMA_JOINT_INDEX["RightFoot"], 1]) - _FOOT_ANKLE_HEIGHT,
        float(wpos[SOMA_JOINT_INDEX["LeftToeBase"], 1]) - _TOE_HEIGHT,
        float(wpos[SOMA_JOINT_INDEX["RightToeBase"], 1]) - _TOE_HEIGHT,
    )
    root_y = max(0.15, SOMA_DEFAULT_HIP_HEIGHT - min_y)
    root_pos = np.array([base_root_xz[0], root_y, base_root_xz[1]], dtype=np.float32)
    return SomaPose(root_pos=root_pos, global_rot_mats=global_rots)


class BlazePose3DSession:
    """Cached ONNX Runtime inference session for MediaPipe BlazePose 3D (~5.6 MB)."""

    def __init__(self) -> None:
        self._session = None
        self._model_path: str = ""
        self._provider_mode: str = ""
        self._num_threads: int = 0

    def is_loaded(self) -> bool:
        return self._session is not None

    def unload(self) -> None:
        self._session = None
        self._model_path = ""

    def ensure_loaded(
        self,
        model_path: str | Path,
        provider_mode: str = "CPU",
        num_threads: int = 0,
        custom_cache_dir: str = "",
    ):
        ensure_deps_on_sys_path(custom_cache_dir)
        import onnxruntime as ort

        mstr = str(Path(model_path).expanduser().resolve())
        if (
            self._session is not None
            and self._model_path == mstr
            and self._provider_mode == provider_mode
            and self._num_threads == num_threads
        ):
            return self._session

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads > 0:
            sess_opts.intra_op_num_threads = num_threads
        avail = ort.get_available_providers()
        providers = ["CPUExecutionProvider"]
        if provider_mode == "CUDA" and "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif provider_mode == "DML" and "DmlExecutionProvider" in avail:
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        elif provider_mode == "COREML" and "CoreMLExecutionProvider" in avail:
            providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]

        self._session = ort.InferenceSession(mstr, sess_options=sess_opts, providers=providers)
        self._model_path = mstr
        self._provider_mode = provider_mode
        self._num_threads = num_threads
        return self._session

    def _run_once(self, sess, img_256: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        outs = sess.run(None, {"input_1": img_256[None, :, :, :]})
        lm_2d = outs[0][0].reshape(39, 5)[:33]
        conf = float(outs[1][0, 0])
        world_3d = outs[4][0].reshape(39, 3)[:33]
        vis = 1.0 / (1.0 + np.exp(-np.clip(lm_2d[:, 3], -20.0, 20.0)))
        return lm_2d[:, :2], world_3d, vis.astype(np.float32), conf

    def estimate_pose(
        self,
        model_path: str | Path,
        image_rgb: np.ndarray,
        base_root_xz: tuple[float, float] = (0.0, 0.0),
        base_facing_yaw_deg: float = 0.0,
        mirror_lr: bool = False,
        auto_crop_refine: bool = True,
        provider_mode: str = "CPU",
        num_threads: int = 0,
        custom_cache_dir: str = "",
    ) -> tuple[SomaPose, dict[str, float]]:
        """Run BlazePose 3D (with optional 2nd-pass tight person crop) and return (SomaPose, stats)."""
        t0 = time.perf_counter()
        sess = self.ensure_loaded(model_path, provider_mode, num_threads, custom_cache_dir)

        # Pass 1: full letterboxed image
        img_256, scale, pad_x, pad_y = letterbox_square_256(image_rgb)
        lm_xy, world_3d, vis, conf = self._run_once(sess, img_256)
        passes = 1

        # Pass 2: if person occupies < 70% of the frame, crop tightly around detected person and refine!
        if auto_crop_refine and conf >= 0.35:
            valid_mask = vis > 0.35
            if int(np.sum(valid_mask)) >= 8:
                h_orig, w_orig, _ = image_rgb.shape
                orig_x = (lm_xy[valid_mask, 0] - pad_x) / max(scale, 1e-6)
                orig_y = (lm_xy[valid_mask, 1] - pad_y) / max(scale, 1e-6)
                x0, x1 = float(np.min(orig_x)), float(np.max(orig_x))
                y0, y1 = float(np.min(orig_y)), float(np.max(orig_y))
                bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
                if max(bw / max(w_orig, 1), bh / max(h_orig, 1)) < 0.70:
                    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    half = 0.68 * max(bw, bh)
                    cx0 = max(0, int(math.floor(cx - half)))
                    cy0 = max(0, int(math.floor(cy - half)))
                    cx1 = min(w_orig, int(math.ceil(cx + half)))
                    cy1 = min(h_orig, int(math.ceil(cy + half)))
                    if (cx1 - cx0) >= 32 and (cy1 - cy0) >= 32:
                        crop_256, _, _, _ = letterbox_square_256(image_rgb[cy0:cy1, cx0:cx1])
                        _, w3d_2, vis_2, conf_2 = self._run_once(sess, crop_256)
                        passes = 2
                        if conf_2 >= conf * 0.85:
                            world_3d, vis, conf = w3d_2, vis_2, conf_2

        if conf < 0.25:
            raise RuntimeError(
                f"No clear human pose detected in image (confidence={conf:.2f}). "
                "Try a clearer full-body or upper-body photo."
            )

        soma_pose = landmarks_3d_to_soma_pose(
            world_3d,
            visibilities=vis,
            base_root_xz=base_root_xz,
            base_facing_yaw_deg=base_facing_yaw_deg,
            mirror_lr=mirror_lr,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats = {"confidence": conf, "inference_ms": elapsed_ms, "passes": float(passes)}
        return soma_pose, stats


GLOBAL_BLAZEPOSE_SESSION = BlazePose3DSession()
