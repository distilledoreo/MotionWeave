"""Pure-NumPy math utilities for NVIDIA MotionBricks SOMA encoding, decoding, and blending."""

from __future__ import annotations

import math
import numpy as np

from .soma_constants import (
    SOMA_LOCAL_OFFSETS,
    SOMA_NUM_JOINTS,
    SOMA_PARENT_INDICES,
    SOMA_TPOSE_GLOBAL_ROTATIONS,
)

# Proper SO(3) rotation matrices between SOMA Y-up (+X left, +Y up, +Z forward)
# and Blender Z-up (+X left, -Y forward, +Z up): R_x(+90 deg) and R_x(-90 deg).
R_SOMA_TO_BLENDER = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float32,
)
R_BLENDER_TO_SOMA = R_SOMA_TO_BLENDER.T.copy()


def normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize vectors along the last axis safely."""
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, eps)


def cont6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """Convert 6D continuous rotations (..., 6) to 3x3 rotation matrices (..., 3, 3)."""
    x_raw = rot6d[..., 0:3]
    y_raw = rot6d[..., 3:6]
    x = normalize(x_raw)
    z = normalize(np.cross(x, y_raw))
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def matrix_to_cont6d(mat: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrices (..., 3, 3) to 6D rotations (..., 6) (first two columns)."""
    return np.concatenate([mat[..., :, 0], mat[..., :, 1]], axis=-1).astype(np.float32)


def mat_to_quat_wxyz(mat: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix or batch (..., 3, 3) to unit WXYZ quaternions (..., 4)."""
    orig_shape = mat.shape[:-2]
    m = mat.reshape(-1, 3, 3).astype(np.float64)
    n = m.shape[0]
    q = np.empty((n, 4), dtype=np.float64)

    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    for i in range(n):
        tr = trace[i]
        r = m[i]
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            q[i, 0] = 0.25 * s
            q[i, 1] = (r[2, 1] - r[1, 2]) / s
            q[i, 2] = (r[0, 2] - r[2, 0]) / s
            q[i, 3] = (r[1, 0] - r[0, 1]) / s
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = math.sqrt(max(1.0 + r[0, 0] - r[1, 1] - r[2, 2], 1e-12)) * 2.0
            q[i, 0] = (r[2, 1] - r[1, 2]) / s
            q[i, 1] = 0.25 * s
            q[i, 2] = (r[0, 1] + r[1, 0]) / s
            q[i, 3] = (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] > r[2, 2]:
            s = math.sqrt(max(1.0 + r[1, 1] - r[0, 0] - r[2, 2], 1e-12)) * 2.0
            q[i, 0] = (r[0, 2] - r[2, 0]) / s
            q[i, 1] = (r[0, 1] + r[1, 0]) / s
            q[i, 2] = 0.25 * s
            q[i, 3] = (r[1, 2] + r[2, 1]) / s
        else:
            s = math.sqrt(max(1.0 + r[2, 2] - r[0, 0] - r[1, 1], 1e-12)) * 2.0
            q[i, 0] = (r[1, 0] - r[0, 1]) / s
            q[i, 1] = (r[0, 2] + r[2, 0]) / s
            q[i, 2] = (r[1, 2] + r[2, 1]) / s
            q[i, 3] = 0.25 * s

    q = normalize(q)
    return q.reshape(*orig_shape, 4).astype(np.float32)


def quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert unit WXYZ quaternions (..., 4) to 3x3 rotation matrices (..., 3, 3)."""
    q = normalize(q.astype(np.float64))
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    mat = np.empty((*q.shape[:-1], 3, 3), dtype=np.float32)
    mat[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    mat[..., 0, 1] = 2.0 * (xy - wz)
    mat[..., 0, 2] = 2.0 * (xz + wy)
    mat[..., 1, 0] = 2.0 * (xy + wz)
    mat[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    mat[..., 1, 2] = 2.0 * (yz - wx)
    mat[..., 2, 0] = 2.0 * (xz - wy)
    mat[..., 2, 1] = 2.0 * (yz + wx)
    mat[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return mat


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of WXYZ quaternions (..., 4)."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    ).astype(np.float32)


def quat_inv(q: np.ndarray) -> np.ndarray:
    """Inverse (conjugate) of unit WXYZ quaternions (..., 4)."""
    q = normalize(q)
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation for WXYZ quaternions."""
    q0 = normalize(q0.astype(np.float64))
    q1 = normalize(q1.astype(np.float64))
    t_arr = np.asarray(t, dtype=np.float64)
    if t_arr.ndim < q0.ndim:
        t_arr = np.expand_dims(t_arr, axis=-1)

    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)

    linear = normalize((1.0 - t_arr) * q0 + t_arr * q1)
    theta = np.arccos(np.clip(dot, 0.0, 0.9999999))
    sin_theta = np.sin(theta)
    s0 = np.sin((1.0 - t_arr) * theta) / np.maximum(sin_theta, 1e-8)
    s1 = np.sin(t_arr * theta) / np.maximum(sin_theta, 1e-8)
    slerp = s0 * q0 + s1 * q1

    out = np.where(dot > 0.9995, linear, slerp)
    return normalize(out).astype(np.float32)


def rot_y_matrix(angle_rad: float) -> np.ndarray:
    """3x3 rotation matrix about the Y axis by angle_rad (SOMA Y-up space)."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float32,
    )


def heading_from_hip_positions(right_leg_pos: np.ndarray, left_leg_pos: np.ndarray) -> float:
    """Compute SOMA heading angle (atan2(forward.x, forward.z)) from RightLeg and LeftLeg positions."""
    across = np.array(
        [right_leg_pos[0] - left_leg_pos[0], 0.0, right_leg_pos[2] - left_leg_pos[2]],
        dtype=np.float64,
    )
    length = float(np.linalg.norm(across))
    if length <= 1e-6:
        return 0.0
    across /= length
    # forward = cross((0, 1, 0), across) = (across.z, 0, -across.x)
    fwd_x = across[2]
    fwd_z = -across[0]
    return math.atan2(fwd_x, fwd_z)


def fk_soma_world_positions(
    root_pos: np.ndarray,
    global_rot_mats: np.ndarray,
    offsets: np.ndarray = SOMA_LOCAL_OFFSETS,
) -> np.ndarray:
    """Compute all 30 SOMA joint world positions in SOMA Y-up meters via FK.

    Args:
        root_pos: (..., 3) Hips world positions in SOMA Y-up meters.
        global_rot_mats: (..., 30, 3, 3) global rotation matrices in SOMA Y-up.
        offsets: (30, 3) local bone offsets in parent frame.

    Returns:
        (..., 30, 3) joint world positions in SOMA Y-up meters.
    """
    lead_shape = root_pos.shape[:-1]
    pos = np.zeros((*lead_shape, SOMA_NUM_JOINTS, 3), dtype=np.float32)
    pos[..., 0, :] = root_pos
    for j in range(1, SOMA_NUM_JOINTS):
        p = SOMA_PARENT_INDICES[j]
        # global_rot_mats[..., p] @ offsets[j]
        delta = np.einsum("...ab,b->...a", global_rot_mats[..., p, :, :], offsets[j])
        pos[..., j, :] = pos[..., p, :] + delta
    return pos


def global_to_local_rotations(global_rot_mats: np.ndarray) -> np.ndarray:
    """Convert SOMA global rotation matrices (..., 30, 3, 3) to local parent-relative matrices."""
    local_mats = np.empty_like(global_rot_mats)
    local_mats[..., 0, :, :] = global_rot_mats[..., 0, :, :]
    for j in range(1, SOMA_NUM_JOINTS):
        p = SOMA_PARENT_INDICES[j]
        local_mats[..., j, :, :] = np.matmul(
            np.swapaxes(global_rot_mats[..., p, :, :], -1, -2),
            global_rot_mats[..., j, :, :],
        )
    return local_mats


def local_to_global_rotations(local_rot_mats: np.ndarray) -> np.ndarray:
    """Convert SOMA local rotation matrices (..., 30, 3, 3) to global rotation matrices."""
    global_mats = np.empty_like(local_rot_mats)
    global_mats[..., 0, :, :] = local_rot_mats[..., 0, :, :]
    for j in range(1, SOMA_NUM_JOINTS):
        p = SOMA_PARENT_INDICES[j]
        global_mats[..., j, :, :] = np.matmul(
            global_mats[..., p, :, :],
            local_rot_mats[..., j, :, :],
        )
    return global_mats


def default_tpose_local_rotations() -> np.ndarray:
    """Return canonical T-pose local rotation matrices (30, 3, 3) in SOMA Y-up."""
    return global_to_local_rotations(SOMA_TPOSE_GLOBAL_ROTATIONS)


def ease_weight(u: np.ndarray, curve: str = "linear") -> np.ndarray:
    """Evaluate endpoint blending weight curve on u in [0, 1]."""
    u = np.clip(u, 0.0, 1.0)
    if curve == "smoothstep":
        return u * u * (3.0 - 2.0 * u)
    if curve == "smootherstep":
        return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
    return u


def apply_endpoint_correction(
    root_positions: np.ndarray,
    local_rot_mats: np.ndarray,
    start_root_pos: np.ndarray,
    start_local_mats: np.ndarray,
    end_root_pos: np.ndarray,
    end_local_mats: np.ndarray,
    curve: str = "linear",
) -> tuple[np.ndarray, np.ndarray]:
    """Match generated motion endpoints exactly to last context pose and first target pose.

    Mirrors MotionBricks `compute_endpoint_deltas_kernel` and `apply_endpoint_deltas_kernel`.

    Args:
        root_positions: (T, 3) generated Hips positions in SOMA Y-up.
        local_rot_mats: (T, 30, 3, 3) generated local joint rotation matrices.
        start_root_pos: (3,) exact start Hips position.
        start_local_mats: (30, 3, 3) exact start local joint rotations.
        end_root_pos: (3,) exact target Hips position.
        end_local_mats: (30, 3, 3) exact target local joint rotations.
        curve: 'linear', 'smoothstep', or 'smootherstep'.

    Returns:
        Corrected (root_positions, local_rot_mats).
    """
    num_frames = root_positions.shape[0]
    if num_frames < 2:
        return root_positions.copy(), local_rot_mats.copy()

    out_pos = root_positions.copy()
    local_quats = mat_to_quat_wxyz(local_rot_mats)  # (T, 30, 4)
    start_quats = mat_to_quat_wxyz(start_local_mats)  # (30, 4)
    end_quats = mat_to_quat_wxyz(end_local_mats)  # (30, 4)

    # Deltas such that q_gen * q_delta == q_guide
    start_pos_delta = start_root_pos - out_pos[0]
    end_pos_delta = end_root_pos - out_pos[-1]

    start_q_delta = quat_mul(quat_inv(local_quats[0]), start_quats)  # (30, 4)
    end_q_delta = quat_mul(quat_inv(local_quats[-1]), end_quats)  # (30, 4)

    identity_q = np.zeros_like(start_q_delta)
    identity_q[:, 0] = 1.0

    t_lin = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
    end_w = ease_weight(t_lin, curve)
    start_w = 1.0 - end_w

    # Root position linear blend (no arc swing)
    out_pos = out_pos + start_w[:, None] * start_pos_delta[None, :] + end_w[:, None] * end_pos_delta[None, :]

    # Joint rotations (including root)
    out_quats = np.empty_like(local_quats)
    for f in range(num_frames):
        ws = float(start_w[f])
        we = float(end_w[f])
        qs = quat_slerp(identity_q, start_q_delta, ws)
        qe = quat_slerp(identity_q, end_q_delta, we)
        out_quats[f] = normalize(quat_mul(quat_mul(local_quats[f], qs), qe))

    return out_pos.astype(np.float32), quat_wxyz_to_mat(out_quats)


def resample_soma_motion(
    root_positions: np.ndarray,
    local_rot_mats: np.ndarray,
    foot_contacts: np.ndarray,
    target_num_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample a generated SOMA clip of T frames to target_num_frames using LERP + SLERP."""
    src_frames = root_positions.shape[0]
    if target_num_frames <= 0:
        return root_positions[:0], local_rot_mats[:0], foot_contacts[:0]
    if src_frames == target_num_frames:
        return root_positions.copy(), local_rot_mats.copy(), foot_contacts.copy()
    if target_num_frames == 1 or src_frames == 1:
        return (
            np.repeat(root_positions[:1], target_num_frames, axis=0),
            np.repeat(local_rot_mats[:1], target_num_frames, axis=0),
            np.repeat(foot_contacts[:1], target_num_frames, axis=0),
        )

    local_quats = mat_to_quat_wxyz(local_rot_mats)  # (T, 30, 4)
    sample_times = np.linspace(0.0, float(src_frames - 1), target_num_frames, dtype=np.float64)

    out_pos = np.empty((target_num_frames, 3), dtype=np.float32)
    out_quats = np.empty((target_num_frames, SOMA_NUM_JOINTS, 4), dtype=np.float32)
    out_fc = np.empty((target_num_frames, foot_contacts.shape[-1]), dtype=np.float32)

    for i, s in enumerate(sample_times):
        i0 = int(math.floor(s))
        i1 = min(i0 + 1, src_frames - 1)
        alpha = float(s - i0)
        out_pos[i] = (1.0 - alpha) * root_positions[i0] + alpha * root_positions[i1]
        out_fc[i] = (1.0 - alpha) * foot_contacts[i0] + alpha * foot_contacts[i1]
        out_quats[i] = quat_slerp(local_quats[i0], local_quats[i1], alpha)

    return out_pos, quat_wxyz_to_mat(out_quats), out_fc


def apply_ground_clamp(
    root_positions: np.ndarray,
    local_rot_mats: np.ndarray,
    foot_contacts: np.ndarray,
    floor_y: float = 0.0,
    sole_offset: float = 0.024,
    contact_threshold: float = 0.5,
    strength: float = 0.7,
) -> np.ndarray:
    """Gently prevent feet from penetrating below the floor using predicted foot contacts.

    Adjusts only the vertical root Y coordinate on interior frames while preserving endpoints.
    """
    num_frames = root_positions.shape[0]
    if num_frames < 3 or strength <= 0.0:
        return root_positions.copy()

    global_rots = local_to_global_rotations(local_rot_mats)
    wpos = fk_soma_world_positions(root_positions, global_rots)
    # Foot contact indices: LeftFoot(24), LeftToeBase(25), RightFoot(28), RightToeBase(29)
    foot_indices = (24, 25, 28, 29)
    out_pos = root_positions.copy()

    # Taper correction near endpoints so user keyframes stay untouched
    for f in range(1, num_frames - 1):
        edge_fade = min(f / 3.0, (num_frames - 1 - f) / 3.0, 1.0)
        min_foot_y = float(np.min(wpos[f, foot_indices, 1])) - sole_offset
        has_contact = bool(np.any(foot_contacts[f] >= contact_threshold))
        if min_foot_y < floor_y:
            out_pos[f, 1] += (floor_y - min_foot_y) * strength * edge_fade
        elif has_contact and min_foot_y > floor_y and min_foot_y < floor_y + 0.08:
            # Softly pull planted foot toward floor
            out_pos[f, 1] -= (min_foot_y - floor_y) * (0.4 * strength) * edge_fade

    return out_pos
