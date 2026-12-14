"""ONNX Runtime inference engine for NVIDIA MotionBricks SOMA motion in-betweening."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .model_manager import ensure_deps_on_sys_path
from .soma_constants import (
    FOOT_CONTACT_COUNT,
    MODEL_BOUNDARY_FRAMES,
    MODEL_CONTEXT_AND_TARGET_POSES,
    MODEL_MAX_TOKEN_COUNT,
    MODEL_MIN_TOKEN_COUNT,
    MODEL_POSES_PER_TOKEN,
    MODEL_SAMPLE_RATE,
    SOMA_LEFT_LEG_INDEX,
    SOMA_LOCAL_OFFSETS,
    SOMA_NUM_JOINTS,
    SOMA_PARENT_INDICES,
    SOMA_RIGHT_LEG_INDEX,
)
from .soma_math import (
    apply_endpoint_correction,
    apply_ground_clamp,
    cont6d_to_matrix,
    fk_soma_world_positions,
    global_to_local_rotations,
    heading_from_hip_positions,
    local_to_global_rotations,
    matrix_to_cont6d,
    resample_soma_motion,
    rot_y_matrix,
)


@dataclass(frozen=True)
class SomaPose:
    """One SOMA pose in SOMA Y-up space (meters).

    Attributes:
        root_pos: (3,) Hips world position in SOMA Y-up meters.
        global_rot_mats: (30, 3, 3) global rotation matrices for all 30 SOMA joints.
    """

    root_pos: np.ndarray
    global_rot_mats: np.ndarray


@dataclass(frozen=True)
class GenerationConfig:
    """User-customizable generation parameters for one MotionBricks transition."""

    min_tokens: int = 8
    max_tokens: int = 14
    correct_endpoints: bool = True
    endpoint_curve: str = "smoothstep"  # 'linear', 'smoothstep', 'smootherstep'
    heading_alignment: tuple[float, float] = (1.0, 0.0)
    apply_ground_clamp: bool = False
    ground_floor_y: float = 0.0
    ground_clamp_strength: float = 0.7

    def allowed_tokens_mask(self) -> np.ndarray:
        """Build [1, 11] INT32 mask for token counts 6..16."""
        lo = max(MODEL_MIN_TOKEN_COUNT, min(MODEL_MAX_TOKEN_COUNT, int(self.min_tokens)))
        hi = max(lo, min(MODEL_MAX_TOKEN_COUNT, int(self.max_tokens)))
        mask = np.zeros((1, MODEL_MAX_TOKEN_COUNT - MODEL_MIN_TOKEN_COUNT + 1), dtype=np.int32)
        for tok in range(lo, hi + 1):
            mask[0, tok - MODEL_MIN_TOKEN_COUNT] = 1
        return mask


@dataclass
class GeneratedClip:
    """Decoded SOMA motion clip in SOMA Y-up space."""

    root_positions: np.ndarray  # (T, 3)
    local_rot_mats: np.ndarray  # (T, 30, 3, 3)
    global_rot_mats: np.ndarray  # (T, 30, 3, 3)
    foot_contacts: np.ndarray  # (T, 4)
    chosen_tokens: int
    inference_ms: float


def pad_poses(poses: Sequence[SomaPose], count: int = MODEL_POSES_PER_TOKEN) -> list[SomaPose]:
    """Pad 1..4 poses to exactly 4 poses by repeating the last pose (matching MotionBricks)."""
    if not poses:
        raise ValueError("At least one pose is required.")
    trimmed = list(poses[:count])
    while len(trimmed) < count:
        trimmed.append(trimmed[-1])
    return trimmed


def encode_soma_inputs(
    context_poses: Sequence[SomaPose],
    target_poses: Sequence[SomaPose],
    config: GenerationConfig,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Encode 4 context poses and 1..4 target poses into MotionBricks ONNX tensors.

    Matches `compute_guide_alignment_kernel`, `encode_motionbricks_inputs_kernel`,
    and `write_motionbricks_conditions_kernel` from NVIDIA MotionBricks.

    Returns:
        (onnx_inputs_dict, align_pos_xz (3,), align_rot_mat (3, 3))
    """
    ctx_list = pad_poses(context_poses, MODEL_POSES_PER_TOKEN)
    num_targets = max(1, min(MODEL_POSES_PER_TOKEN, len(target_poses)))
    tgt_list = pad_poses(target_poses, MODEL_POSES_PER_TOKEN)
    all_poses = ctx_list + tgt_list  # 8 poses

    root_pos_all = np.stack([p.root_pos.astype(np.float32) for p in all_poses], axis=0)  # (8, 3)
    global_rots_all = np.stack([p.global_rot_mats.astype(np.float32) for p in all_poses], axis=0)  # (8, 30, 3, 3)
    world_pos_all = fk_soma_world_positions(root_pos_all, global_rots_all, SOMA_LOCAL_OFFSETS)  # (8, 30, 3)

    # 1. Alignment from last context pose (index 3)
    last_ctx = MODEL_POSES_PER_TOKEN - 1
    hips_pos = world_pos_all[last_ctx, 0]
    current_angle = heading_from_hip_positions(
        world_pos_all[last_ctx, SOMA_RIGHT_LEG_INDEX],
        world_pos_all[last_ctx, SOMA_LEFT_LEG_INDEX],
    )
    desired_angle = math.atan2(config.heading_alignment[0], config.heading_alignment[1])
    align_pos = np.array([hips_pos[0], 0.0, hips_pos[2]], dtype=np.float32)
    align_rot = rot_y_matrix(current_angle - desired_angle)  # maps aligned -> SOMA model space
    align_rot_inv = align_rot.T  # maps SOMA model space -> aligned space

    # Transform all 8 poses into aligned space
    aligned_pos = np.einsum("ab,fjb->fja", align_rot_inv, world_pos_all - align_pos[None, None, :])
    aligned_rots = np.einsum("ab,fjbc->fjac", align_rot_inv, global_rots_all)

    # 2. Compute root features and local_poses for all 8 frames
    global_root_values = np.zeros((1, MODEL_CONTEXT_AND_TARGET_POSES, 5), dtype=np.float32)
    local_root_values = np.zeros((1, MODEL_CONTEXT_AND_TARGET_POSES, 4), dtype=np.float32)
    local_poses = np.zeros((1, MODEL_CONTEXT_AND_TARGET_POSES, 267), dtype=np.float32)

    final_frame = MODEL_CONTEXT_AND_TARGET_POSES - 1
    for f in range(MODEL_CONTEXT_AND_TARGET_POSES):
        next_f = f if f == last_ctx else min(f + 1, final_frame)

        cur_hips = aligned_pos[f, 0]
        nxt_hips = aligned_pos[next_f, 0]

        cur_heading = heading_from_hip_positions(
            aligned_pos[f, SOMA_RIGHT_LEG_INDEX],
            aligned_pos[f, SOMA_LEFT_LEG_INDEX],
        )
        nxt_heading = heading_from_hip_positions(
            aligned_pos[next_f, SOMA_RIGHT_LEG_INDEX],
            aligned_pos[next_f, SOMA_LEFT_LEG_INDEX],
        )
        heading_delta = math.atan2(
            math.sin(nxt_heading - cur_heading),
            math.cos(nxt_heading - cur_heading),
        )

        global_root_values[0, f, 0:3] = cur_hips
        global_root_values[0, f, 3] = math.cos(cur_heading)
        global_root_values[0, f, 4] = math.sin(cur_heading)

        local_root_values[0, f, 0] = heading_delta * MODEL_SAMPLE_RATE
        local_root_values[0, f, 1] = (nxt_hips[0] - cur_hips[0]) * MODEL_SAMPLE_RATE
        local_root_values[0, f, 2] = (nxt_hips[2] - cur_hips[2]) * MODEL_SAMPLE_RATE
        local_root_values[0, f, 3] = cur_hips[1]

        # 29 child joint positions centered on root ground XZ (87 values)
        root_ground = np.array([cur_hips[0], 0.0, cur_hips[2]], dtype=np.float32)
        centered_child_pos = aligned_pos[f, 1:, :] - root_ground[None, :]  # (29, 3)
        local_poses[0, f, :87] = centered_child_pos.reshape(-1)

        # 30 joint 6D rotations (180 values)
        rot6d = matrix_to_cont6d(aligned_rots[f])  # (30, 6)
        local_poses[0, f, 87:] = rot6d.reshape(-1)

    # 3. Conditioning masks (matching write_motionbricks_conditions_kernel)
    has_global_root = np.zeros((1, MODEL_CONTEXT_AND_TARGET_POSES), dtype=np.int32)
    has_local_root = np.zeros((1, MODEL_CONTEXT_AND_TARGET_POSES), dtype=np.int32)
    has_local_poses = np.zeros((1, MODEL_CONTEXT_AND_TARGET_POSES), dtype=np.int32)

    valid_end = MODEL_POSES_PER_TOKEN + num_targets
    has_global_root[0, :valid_end] = 1
    has_local_poses[0, :valid_end] = 1
    has_local_root[0, :valid_end] = 1
    # Velocity derivatives are undefined at last context pose and last target pose
    has_local_root[0, last_ctx] = 0
    has_local_root[0, valid_end - 1] = 0

    inputs = {
        "global_root_values": global_root_values,
        "has_global_root_values": has_global_root,
        "local_root_values": local_root_values,
        "has_local_root_values": has_local_root,
        "local_poses": local_poses,
        "has_local_poses": has_local_poses,
        "allowed_pred_num_tokens": config.allowed_tokens_mask(),
    }
    return inputs, align_pos, align_rot


def decode_soma_outputs(
    pred_global_motions: np.ndarray,
    pred_num_tokens: int,
    align_pos: np.ndarray,
    align_rot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw MotionBricks ONNX output into SOMA root positions, local rotations, and foot contacts.

    Matches `decode_motionbricks_output_kernel`.
    """
    raw_count = max(0, min(int(pred_num_tokens) * MODEL_POSES_PER_TOKEN, pred_global_motions.shape[1]))
    valid_count = max(0, raw_count - 2 * MODEL_BOUNDARY_FRAMES)
    if valid_count == 0:
        raise RuntimeError(f"Model returned invalid token count: {pred_num_tokens}")

    valid = pred_global_motions[0, MODEL_BOUNDARY_FRAMES : MODEL_BOUNDARY_FRAMES + valid_count]  # (T, 366)

    # Foot contacts are the last 4 channels
    foot_contacts = np.clip(valid[:, -FOOT_CONTACT_COUNT:], 0.0, 1.0).astype(np.float32)

    # Layout: global root [5], child joint positions [87], global 6D rotations [180], ...
    rot_start = 5 + (SOMA_NUM_JOINTS - 1) * 3  # 92
    rot_end = rot_start + SOMA_NUM_JOINTS * 6  # 272

    hips_aligned = valid[:, 0:3].astype(np.float32)  # (T, 3)
    rot6d = valid[:, rot_start:rot_end].reshape(valid_count, SOMA_NUM_JOINTS, 6)
    aligned_global_rots = cont6d_to_matrix(rot6d)  # (T, 30, 3, 3)

    # Restore SOMA world placement for root; parent-to-child cancels alignment automatically
    root_positions = np.einsum("ab,tb->ta", align_rot, hips_aligned) + align_pos[None, :]
    local_rot_mats = global_to_local_rotations(aligned_global_rots)
    local_rot_mats[:, 0, :, :] = np.einsum("ab,tbc->tac", align_rot, aligned_global_rots[:, 0, :, :])

    return root_positions.astype(np.float32), local_rot_mats.astype(np.float32), foot_contacts


class MotionBricksSession:
    """Cached ONNX Runtime inference session for MotionBricks SOMA."""

    def __init__(self) -> None:
        self._session = None
        self._model_path: str = ""
        self._provider_mode: str = ""
        self._num_threads: int = 0

    def unload(self) -> None:
        self._session = None
        self._model_path = ""

    def _select_providers(self, ort, provider_mode: str) -> list[str]:
        avail = ort.get_available_providers()
        if provider_mode == "CPU":
            return ["CPUExecutionProvider"]
        if provider_mode == "CUDA" and "CUDAExecutionProvider" in avail:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if provider_mode == "DML" and "DmlExecutionProvider" in avail:
            return ["DmlExecutionProvider", "CPUExecutionProvider"]
        if provider_mode == "COREML" and "CoreMLExecutionProvider" in avail:
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        # AUTO: prefer GPU accelerator if explicitly available, else CPU
        preferred = []
        for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"):
            if p in avail:
                preferred.append(p)
        preferred.append("CPUExecutionProvider")
        return preferred

    def ensure_loaded(
        self,
        model_path: str | Path,
        provider_mode: str = "CPU",
        num_threads: int = 0,
        custom_cache_dir: str = "",
    ):
        ensure_deps_on_sys_path(custom_cache_dir)
        import onnxruntime as ort

        model_str = str(Path(model_path).expanduser().resolve())
        if (
            self._session is not None
            and self._model_path == model_str
            and self._provider_mode == provider_mode
            and self._num_threads == num_threads
        ):
            return self._session

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads > 0:
            sess_opts.intra_op_num_threads = num_threads
        providers = self._select_providers(ort, provider_mode)
        self._session = ort.InferenceSession(model_str, sess_options=sess_opts, providers=providers)
        self._model_path = model_str
        self._provider_mode = provider_mode
        self._num_threads = num_threads
        return self._session

    def generate_transition(
        self,
        model_path: str | Path,
        context_poses: Sequence[SomaPose],
        target_poses: Sequence[SomaPose],
        config: GenerationConfig,
        provider_mode: str = "CPU",
        num_threads: int = 0,
        custom_cache_dir: str = "",
    ) -> GeneratedClip:
        """Run one MotionBricks SOMA transition from context_poses to target_poses."""
        session = self.ensure_loaded(model_path, provider_mode, num_threads, custom_cache_dir)

        inputs, align_pos, align_rot = encode_soma_inputs(context_poses, target_poses, config)

        t0 = time.perf_counter()
        outputs = session.run(None, inputs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        pred_global_motions, pred_num_tokens = outputs[0], int(outputs[1][0])
        root_pos, local_rots, foot_contacts = decode_soma_outputs(
            pred_global_motions, pred_num_tokens, align_pos, align_rot
        )

        if config.correct_endpoints:
            ctx_end = context_poses[-1]
            tgt_start = target_poses[0]
            start_local = global_to_local_rotations(ctx_end.global_rot_mats)
            end_local = global_to_local_rotations(tgt_start.global_rot_mats)
            root_pos, local_rots = apply_endpoint_correction(
                root_pos,
                local_rots,
                ctx_end.root_pos,
                start_local,
                tgt_start.root_pos,
                end_local,
                curve=config.endpoint_curve,
            )

        if config.apply_ground_clamp:
            root_pos = apply_ground_clamp(
                root_pos,
                local_rots,
                foot_contacts,
                floor_y=config.ground_floor_y,
                strength=config.ground_clamp_strength,
            )

        global_rots = local_to_global_rotations(local_rots)
        return GeneratedClip(
            root_positions=root_pos,
            local_rot_mats=local_rots,
            global_rot_mats=global_rots,
            foot_contacts=foot_contacts,
            chosen_tokens=pred_num_tokens,
            inference_ms=elapsed_ms,
        )

    def generate_fitted_span(
        self,
        model_path: str | Path,
        context_poses: Sequence[SomaPose],
        target_poses: Sequence[SomaPose],
        target_frame_count: int,
        scene_fps: float,
        config: GenerationConfig,
        timing_mode: str = "FIT_KEYFRAMES",
        provider_mode: str = "CPU",
        num_threads: int = 0,
        custom_cache_dir: str = "",
    ) -> GeneratedClip:
        """Generate a transition tailored to a Blender timeline span of target_frame_count frames.

        - If timing_mode == 'FIT_KEYFRAMES', picks the optimal MotionBricks token count(s)
          close to the span's duration in 30 Hz frames, chains if the span is longer than
          one transition (> ~2.1s), and resamples smoothly to exact target_frame_count.
        - If timing_mode == 'AI_AUTO', lets the model pick freely within [min_tokens, max_tokens]
          and converts the native 30 Hz clip to scene_fps.
        """
        if target_frame_count < 2:
            raise ValueError("Target frame count must be at least 2.")

        duration_sec = (target_frame_count - 1) / max(scene_fps, 1.0)
        desired_30hz_frames = duration_sec * MODEL_SAMPLE_RATE + 1.0

        if timing_mode == "AI_AUTO":
            clip = self.generate_transition(
                model_path,
                context_poses,
                target_poses,
                config,
                provider_mode=provider_mode,
                num_threads=num_threads,
                custom_cache_dir=custom_cache_dir,
            )
            # Convert 30Hz native frame count to scene_fps
            out_frames = max(2, int(round((clip.root_positions.shape[0] - 1) * (scene_fps / MODEL_SAMPLE_RATE))) + 1)
            rpos, lrot, fc = resample_soma_motion(clip.root_positions, clip.local_rot_mats, clip.foot_contacts, out_frames)
            return GeneratedClip(
                root_positions=rpos,
                local_rot_mats=lrot,
                global_rot_mats=local_to_global_rotations(lrot),
                foot_contacts=fc,
                chosen_tokens=clip.chosen_tokens,
                inference_ms=clip.inference_ms,
            )

        # FIT_KEYFRAMES mode:
        # Each token count k in [6..16] yields (4*k - 6) valid frames at 30 Hz:
        # k=6 -> 18 frames (0.57s), k=16 -> 58 frames (1.90s).
        max_single_30hz = 4 * config.max_tokens - 6
        if desired_30hz_frames <= max_single_30hz * 1.15:
            # Single-shot generation, constraining allowed tokens near desired duration
            ideal_tokens = (desired_30hz_frames + 6.0) / 4.0
            best_tok = int(round(ideal_tokens))
            best_tok = max(config.min_tokens, min(config.max_tokens, best_tok))
            lo = max(config.min_tokens, best_tok - 1)
            hi = min(config.max_tokens, best_tok + 1)
            span_cfg = GenerationConfig(
                min_tokens=lo,
                max_tokens=hi,
                correct_endpoints=config.correct_endpoints,
                endpoint_curve=config.endpoint_curve,
                heading_alignment=config.heading_alignment,
                apply_ground_clamp=config.apply_ground_clamp,
                ground_floor_y=config.ground_floor_y,
                ground_clamp_strength=config.ground_clamp_strength,
            )
            clip = self.generate_transition(
                model_path,
                context_poses,
                target_poses,
                span_cfg,
                provider_mode=provider_mode,
                num_threads=num_threads,
                custom_cache_dir=custom_cache_dir,
            )
            rpos, lrot, fc = resample_soma_motion(
                clip.root_positions, clip.local_rot_mats, clip.foot_contacts, target_frame_count
            )
            return GeneratedClip(
                root_positions=rpos,
                local_rot_mats=lrot,
                global_rot_mats=local_to_global_rotations(lrot),
                foot_contacts=fc,
                chosen_tokens=clip.chosen_tokens,
                inference_ms=clip.inference_ms,
            )

        # Multi-segment chaining for very long spans (> ~2 seconds):
        # Split into k sub-segments with interpolated intermediate waypoint poses.
        num_segments = max(2, int(math.ceil(desired_30hz_frames / max(max_single_30hz - 6, 20))))
        ctx_end = context_poses[-1]
        tgt_start = target_poses[0]

        from .soma_math import mat_to_quat_wxyz, quat_slerp, quat_wxyz_to_mat

        q_start = mat_to_quat_wxyz(global_to_local_rotations(ctx_end.global_rot_mats))
        q_end = mat_to_quat_wxyz(global_to_local_rotations(tgt_start.global_rot_mats))

        seg_rpos = []
        seg_lrot = []
        seg_fc = []
        total_ms = 0.0
        total_tokens = 0
        cur_context = list(context_poses)

        for seg in range(num_segments):
            u = float(seg + 1) / float(num_segments)
            if seg < num_segments - 1:
                wp_root = (1.0 - u) * ctx_end.root_pos + u * tgt_start.root_pos
                wp_local = quat_wxyz_to_mat(quat_slerp(q_start, q_end, u))
                wp_pose = SomaPose(root_pos=wp_root, global_rot_mats=local_to_global_rotations(wp_local))
                seg_targets = [wp_pose]
            else:
                seg_targets = list(target_poses)

            seg_desired = desired_30hz_frames / num_segments
            best_tok = max(config.min_tokens, min(config.max_tokens, int(round((seg_desired + 6.0) / 4.0))))
            seg_cfg = GenerationConfig(
                min_tokens=max(config.min_tokens, best_tok - 1),
                max_tokens=min(config.max_tokens, best_tok + 1),
                correct_endpoints=(seg == num_segments - 1 and config.correct_endpoints) or (seg == 0 and config.correct_endpoints),
                endpoint_curve=config.endpoint_curve,
                heading_alignment=config.heading_alignment,
                apply_ground_clamp=config.apply_ground_clamp,
                ground_floor_y=config.ground_floor_y,
                ground_clamp_strength=config.ground_clamp_strength,
            )
            clip = self.generate_transition(
                model_path,
                cur_context,
                seg_targets,
                seg_cfg,
                provider_mode=provider_mode,
                num_threads=num_threads,
                custom_cache_dir=custom_cache_dir,
            )
            total_ms += clip.inference_ms
            total_tokens += clip.chosen_tokens

            # Drop overlapping first frame on chained segments
            start_idx = 0 if seg == 0 else 1
            seg_rpos.append(clip.root_positions[start_idx:])
            seg_lrot.append(clip.local_rot_mats[start_idx:])
            seg_fc.append(clip.foot_contacts[start_idx:])

            # Trailing 4 frames become next segment's context for continuous momentum!
            tail_count = min(MODEL_POSES_PER_TOKEN, clip.root_positions.shape[0])
            cur_context = [
                SomaPose(
                    root_pos=clip.root_positions[-tail_count + i],
                    global_rot_mats=clip.global_rot_mats[-tail_count + i],
                )
                for i in range(tail_count)
            ]

        full_rpos = np.concatenate(seg_rpos, axis=0)
        full_lrot = np.concatenate(seg_lrot, axis=0)
        full_fc = np.concatenate(seg_fc, axis=0)

        if config.correct_endpoints:
            full_rpos, full_lrot = apply_endpoint_correction(
                full_rpos,
                full_lrot,
                ctx_end.root_pos,
                global_to_local_rotations(ctx_end.global_rot_mats),
                tgt_start.root_pos,
                global_to_local_rotations(tgt_start.global_rot_mats),
                curve=config.endpoint_curve,
            )

        rpos, lrot, fc = resample_soma_motion(full_rpos, full_lrot, full_fc, target_frame_count)
        return GeneratedClip(
            root_positions=rpos,
            local_rot_mats=lrot,
            global_rot_mats=local_to_global_rotations(lrot),
            foot_contacts=fc,
            chosen_tokens=total_tokens,
            inference_ms=total_ms,
        )


GLOBAL_SESSION = MotionBricksSession()
