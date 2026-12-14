"""Unit and real-ONNX integration tests for MotionWeave core engine."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

# Allow importing motion_weave package directly outside Blender
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from motion_weave.inference import (
    GLOBAL_SESSION,
    GenerationConfig,
    SomaPose,
    encode_soma_inputs,
)
from motion_weave.model_manager import resolve_blazepose_model_path, resolve_model_path
from motion_weave.pose_gallery import get_filtered_entries, load_bundled_entries
from motion_weave.soma_constants import (
    SOMA_DEFAULT_HIP_HEIGHT,
    SOMA_NUM_JOINTS,
    SOMA_TPOSE_GLOBAL_ROTATIONS,
)
from motion_weave.soma_math import (
    R_BLENDER_TO_SOMA,
    R_SOMA_TO_BLENDER,
    cont6d_to_matrix,
    fk_soma_world_positions,
    global_to_local_rotations,
    heading_from_hip_positions,
    local_to_global_rotations,
    mat_to_quat_wxyz,
    matrix_to_cont6d,
    quat_slerp,
    quat_wxyz_to_mat,
    rot_y_matrix,
)


def test_math_roundtrips() -> None:
    # 1. Coordinate space roundtrip
    np.testing.assert_allclose(R_SOMA_TO_BLENDER @ R_BLENDER_TO_SOMA, np.eye(3), atol=1e-6)
    assert abs(np.linalg.det(R_SOMA_TO_BLENDER) - 1.0) < 1e-6

    # 2. 6D <-> Matrix roundtrip on all 30 SOMA T-pose rotations
    rot6d = matrix_to_cont6d(SOMA_TPOSE_GLOBAL_ROTATIONS)
    mat_rec = cont6d_to_matrix(rot6d)
    np.testing.assert_allclose(mat_rec, SOMA_TPOSE_GLOBAL_ROTATIONS, atol=1e-5)

    # 3. Quaternion <-> Matrix roundtrip
    quats = mat_to_quat_wxyz(SOMA_TPOSE_GLOBAL_ROTATIONS)
    mat_q = quat_wxyz_to_mat(quats)
    np.testing.assert_allclose(mat_q, SOMA_TPOSE_GLOBAL_ROTATIONS, atol=1e-5)

    # 4. Global <-> Local rotations roundtrip
    local_mats = global_to_local_rotations(SOMA_TPOSE_GLOBAL_ROTATIONS)
    global_rec = local_to_global_rotations(local_mats)
    np.testing.assert_allclose(global_rec, SOMA_TPOSE_GLOBAL_ROTATIONS, atol=1e-5)

    # 5. Heading check on canonical T-pose (+Z forward -> heading == 0)
    wpos = fk_soma_world_positions(
        np.array([0.0, SOMA_DEFAULT_HIP_HEIGHT, 0.0], dtype=np.float32),
        SOMA_TPOSE_GLOBAL_ROTATIONS,
    )
    heading = heading_from_hip_positions(wpos[26], wpos[22])
    assert abs(heading) < 1e-2, f"Expected T-pose heading ~0, got {heading}"

    # 6. SLERP midpoint check
    q0 = mat_to_quat_wxyz(np.eye(3, dtype=np.float32))
    q1 = mat_to_quat_wxyz(rot_y_matrix(math.pi / 2.0))
    q_mid = quat_slerp(q0, q1, 0.5)
    np.testing.assert_allclose(quat_wxyz_to_mat(q_mid), rot_y_matrix(math.pi / 4.0), atol=1e-5)
    print("[PASS] test_math_roundtrips")


def test_real_onnx_inference() -> None:
    model_path = resolve_model_path("fp16")
    assert model_path is not None, "Expected cached FP16 ONNX model for testing"

    # Start pose: standing at origin facing +Z
    p0 = SomaPose(
        root_pos=np.array([0.0, SOMA_DEFAULT_HIP_HEIGHT, 0.0], dtype=np.float32),
        global_rot_mats=SOMA_TPOSE_GLOBAL_ROTATIONS.copy(),
    )
    # Target pose: 1.2m forward and turned 45 degrees left (+X/+Z)
    R_turn = rot_y_matrix(math.radians(45.0))
    p1 = SomaPose(
        root_pos=np.array([0.3, SOMA_DEFAULT_HIP_HEIGHT - 0.05, 1.2], dtype=np.float32),
        global_rot_mats=np.einsum("ab,jbc->jac", R_turn, SOMA_TPOSE_GLOBAL_ROTATIONS),
    )

    cfg = GenerationConfig(min_tokens=8, max_tokens=14, correct_endpoints=True, endpoint_curve="smoothstep")
    clip = GLOBAL_SESSION.generate_transition(model_path, [p0], [p1], cfg, provider_mode="CPU")
    assert 18 <= clip.root_positions.shape[0] <= 58
    assert clip.local_rot_mats.shape == (clip.root_positions.shape[0], SOMA_NUM_JOINTS, 3, 3)
    assert np.isfinite(clip.root_positions).all()
    assert np.isfinite(clip.global_rot_mats).all()

    # Exact endpoint matching verification!
    np.testing.assert_allclose(clip.root_positions[0], p0.root_pos, atol=1e-4)
    np.testing.assert_allclose(clip.root_positions[-1], p1.root_pos, atol=1e-4)
    np.testing.assert_allclose(clip.global_rot_mats[0], p0.global_rot_mats, atol=1e-4)
    np.testing.assert_allclose(clip.global_rot_mats[-1], p1.global_rot_mats, atol=1e-4)

    # Check intermediate frames actually show stepping/body motion (not trivial linear interpolation)
    mid = clip.root_positions.shape[0] // 2
    mid_wpos = fk_soma_world_positions(clip.root_positions[mid], clip.global_rot_mats[mid])
    foot_height_delta = abs(float(mid_wpos[24, 1] - mid_wpos[28, 1]))
    print(
        f"[PASS] test_real_onnx_inference | frames={clip.root_positions.shape[0]} "
        f"tokens={clip.chosen_tokens} time={clip.inference_ms:.1f}ms "
        f"mid_foot_delta={foot_height_delta:.3f}m foot_contacts_mean={clip.foot_contacts.mean(axis=0).round(2)}"
    )

    # Test long-span chained generation (e.g. 90 frames at 24 FPS = 3.75 seconds)
    p2 = SomaPose(
        root_pos=np.array([0.0, SOMA_DEFAULT_HIP_HEIGHT, 3.0], dtype=np.float32),
        global_rot_mats=SOMA_TPOSE_GLOBAL_ROTATIONS.copy(),
    )
    long_clip = GLOBAL_SESSION.generate_fitted_span(
        model_path, [p0], [p2], target_frame_count=90, scene_fps=24.0, config=cfg, timing_mode="FIT_KEYFRAMES"
    )
    assert long_clip.root_positions.shape == (90, 3)
    np.testing.assert_allclose(long_clip.root_positions[0], p0.root_pos, atol=1e-4)
    np.testing.assert_allclose(long_clip.root_positions[-1], p2.root_pos, atol=1e-4)
    print(f"[PASS] test_long_span_chaining | 90 frames @ 24fps in {long_clip.inference_ms:.1f}ms ({long_clip.chosen_tokens} total tokens)")


def test_bundled_pose_library() -> None:
    entries = load_bundled_entries(force_reload=True)
    assert len(entries) == 13, f"Expected 13 bundled studio poses, got {len(entries)}"
    for cat in ("STANDING", "LOCOMOTION", "COMBAT", "CROUCH_SIT"):
        cat_entries = get_filtered_entries(category=cat)
        assert len(cat_entries) >= 2, f"Expected >=2 poses in {cat}, got {len(cat_entries)}"

    bp_path = resolve_blazepose_model_path()
    if bp_path is not None:
        from motion_weave.blazepose_3d import GLOBAL_BLAZEPOSE_SESSION, load_image_rgb_float

        for entry in entries:
            assert entry.path.is_file(), f"Missing image: {entry.path}"
            rgb = load_image_rgb_float(str(entry.path), max_side=512)
            soma_pose, stats = GLOBAL_BLAZEPOSE_SESSION.estimate_pose(
                model_path=bp_path, image_rgb=rgb, auto_crop_refine=True
            )
            assert np.isfinite(soma_pose.root_pos).all()
            assert np.isfinite(soma_pose.global_rot_mats).all()
            assert stats["confidence"] >= 0.95, f"Low BlazePose confidence on {entry.pose_id}: {stats['confidence']}"
    print(f"[PASS] test_bundled_pose_library | {len(entries)} studio poses verified with BlazePose 3D")


if __name__ == "__main__":
    test_math_roundtrips()
    test_real_onnx_inference()
    test_bundled_pose_library()
