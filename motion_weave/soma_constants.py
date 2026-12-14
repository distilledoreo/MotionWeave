"""Exact NVIDIA MotionBricks SOMA 30-joint skeleton constants and model metadata."""

from __future__ import annotations
import numpy as np

MODEL_SAMPLE_RATE = 30.0
MODEL_POSES_PER_TOKEN = 4
MODEL_CONTEXT_AND_TARGET_POSES = 8
MODEL_MIN_TOKEN_COUNT = 6
MODEL_MAX_TOKEN_COUNT = 16
MODEL_BOUNDARY_FRAMES = 3
MODEL_MAX_RAW_FRAMES = MODEL_MAX_TOKEN_COUNT * MODEL_POSES_PER_TOKEN  # 64
MODEL_MAX_VALID_FRAMES = MODEL_MAX_RAW_FRAMES - 2 * MODEL_BOUNDARY_FRAMES  # 58
FOOT_CONTACT_COUNT = 4

SOMA_JOINT_NAMES: tuple[str, ...] = (
    'Hips',
    'Spine1',
    'Spine2',
    'Chest',
    'Neck1',
    'Neck2',
    'Head',
    'Jaw',
    'LeftEye',
    'RightEye',
    'LeftShoulder',
    'LeftArm',
    'LeftForeArm',
    'LeftHand',
    'LeftHandThumbEnd',
    'LeftHandMiddleEnd',
    'RightShoulder',
    'RightArm',
    'RightForeArm',
    'RightHand',
    'RightHandThumbEnd',
    'RightHandMiddleEnd',
    'LeftLeg',
    'LeftShin',
    'LeftFoot',
    'LeftToeBase',
    'RightLeg',
    'RightShin',
    'RightFoot',
    'RightToeBase',
)

SOMA_JOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(SOMA_JOINT_NAMES)}
SOMA_NUM_JOINTS = len(SOMA_JOINT_NAMES)  # 30
SOMA_LEFT_LEG_INDEX = SOMA_JOINT_INDEX["LeftLeg"]
SOMA_RIGHT_LEG_INDEX = SOMA_JOINT_INDEX["RightLeg"]
SOMA_FOOT_CONTACT_JOINTS = ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")

SOMA_PARENT_INDICES: tuple[int, ...] = (
    -1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 3, 10, 11, 12, 13, 13, 3, 16, 17, 18, 19, 19, 0, 22, 23, 24, 0, 26, 27, 28,
)

# Local joint offsets in SOMA Y-up meters (expressed in parent local coordinate frame).
SOMA_LOCAL_OFFSETS = np.array([
    [ -0.000046,   1.012816,   0.000000],  #  0 Hips
    [  0.050039,  -0.000371,  -0.000137],  #  1 Spine1
    [  0.071254,  -0.000000,  -0.000000],  #  2 Spine2
    [  0.075940,   0.000000,  -0.000000],  #  3 Chest
    [  0.263131,  -0.004603,  -0.001817],  #  4 Neck1
    [  0.080459,  -0.000000,   0.000000],  #  5 Neck2
    [  0.064328,   0.000000,   0.000000],  #  6 Head
    [  0.001087,   0.031294,   0.000026],  #  7 Jaw
    [  0.044517,   0.081664,   0.032064],  #  8 LeftEye
    [  0.044369,   0.081358,  -0.032224],  #  9 RightEye
    [  0.232189,   0.051956,   0.016217],  # 10 LeftShoulder
    [  0.159021,   0.000000,  -0.000000],  # 11 LeftArm
    [  0.287393,   0.000000,  -0.000000],  # 12 LeftForeArm
    [  0.270940,  -0.000000,  -0.000000],  # 13 LeftHand
    [  0.129614,   0.033803,   0.008338],  # 14 LeftHandThumbEnd
    [  0.191171,   0.009450,  -0.004061],  # 15 LeftHandMiddleEnd
    [  0.231617,   0.052961,  -0.013801],  # 16 RightShoulder
    [ -0.160272,  -0.000000,   0.000000],  # 17 RightArm
    [ -0.287366,   0.000000,   0.000000],  # 18 RightForeArm
    [ -0.271336,   0.000000,   0.000000],  # 19 RightHand
    [ -0.129567,  -0.033510,  -0.008307],  # 20 RightHandThumbEnd
    [ -0.191055,  -0.009448,   0.004118],  # 21 RightHandMiddleEnd
    [ -0.084431,   0.025676,   0.100432],  # 22 LeftLeg
    [  0.432292,   0.000000,  -0.000000],  # 23 LeftShin
    [  0.422986,   0.000000,   0.000000],  # 24 LeftFoot
    [  0.141659,   0.000000,   0.000000],  # 25 LeftToeBase
    [ -0.083039,   0.025927,  -0.100473],  # 26 RightLeg
    [ -0.433697,  -0.000000,   0.000000],  # 27 RightShin
    [ -0.422608,   0.000000,   0.000000],  # 28 RightFoot
    [ -0.142222,  -0.000000,  -0.000000],  # 29 RightToeBase
], dtype=np.float32)

# Canonical SOMA T-pose global rotation matrices (30, 3, 3) in SOMA Y-up space (+Z forward, +Y up, +X left).
SOMA_TPOSE_GLOBAL_ROTATIONS = np.array([
    [[ 0.000000,  0.000000,  1.000000], [ 0.999995,  0.003324,  0.000000], [-0.003324,  0.999995,  0.000000]],  #  0 Hips
    [[-0.000000, -0.000000,  1.000000], [ 0.999991,  0.004186,  0.000000], [-0.004186,  0.999991,  0.000000]],  #  1 Spine1
    [[-0.000000, -0.000000,  1.000000], [ 0.994211,  0.107449,  0.000000], [-0.107449,  0.994211,  0.000000]],  #  2 Spine2
    [[-0.000000, -0.000000,  1.000000], [ 0.999994,  0.003537,  0.000000], [-0.003537,  0.999994,  0.000000]],  #  3 Chest
    [[-0.000000,  0.000000,  1.000000], [ 0.958176, -0.286181,  0.000000], [ 0.286181,  0.958176,  0.000000]],  #  4 Neck1
    [[-0.000001,  0.000000,  1.000000], [ 0.952764, -0.303712,  0.000001], [ 0.303712,  0.952764,  0.000000]],  #  5 Neck2
    [[-0.000001, -0.000001,  1.000000], [ 0.993077,  0.117469,  0.000001], [-0.117469,  0.993077,  0.000000]],  #  6 Head
    [[-0.000003, -0.000001,  1.000000], [ 0.993077,  0.117469,  0.000003], [-0.117469,  0.993077,  0.000000]],  #  7 Jaw
    [[ 0.004446,  0.066037,  0.997807], [ 0.997739, -0.067214,  0.000003], [ 0.067067,  0.995551, -0.066187]],  #  8 LeftEye
    [[-0.004452, -0.066037,  0.997807], [ 0.997739, -0.067214,  0.000003], [ 0.067067,  0.995551,  0.066187]],  #  9 RightEye
    [[ 0.938230,  0.346012, -0.000000], [ 0.000000,  0.000000, -1.000000], [-0.346012,  0.938230,  0.000000]],  # 10 LeftShoulder
    [[ 1.000000,  0.000090, -0.000000], [-0.000000,  0.000000, -1.000000], [-0.000090,  1.000000,  0.000000]],  # 11 LeftArm
    [[ 1.000000, -0.000096, -0.000000], [-0.000000,  0.000000, -1.000000], [ 0.000096,  1.000000,  0.000000]],  # 12 LeftForeArm
    [[ 1.000000, -0.000101,  0.000052], [ 0.000034, -0.168695, -0.985669], [ 0.000109,  0.985668, -0.168694]],  # 13 LeftHand
    [[ 1.000000, -0.000101,  0.000052], [ 0.000034, -0.168695, -0.985669], [ 0.000109,  0.985668, -0.168694]],  # 14 LeftHandThumbEnd
    [[ 1.000000, -0.000101,  0.000052], [ 0.000034, -0.168695, -0.985669], [ 0.000109,  0.985668, -0.168694]],  # 15 LeftHandMiddleEnd
    [[ 0.938230,  0.346012,  0.000000], [-0.000000,  0.000000,  1.000000], [ 0.346012, -0.938230, -0.000000]],  # 16 RightShoulder
    [[ 1.000000,  0.000090, -0.000000], [ 0.000000, -0.000000,  1.000000], [ 0.000090, -1.000000, -0.000000]],  # 17 RightArm
    [[ 1.000000, -0.000097, -0.000000], [ 0.000000, -0.000000,  1.000000], [-0.000097, -1.000000, -0.000000]],  # 18 RightForeArm
    [[ 1.000000, -0.000101,  0.000052], [-0.000034,  0.168695,  0.985669], [-0.000109, -0.985668,  0.168694]],  # 19 RightHand
    [[ 1.000000, -0.000101,  0.000052], [-0.000034,  0.168695,  0.985669], [-0.000109, -0.985668,  0.168694]],  # 20 RightHandThumbEnd
    [[ 1.000000, -0.000101,  0.000052], [-0.000034,  0.168695,  0.985669], [-0.000109, -0.985668,  0.168694]],  # 21 RightHandMiddleEnd
    [[ 0.000000,  0.000000,  1.000000], [-0.999828,  0.018573,  0.000000], [-0.018573, -0.999828,  0.000000]],  # 22 LeftLeg
    [[ 0.000000,  0.000000,  1.000000], [-0.996607,  0.082308,  0.000000], [-0.082308, -0.996607,  0.000000]],  # 23 LeftShin
    [[ 0.000000,  0.000000,  1.000000], [-0.357160, -0.934044,  0.000000], [ 0.934044, -0.357159,  0.000000]],  # 24 LeftFoot
    [[-0.001416,  0.000411,  0.999999], [-0.278932, -0.960311, -0.000000], [ 0.960310, -0.278931,  0.001475]],  # 25 LeftToeBase
    [[ 0.000000,  0.000000,  1.000000], [ 0.999828, -0.018574,  0.000000], [ 0.018574,  0.999828,  0.000000]],  # 26 RightLeg
    [[ 0.000000,  0.000000,  1.000000], [ 0.996607, -0.082308,  0.000000], [ 0.082308,  0.996607,  0.000000]],  # 27 RightShin
    [[-0.000000, -0.000000,  1.000000], [ 0.357159,  0.934044,  0.000000], [-0.934044,  0.357159, -0.000000]],  # 28 RightFoot
    [[-0.001417,  0.000412,  0.999999], [ 0.278935,  0.960310,  0.000000], [-0.960309,  0.278934, -0.001476]],  # 29 RightToeBase
], dtype=np.float32)

# Default standing hip height in SOMA meters (Y coordinate of Hips in canonical T-pose).
SOMA_DEFAULT_HIP_HEIGHT = 1.012816

# Official NVIDIA MotionBricks ONNX model downloads (NVIDIA Open Model Agreement).
MODEL_VARIANTS = {
    "fp16": {
        "label": "SOMA Mixed FP16 (Recommended, ~380 MB)",
        "filename": "mmm_v6_soma_fp16.onnx",
        "url": "https://media.githubusercontent.com/media/NVlabs/motionbricks/main/motionbricks/assets/onnx/soma/mmm_v6_soma_fp16.onnx",
        "size_bytes": 380327058,
        "sha256": "6c9f78e23decbda8e1cfd1b0cc96980ea4b24b3ca2c808d03b058f48f82fc9ef",
    },
    "fp32": {
        "label": "SOMA Full FP32 (~758 MB)",
        "filename": "mmm_v6_soma_fp32.onnx",
        "url": "https://media.githubusercontent.com/media/NVlabs/motionbricks/main/motionbricks/assets/onnx/soma/mmm_v6_soma_fp32.onnx",
        "size_bytes": 757864273,
        "sha256": "856419dc72aeb14e591eebf4dd0ea05734a2506ddb00bcd39dd6dac2ad60f4fb",
    },
}
