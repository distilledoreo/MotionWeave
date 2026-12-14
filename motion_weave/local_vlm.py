"""Built-in local Vision-Language Model engine (LiquidAI/LFM3-VL-2B-ONNX) on ONNX Runtime.

Runs 100% locally inside Blender using only onnxruntime + tokenizers + numpy
(no PyTorch, no Ollama, no external server, no API key required).
Supports:
- Text-to-Pose (with prefix KV/conv cache reuse for sub-second prefill)
- Image-to-Pose (using LFM3-VL-2B's built-in vision encoder on any reference image)
- Pose Refinement (JSON or visual viewport reference)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .anatomical_pose import extract_json_object
from .model_manager import ensure_deps_on_sys_path

# Compact, balanced 2-example system prompt tailored for 2B ONNX models (~480 tokens)
COMPACT_LOCAL_POSE_PROMPT = (
    "You are a 3D character animator. Output ONLY compact single-line JSON describing one human pose "
    "(no markdown, no explanation, omit zero fields).\n"
    "Neutral 0 deg = standing straight facing forward, legs straight (knee_bend=0), arms hanging straight down at sides, palms inward.\n"
    "Keys & signs (degrees, meters):\n"
    "- root: offset_forward (+fwd), offset_left (+left), facing_yaw (+turn left), hips_height (\"auto\" or meters: stand~0.98, crouch~0.60, jump~1.38)\n"
    "- pelvis: pitch (+lean fwd, -back), roll (+lift left hip), yaw (+twist left)\n"
    "- spine: pitch (+hunch fwd, -arch back), roll (+lean left), yaw (+twist left)\n"
    "- neck_head: pitch (+look down, -look up), roll (+tilt left), yaw (+look left)\n"
    "- left_arm, right_arm (mirrored; + = same anatomical motion on both sides): "
    "clavicle_raise (+shrug up), clavicle_forward (+fwd), shoulder_pitch (+swing arm fwd/up to 175 overhead, -back), "
    "shoulder_abduct (+raise sideways away from body; 90=T-pose, 150=V overhead), shoulder_twist (+outward), "
    "elbow_bend (0..145 +flex), forearm_twist (+palm up), wrist_pitch (+inward), wrist_yaw (+pinky)\n"
    "- left_leg, right_leg (mirrored): hip_pitch (+thigh fwd/lift knee, -back), hip_abduct (+spread out), "
    "hip_twist (+toes out), knee_bend (0..145 +bend back), ankle_pitch (+toes up; flat foot ~ knee_bend-hip_pitch-pelvis.pitch), "
    "ankle_roll (+sole in), toe_bend (+toes up)\n"
    "Keep legs straight (knee_bend:0) for standing poses unless crouching, sitting, walking, or jumping.\n"
    "Example 1 (standing victory arms overhead): "
    "{\"root\":{\"hips_height\":\"auto\"},\"spine\":{\"pitch\":-6},\"neck_head\":{\"pitch\":-12},"
    "\"left_arm\":{\"clavicle_raise\":18,\"shoulder_pitch\":145,\"shoulder_abduct\":35,\"elbow_bend\":12},"
    "\"right_arm\":{\"clavicle_raise\":18,\"shoulder_pitch\":145,\"shoulder_abduct\":35,\"elbow_bend\":12},"
    "\"left_leg\":{\"hip_abduct\":8},\"right_leg\":{\"hip_abduct\":8}}\n"
    "Example 2 (low stealth crouch): "
    "{\"root\":{\"hips_height\":\"auto\"},\"pelvis\":{\"pitch\":20},\"spine\":{\"pitch\":22},\"neck_head\":{\"pitch\":-30},"
    "\"left_arm\":{\"shoulder_pitch\":40,\"shoulder_abduct\":22,\"elbow_bend\":80},"
    "\"right_arm\":{\"shoulder_pitch\":35,\"shoulder_abduct\":22,\"elbow_bend\":85},"
    "\"left_leg\":{\"hip_pitch\":70,\"hip_abduct\":15,\"knee_bend\":105,\"ankle_pitch\":18},"
    "\"right_leg\":{\"hip_pitch\":55,\"hip_abduct\":15,\"knee_bend\":105,\"ankle_pitch\":25}}"
)


def smart_resize_dims(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 65_536,
    max_pixels: int = 320 * 320,
) -> tuple[int, int]:
    """Compute LFM3-VL-compatible (H, W) divisible by 32 within pixel budget."""
    h = max(1, int(height))
    w = max(1, int(width))
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / float(max_pixels))
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / (h * w))
        h_bar = max(factor, math.ceil(h * beta / factor) * factor)
        w_bar = max(factor, math.ceil(w * beta / factor) * factor)
    return int(h_bar), int(w_bar)


def resize_rgb_bilinear(img_rgb: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Pure-NumPy bilinear resize for float32 RGB image (H, W, 3) in [0, 1]."""
    h, w, c = img_rgb.shape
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


def load_image_rgb_float(filepath: str | Path, max_pixels: int = 320 * 320) -> np.ndarray:
    """Load an image file as float32 RGB (H, W, 3) in [0, 1], resized to multiples of 32.

    Uses Blender's built-in bpy.data.images when running inside Blender (supports PNG/JPG/WEBP/EXR/BMP),
    with a fallback to Pillow if running standalone outside Blender.
    """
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
            target_h, target_w = smart_resize_dims(h, w, factor=32, max_pixels=max_pixels)
            if (h, w) != (target_h, target_w):
                img.scale(target_w, target_h)
            # Blender stores pixels bottom-to-top as flat RGBA floats in [0, 1]
            buf = np.empty(target_w * target_h * 4, dtype=np.float32)
            img.pixels.foreach_get(buf)
            rgba = buf.reshape(target_h, target_w, 4)
            # Flip vertically to top-to-bottom RGB
            rgb = np.ascontiguousarray(rgba[::-1, :, :3], dtype=np.float32)
            return np.clip(rgb, 0.0, 1.0)
        finally:
            bpy.data.images.remove(img)
    except ImportError:
        from PIL import Image

        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            target_h, target_w = smart_resize_dims(h, w, factor=32, max_pixels=max_pixels)
            im = im.resize((target_w, target_h), Image.Resampling.BICUBIC)
            return np.asarray(im, dtype=np.float32) / 255.0


def patchify_lfm3_image(img_rgb: np.ndarray) -> np.ndarray:
    """Convert float32 RGB (H, W, 3) in [0, 1] (H, W multiples of 32) to LFM3 vision input.

    Returns:
        float32 array of shape [H//32, W//32, 2, 2, 1536] matching vision_encoder_q8.onnx.
    """
    h, w, _ = img_rgb.shape
    if h % 32 != 0 or w % 32 != 0:
        th, tw = smart_resize_dims(h, w, factor=32, max_pixels=max(h * w, 65_536))
        img_rgb = resize_rgb_bilinear(img_rgb, th, tw)
        h, w, _ = img_rgb.shape

    x = (img_rgb * 2.0 - 1.0).transpose(2, 0, 1)  # (3, H, W)
    gh, gw = h // 16, w // 16
    # (3, gh//2, 2, 16, gw//2, 2, 16) -> (gh//2, gw//2, 2, 2, 3, 16, 16)
    patches = x.reshape(3, gh // 2, 2, 16, gw // 2, 2, 16).transpose(1, 4, 2, 5, 0, 3, 6)
    # Repeat along temporal_patch_size=2 -> (gh//2, gw//2, 2, 2, 3, 2, 16, 16) -> (..., 1536)
    patches = np.repeat(patches[:, :, :, :, :, None, :, :], 2, axis=5)
    return patches.reshape(gh // 2, gw // 2, 2, 2, 1536).astype(np.float32)


class LocalVLMSession:
    """Cached ONNX Runtime inference session for LiquidAI/LFM3-VL-2B-ONNX."""

    def __init__(self) -> None:
        self._model_dir: str = ""
        self._provider_mode: str = ""
        self._num_threads: int = 0
        self._tokenizer = None
        self._vision_sess = None
        self._decoder_sess = None
        self._out_names: list[str] = []
        self._cache_pairs: list[tuple[str, str, str]] = []
        self._sys_cache: dict[str, np.ndarray] | None = None
        self._sys_len: int = 0
        self._eos_id: int = 124900

    def is_loaded(self) -> bool:
        return self._decoder_sess is not None

    def unload(self) -> None:
        self._vision_sess = None
        self._decoder_sess = None
        self._tokenizer = None
        self._sys_cache = None
        self._sys_len = 0
        self._model_dir = ""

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
        preferred = [
            p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider") if p in avail
        ]
        preferred.append("CPUExecutionProvider")
        return preferred

    def ensure_loaded(
        self,
        model_dir: str | Path,
        provider_mode: str = "CPU",
        num_threads: int = 0,
        custom_cache_dir: str = "",
        need_vision: bool = False,
    ) -> None:
        ensure_deps_on_sys_path(custom_cache_dir)
        import onnxruntime as ort
        from tokenizers import Tokenizer

        mdir = Path(model_dir).expanduser().resolve()
        mdir_str = str(mdir)

        if (
            self._decoder_sess is not None
            and self._model_dir == mdir_str
            and self._provider_mode == provider_mode
            and self._num_threads == num_threads
        ):
            if need_vision and self._vision_sess is None:
                self._load_vision(ort, mdir, provider_mode, num_threads)
            return

        tok_path = mdir / "tokenizer.json"
        dec_path = mdir / "decoder_q4.onnx"
        if not tok_path.is_file() or not dec_path.is_file():
            raise FileNotFoundError(
                f"LFM3-VL-2B ONNX files not found in {mdir}. Click 'Download Built-In VLM' first."
            )

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads > 0:
            sess_opts.intra_op_num_threads = num_threads
        providers = self._select_providers(ort, provider_mode)

        self._tokenizer = Tokenizer.from_file(str(tok_path))
        eos = self._tokenizer.token_to_id("<|im_end|>")
        self._eos_id = int(eos) if eos is not None else 124900

        self._decoder_sess = ort.InferenceSession(str(dec_path), sess_options=sess_opts, providers=providers)
        self._out_names = [o.name for o in self._decoder_sess.get_outputs()]
        self._cache_pairs = []
        for inp in self._decoder_sess.get_inputs():
            if inp.name.startswith("past_conv."):
                self._cache_pairs.append((inp.name, f"present_conv.{inp.name.split('.', 1)[1]}", "conv"))
            elif inp.name.startswith("past_key_values."):
                self._cache_pairs.append((inp.name, f"present.{inp.name.split('.', 1)[1]}", "kv"))

        if need_vision:
            self._load_vision(ort, mdir, provider_mode, num_threads)
        else:
            self._vision_sess = None

        self._model_dir = mdir_str
        self._provider_mode = provider_mode
        self._num_threads = num_threads
        self._sys_cache = None
        self._sys_len = 0

    def _load_vision(self, ort, mdir: Path, provider_mode: str, num_threads: int) -> None:
        vis_path = mdir / "vision_encoder_q8.onnx"
        if not vis_path.is_file():
            raise FileNotFoundError(
                f"Vision encoder not found at {vis_path}. Re-run 'Download Built-In VLM' to fetch vision weights."
            )
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads > 0:
            sess_opts.intra_op_num_threads = num_threads
        providers = self._select_providers(ort, provider_mode)
        self._vision_sess = ort.InferenceSession(str(vis_path), sess_options=sess_opts, providers=providers)

    def _ensure_system_prefix_cache(self) -> None:
        """Prefill the compact system prompt once and cache all 35 conv/KV states in RAM."""
        if self._sys_cache is not None:
            return
        sys_str = "<|startoftext|><|im_start|>system\n" + COMPACT_LOCAL_POSE_PROMPT + "<|im_end|>\n"
        sys_ids = self._tokenizer.encode(sys_str, add_special_tokens=False).ids
        init_cache = {
            inp_n: (
                np.zeros((1, 2048, 7), dtype=np.float32)
                if kind == "conv"
                else np.zeros((1, 4, 0, 128), dtype=np.float32)
            )
            for inp_n, _, kind in self._cache_pairs
        }
        empty = np.zeros((0, 2048), dtype=np.float32)
        feed = {
            "input_ids": np.array([sys_ids], dtype=np.int64),
            "attention_mask": np.ones((1, len(sys_ids)), dtype=np.int64),
            "position_ids": np.arange(len(sys_ids), dtype=np.int64)[None, :],
            "image_features": empty,
            "video_features": empty,
            "logits_to_keep": np.array([1], dtype=np.int64),
            **init_cache,
        }
        outs = dict(zip(self._out_names, self._decoder_sess.run(None, feed)))
        self._sys_cache = {inp_n: outs[out_n].copy() for inp_n, out_n, _ in self._cache_pairs}
        self._sys_len = len(sys_ids)

    def _sample_next_token(
        self,
        logits: np.ndarray,
        generated_ids: list[int],
        temperature: float = 0.1,
        repetition_penalty: float = 1.05,
    ) -> int:
        vec = logits.astype(np.float64).copy()
        if repetition_penalty > 1.0 and generated_ids:
            # Apply mild repetition penalty to recently generated tokens
            recent = set(generated_ids[-48:])
            for tid in recent:
                if vec[tid] > 0:
                    vec[tid] /= repetition_penalty
                else:
                    vec[tid] *= repetition_penalty
        if temperature <= 0.02:
            return int(np.argmax(vec))
        vec /= temperature
        vec -= np.max(vec)
        probs = np.exp(vec)
        # Top-k=40 filtering for stability
        top_k = 40
        top_idx = np.argpartition(probs, -top_k)[-top_k:]
        top_p = probs[top_idx]
        top_p /= np.sum(top_p)
        return int(np.random.choice(top_idx, p=top_p))

    def generate_pose(
        self,
        model_dir: str | Path,
        prompt_text: str = "",
        image_rgb: np.ndarray | None = None,
        current_pose: dict[str, Any] | None = None,
        enable_thinking: bool = False,
        temperature: float = 0.0,
        max_new_tokens: int = 420,
        provider_mode: str = "CPU",
        num_threads: int = 0,
        custom_cache_dir: str = "",
    ) -> tuple[dict[str, Any], str, dict[str, float]]:
        """Run built-in LFM3-VL-2B ONNX inference for Text-to-Pose or Image-to-Pose.

        Returns:
            (parsed_pose_dict, raw_text, timing_stats)
        """
        t_start = time.perf_counter()
        need_vision = image_rgb is not None
        self.ensure_loaded(
            model_dir,
            provider_mode=provider_mode,
            num_threads=num_threads,
            custom_cache_dir=custom_cache_dir,
            need_vision=need_vision,
        )
        self._ensure_system_prefix_cache()

        empty = np.zeros((0, 2048), dtype=np.float32)
        img_feats = empty
        img_prefix = ""
        t_vision_ms = 0.0

        if image_rgb is not None:
            t_v0 = time.perf_counter()
            patches = patchify_lfm3_image(image_rgb)
            img_feats = self._vision_sess.run(None, {"pixel_values": patches})[0]
            t_vision_ms = (time.perf_counter() - t_v0) * 1000.0
            img_prefix = "<|vision_start|>" + ("<|image|>" * int(img_feats.shape[0])) + "<|vision_end|>\n"

        # Compose concise user instruction
        clean_prompt = prompt_text.strip()
        if image_rgb is not None and current_pose is not None:
            user_body = (
                f"Current pose JSON: {json.dumps(current_pose, separators=(',', ':'))}\n"
                f"Look at this image and adjust the pose: {clean_prompt or 'Match the pose in the image.'}\n"
                "Return ONLY compact single-line JSON."
            )
        elif image_rgb is not None:
            extra = f" Extra note: {clean_prompt}" if clean_prompt else ""
            user_body = (
                "Estimate the 3D human pose shown in this image (arms, legs, torso, head, crouch vs stand)."
                f"{extra} Return ONLY compact single-line JSON."
            )
        elif current_pose is not None:
            user_body = (
                f"Current pose JSON: {json.dumps(current_pose, separators=(',', ':'))}\n"
                f"Change: {clean_prompt}\n"
                "Return ONLY the updated compact single-line JSON."
            )
        else:
            user_body = f"Pose: {clean_prompt}\nReturn ONLY compact single-line JSON."

        if enable_thinking:
            assistant_prefix = "<|im_start|>assistant\n<think>"
            forced_prefix = ""
            token_budget = max(max_new_tokens, 700)
        else:
            # Force JSON start '{' immediately after empty think block
            assistant_prefix = "<|im_start|>assistant\n<think></think>{"
            forced_prefix = "{"
            token_budget = max_new_tokens

        user_str = "<|im_start|>user\n" + img_prefix + user_body + "<|im_end|>\n" + assistant_prefix
        user_ids = self._tokenizer.encode(user_str, add_special_tokens=False).ids

        cache = {k: v.copy() for k, v in self._sys_cache.items()}
        total_len = self._sys_len + len(user_ids)

        t_pre0 = time.perf_counter()
        feed = {
            "input_ids": np.array([user_ids], dtype=np.int64),
            "attention_mask": np.ones((1, total_len), dtype=np.int64),
            "position_ids": np.arange(self._sys_len, total_len, dtype=np.int64)[None, :],
            "image_features": img_feats,
            "video_features": empty,
            "logits_to_keep": np.array([1], dtype=np.int64),
            **cache,
        }
        outs = dict(zip(self._out_names, self._decoder_sess.run(None, feed)))
        t_prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
        for inp_n, out_n, _ in self._cache_pairs:
            cache[inp_n] = outs[out_n]

        generated: list[int] = []
        next_id = self._sample_next_token(outs["logits"][0, -1], generated, temperature=temperature)

        t_dec0 = time.perf_counter()
        for step in range(token_budget):
            if next_id == self._eos_id:
                break
            generated.append(next_id)

            # Fast early stop on the exact token the JSON object balances its braces
            if not enable_thinking and step >= 10:
                partial = forced_prefix + self._tokenizer.decode(generated, skip_special_tokens=True)
                if partial.count("{") > 0 and partial.count("{") == partial.count("}"):
                    break
            elif enable_thinking and step >= 20 and step % 4 == 0:
                partial = self._tokenizer.decode(generated, skip_special_tokens=True)
                if "</think>" in partial:
                    after = partial.split("</think>", 1)[1]
                    if after.count("{") > 0 and after.count("{") == after.count("}"):
                        break

            total_len += 1
            feed = {
                "input_ids": np.array([[next_id]], dtype=np.int64),
                "attention_mask": np.ones((1, total_len), dtype=np.int64),
                "position_ids": np.array([[total_len - 1]], dtype=np.int64),
                "image_features": empty,
                "video_features": empty,
                "logits_to_keep": np.array([1], dtype=np.int64),
                **cache,
            }
            outs = dict(zip(self._out_names, self._decoder_sess.run(None, feed)))
            for inp_n, out_n, _ in self._cache_pairs:
                cache[inp_n] = outs[out_n]
            next_id = self._sample_next_token(outs["logits"][0, -1], generated, temperature=temperature)

        t_decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        raw_text = forced_prefix + self._tokenizer.decode(generated, skip_special_tokens=True)
        parse_source = raw_text.split("</think>", 1)[-1] if "</think>" in raw_text else raw_text
        parsed = extract_json_object(parse_source)

        stats = {
            "vision_ms": t_vision_ms,
            "prefill_ms": t_prefill_ms,
            "decode_ms": t_decode_ms,
            "total_ms": (time.perf_counter() - t_start) * 1000.0,
            "tokens": float(len(generated)),
            "tok_per_sec": len(generated) / max(t_decode_ms / 1000.0, 1e-4),
        }
        return parsed, raw_text, stats


GLOBAL_VLM_SESSION = LocalVLMSession()
