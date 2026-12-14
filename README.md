# MotionWeave — Free, Customizable Local AI Motion In-Betweening + Built-In Text & Image-to-Pose for Blender

**MotionWeave** is a free, open-source Blender extension / add-on combining:

1. **Local AI Motion In-Betweening** powered by **NVIDIA MotionBricks (SOMA)** on **ONNX Runtime** (~50 ms per transition on CPU — no GPU required).
2. **Built-In Offline Text-to-Pose & Image-to-Pose** powered by **LiquidAI/LFM3-VL-2B-ONNX** running directly inside Blender on the exact same `onnxruntime` CPU engine (no PyTorch, no Ollama, no API key required) — plus one-click **Copy System Prompt / Paste Pose JSON** for frontier web chats (ChatGPT, Claude, Gemini), optional direct API/Ollama support, and an **Offline Pose Library**.

---

## Key Features

### 1. Local AI Motion In-Betweening (NVIDIA MotionBricks SOMA)
- Runs 100% locally via `onnxruntime` (~45–60 ms per transition on CPU; optional CUDA / DirectML / CoreML).
- One-click download for NVIDIA's official **Mixed FP16 (~380 MB, recommended)** or **Full FP32 (~758 MB)** SOMA ONNX checkpoints with automatic SHA-256 verification.
- **Non-destructive keyframe workflow:** Never overwrites your user key poses. AI frames are tagged distinctly (`GENERATED` in Blender 4.1+, `JITTER` green diamond in Blender 3.6–4.0) so **Clear Generated** removes only AI frames, and **Lock Frame** promotes any AI frame to a permanent user keyframe.
- **Customizable timing & physics:** **Fit to Keyframes** (keeps exact beats and auto-chains long spans > 2s) or **AI Natural Pacing** (`AI_AUTO`), Token Range (`6–16`), Momentum Chaining vs. Static Start, Endpoint Lock curve (`Smoothstep` / `Linear` / `Smootherstep`), AI **Floor Contact Clamp**, and **Keyframe Step** (bake on 1s, 2s, etc.).

### 2. Built-In Offline Text-to-Pose & Image-to-Pose (`LiquidAI/LFM3-VL-2B-ONNX`)
- **Built-In Local VLM (One-Click Download, ~1.69 GB):**
  - Runs `decoder_q4.onnx` + `vision_encoder_q8.onnx` directly inside Blender on `onnxruntime` CPU (~19 tok/s, ~10–13s/pose) using prefix KV/conv cache reuse for sub-second prefill.
  - **Pose from Text & Refine Current:** Type a pose description (e.g. *"low stealth crouch looking left, arms out for balance"*) and keyframe your character offline.
  - **Image-to-Pose:** Pick any reference photo, sketch, or screenshot (PNG/JPG/WEBP/EXR/BMP) — LFM3-VL-2B's vision encoder inspects the image and estimates the 3D anatomical pose onto your rig!
  - Optional **Deep Reasoning (`<think>`)** toggle and **Unload RAM** button.
- **Frontier Web Chat Workflow (Copy / Paste — Zero API Key):**
  - Click **Copy System Prompt**, paste into ChatGPT / Claude / Gemini, copy its JSON pose output, and click **Paste Pose JSON at Current Frame**.
  - Click **Copy Current Pose** to send your rig's current pose JSON back for iterative refinement.
- **Direct API / Local Server (Optional):** Also supports **Ollama / LM Studio / OpenAI / OpenRouter**, **Google Gemini API**, and **Anthropic Claude API** via Python stdlib `urllib`.
- **Anatomical Solver + Offline Pose Library:** Enforces human joint limits, auto-grounds the lowest foot onto the floor via FK, and includes 7 zero-AI presets (*Relaxed Stand, Athletic Ready, Low Stealth Crouch, Martial Arts Guard, Friendly Wave, Airborne Jump, Seated Pose*) + **Mirror Pose (L/R)**.

### 3. Built-In SOMA Rig & Universal Retargeting
- **Create SOMA Rig** (+ optional proxy mannequin mesh) and **Demo Poses** (frames 1, 35, 70) to test in 10 seconds.
- Auto-detection, proportional height scaling, **rig-native auto-grounding** (handles adult, child, stylized, or giant rigs accurately), and **automatic A-pose arm compensation** for:
  - **SOMA** (native 30-joint)
  - **Mixamo** (including `0.01`-scaled FBX imports)
  - **Rigify** (FK Controls & DEF/Metarig)
  - **Studio FK (`RIG_*_ctr`)** custom character control rigs (e.g. `RIG_root_ctr`, `ArmUp_fk.L`, `LegUp_fk.L`)
  - **Auto-Rig Pro (`c_*_fk`)**
  - **VRM / Unity Humanoid** & **Unreal Mannequin**
- **Smart IK/FK Auto-Probing:** Automatically detects whether `0.0` or `1.0` activates FK on `IK_FK` / `ik_fk` / `ik_fk_switch` / `fk_ik` limb controllers by inspecting driven constraints.
- **Constraint-Aware `convert_space()` Solver:** Automatically switches from the fast analytical solver to Blender's constraint-aware solver when a rig uses `use_inherit_rotation = False`, `Child Of`, `Copy Rotation`, or `MCH` helper bones.
- Works both for **direct in-place AI generation / Text-to-Pose** on your character rig and **one-click Source → Target retargeting**, plus an editable 30-joint **Bone Mapping** panel with **Save/Load JSON** for any custom skeleton.

---

## Installation

1. Download `motion_weave.zip` from the [Latest Release](https://github.com/distilledoreo/MotionWeave/releases/latest) (or `dist/motion_weave.zip` in this repo).
2. In Blender:
   - **Blender 4.2+:** **Edit → Preferences → Get Extensions → ▾ → Install from Disk...** (or legacy **Add-ons → Install...**).
   - **Blender 3.6 – 4.1:** **Edit → Preferences → Add-ons → Install...**
3. Select `motion_weave.zip` and enable **Animation: MotionWeave — AI Motion In-Betweening**.
4. Open the 3D Viewport sidebar (`N` key) → **MotionWeave** tab:
   - Click **1. Install ONNX Runtime** (one-time local install into your user cache).
   - Click **2. Download SOMA Model (FP16)** (~380 MB) for MotionBricks in-betweening.
   - *(Optional)* Under **Text & Image-to-Pose**, click **Download LFM3-VL-2B (~1.69 GB)** for built-in offline Text-to-Pose and Image-to-Pose.

---

## Project Structure (Easy to Customize)

| File | Responsibility |
| --- | --- |
| `motion_weave/soma_constants.py` | Official 30-joint SOMA hierarchy, offsets, T-pose rotation matrices, ONNX download metadata |
| `motion_weave/soma_math.py` | Pure-NumPy quaternion/6D/SLERP math, FK, endpoint blending, floor-contact clamping |
| `motion_weave/inference.py` | MotionBricks ONNX Runtime session manager, SOMA tensor encode/decode, single-shot & chained spans |
| `motion_weave/local_vlm.py` | Built-in `LiquidAI/LFM3-VL-2B-ONNX` engine (vision patchify, prefix KV/conv cache, Text & Image-to-Pose) |
| `motion_weave/anatomical_pose.py` | Copyable LLM system prompt, anatomical JSON ↔ SOMA solver, auto-grounding, offline pose presets |
| `motion_weave/llm_client.py` | Stdlib HTTP client for Ollama / OpenAI-compatible / Gemini / Anthropic APIs |
| `motion_weave/rig_presets.py` | Built-in bone presets (SOMA, Mixamo, Rigify, VRM, UE) & JSON mapping import/export |
| `motion_weave/retargeter.py` | Bidirectional rig calibration, A-pose compensation, height scaling, analytical keyframing |
| `motion_weave/soma_rig.py` | Native SOMA armature builder, proxy mannequin, and demo keypose generator |
| `motion_weave/keyframe_ops.py` | MotionBricks generation, keyframe management, model setup, and retarget operators |
| `motion_weave/pose_ops.py` | Built-in LFM3 Text/Image-to-Pose, Copy System Prompt, Paste Pose JSON, Offline Presets, Mirror operators |
| `motion_weave/ui.py` & `preferences.py` | View3D N-Panel UI and Add-on Preferences |

### Development, Tests & Packaging

```bash
# Pure Python math + real MotionBricks ONNX inference tests
python3 tests/test_math_and_onnx.py

# Full headless Blender end-to-end tests (SOMA, Mixamo, Rigify, Text-to-Pose, Built-in LFM3-VL-2B)
blender --factory-startup --background --python tests/test_blender_e2e.py

# Rebuild dist/motion_weave.zip after editing
python3 build_zip.py
```

---

## License

- Extension source code: **MIT License** ([LICENSE](LICENSE)).
- Downloadable NVIDIA MotionBricks SOMA ONNX weights: **NVIDIA Open Model Agreement**.
- Optional downloadable LiquidAI/LFM3-VL-2B-ONNX weights: **LFM 1.0 Open License**.
