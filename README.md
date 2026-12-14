# MotionWeave — Free, Customizable AI Motion In-Betweening & Text-to-Pose for Blender

**MotionWeave** is a free, open-source Blender extension / add-on for **local AI motion in-betweening** powered by **NVIDIA MotionBricks (SOMA)** via **ONNX Runtime**, plus an **Anatomical Text-to-Pose** system that lets you block key poses from plain English using any LLM (copy-paste from ChatGPT/Claude/Gemini, direct API, local Ollama, or built-in offline presets).

No subscriptions, no paid add-ons, no cloud lock-in, and fast **~50 ms/span CPU execution**.

---

## Key Features

### 1. Local AI Motion In-Betweening (NVIDIA MotionBricks SOMA)
- Runs 100% locally via `onnxruntime` (~45–60 ms per transition on CPU; optional CUDA / DirectML / CoreML).
- One-click download for NVIDIA's official **Mixed FP16 (~380 MB, recommended)** or **Full FP32 (~758 MB)** SOMA ONNX checkpoints with automatic SHA-256 verification.
- **Non-destructive keyframe workflow:** Never overwrites your user key poses. AI frames are tagged distinctly (`GENERATED` in Blender 4.1+, `JITTER` green diamond in Blender 3.6–4.0) so **Clear Generated** removes only AI frames, and **Lock Frame** promotes any AI frame to a permanent user keyframe.
- **Customizable timing & physics:** **Fit to Keyframes** (keeps exact beats and auto-chains long spans > 2s) or **AI Natural Pacing** (`AI_AUTO`), Token Range (`6–16`), Momentum Chaining vs. Static Start, Endpoint Lock curve (`Smoothstep` / `Linear` / `Smootherstep`), AI **Floor Contact Clamp**, and **Keyframe Step** (bake on 1s, 2s, etc.).

### 2. Text-to-Pose & Offline Pose Library
- **Copy/Paste Workflow (Zero API key required):**
  - Click **Copy System Prompt** in the sidebar and paste it into any frontier LLM chat (**ChatGPT, Claude, Gemini, etc.**).
  - Ask the LLM for any pose (e.g. *"low athletic crouch 1.2m forward, turned 30° left, arms balanced"*), copy its JSON response, and click **Paste Pose JSON at Current Frame** in Blender.
  - Click **Copy Current Pose** to send your rig's current pose JSON back to the LLM for iterative tweaks (*"drop lower and look over right shoulder"*).
- **Direct LLM Integration (Optional):**
  - Call **Local Ollama / LM Studio / llama.cpp**, **OpenAI / OpenRouter**, **Google Gemini**, or **Anthropic Claude** directly from the Blender sidebar via **Generate Pose** and **Refine Current** (uses Python stdlib `urllib` — zero extra packages).
- **Anatomical Solver + Auto-Grounding:**
  - Enforces human anatomical joint limits and automatically grounds the lowest foot onto the floor via FK.
  - Works on **SOMA, Mixamo, Rigify, VRM, Unreal Mannequin, and custom rigs** through the same retargeter.
- **Offline Pose Library:** Built-in presets (*Relaxed Stand, Athletic Ready, Low Stealth Crouch, Martial Arts Guard, Friendly Wave, Airborne Jump, Seated Pose*) + **Mirror Pose (L/R)** with zero LLM required.

### 3. Built-In SOMA Rig & One-Click Retargeting
- **Create SOMA Rig** (+ optional proxy mannequin mesh) and **Demo Poses** (frames 1, 35, 70) to test in 10 seconds.
- Auto-detection, height normalization, and **automatic A-pose arm compensation** for **SOMA**, **Mixamo** (including `0.01`-scaled FBX rigs), **Rigify (FK Controls & DEF/Metarig)** with automatic `IK_FK` switching, **VRM / Unity Humanoid**, and **Unreal Mannequin**.
- Works both for **direct in-place AI generation** on your character rig and **one-click Source → Target retargeting**.
- Editable 30-joint **Bone Mapping** panel with **Save/Load JSON** for custom skeletons.

---

## Installation

1. Download `dist/motion_weave.zip` (from Releases or this repository).
2. In Blender:
   - **Blender 4.2+:** **Edit → Preferences → Get Extensions → ▾ → Install from Disk...** (or legacy **Add-ons → Install...**).
   - **Blender 3.6 – 4.1:** **Edit → Preferences → Add-ons → Install...**
3. Select `motion_weave.zip` and enable **Animation: MotionWeave — AI Motion In-Betweening**.
4. Open the 3D Viewport sidebar (`N` key) → **MotionWeave** tab:
   - Click **1. Install ONNX Runtime** (one-time local install into your user cache).
   - Click **2. Download SOMA Model (FP16)** (downloads NVIDIA's official 380 MB ONNX model once).

---

## Quick Start

1. In **MotionWeave → SOMA Rig & Retargeting**, click **Create SOMA Rig**, then **Demo Poses** (or block poses using **Text-to-Pose** / **Offline Pose Library**).
2. Click **Generate In-Betweens** in the main panel.
3. Press `Spacebar` to play back the AI-generated motion.
4. Click **Clear Generated** to wipe AI frames while keeping your key poses, tweak anything, and regenerate.

---

## Project Structure (Easy to Customize)

| File | Responsibility |
| --- | --- |
| `motion_weave/soma_constants.py` | Official 30-joint SOMA hierarchy, offsets, T-pose rotation matrices, ONNX download metadata |
| `motion_weave/soma_math.py` | Pure-NumPy quaternion/6D/SLERP math, FK, endpoint blending, floor-contact clamping |
| `motion_weave/inference.py` | ONNX Runtime session manager, SOMA tensor encode/decode, single-shot & chained spans |
| `motion_weave/anatomical_pose.py` | Copyable LLM system prompt, anatomical JSON ↔ SOMA solver, auto-grounding, offline pose presets |
| `motion_weave/llm_client.py` | Stdlib HTTP client for Ollama / OpenAI-compatible / Gemini / Anthropic APIs |
| `motion_weave/rig_presets.py` | Built-in bone presets (SOMA, Mixamo, Rigify, VRM, UE) & JSON mapping import/export |
| `motion_weave/retargeter.py` | Bidirectional rig calibration, A-pose compensation, height scaling, analytical keyframing |
| `motion_weave/soma_rig.py` | Native SOMA armature builder, proxy mannequin, and demo keypose generator |
| `motion_weave/keyframe_ops.py` | MotionBricks generation, keyframe management, model setup, and retarget operators |
| `motion_weave/pose_ops.py` | Copy System Prompt, Paste Pose JSON, LLM Text-to-Pose, Offline Presets, Mirror operators |
| `motion_weave/ui.py` & `preferences.py` | View3D N-Panel UI and Add-on Preferences |

### Development, Tests & Packaging

```bash
# Pure Python math + real ONNX inference tests
python3 tests/test_math_and_onnx.py

# Full headless Blender end-to-end tests (SOMA, Mixamo, Rigify, Text-to-Pose)
blender --factory-startup --background --python tests/test_blender_e2e.py

# Rebuild dist/motion_weave.zip after editing
python3 build_zip.py
```

---

## License

- Extension source code: **MIT License** ([LICENSE](LICENSE)).
- Downloadable NVIDIA MotionBricks SOMA ONNX weights: **NVIDIA Open Model Agreement** (https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/).
