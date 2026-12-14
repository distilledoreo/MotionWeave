# MotionWeave — Free, Customizable Local AI Motion In-Betweening, 3D Image-to-Pose & LLM Text-to-Pose for Blender

**MotionWeave** is a free, open-source Blender extension / add-on combining:

1. **Local AI Motion In-Betweening** powered by **NVIDIA MotionBricks (SOMA)** on **ONNX Runtime** (~50 ms per transition on CPU — no GPU required).
2. **One-Click Quick Keyframing** — key all mapped body bones in one click without touching facial/prop rigs, **Key & Step +Nf** to block poses fast, jump directly between user keys (`Prev` / `Next`), delete a key pose, or reset body pose cleanly.
3. **Bundled Visual Pose Library + Instant Offline 3D Image-to-Pose** powered by **MediaPipe BlazePose 3D ONNX** (**~5.6 MB, ~15–30 ms on CPU**, Apache 2.0) — browse **13 royalty-free, commercial-use-friendly studio pose photos** (26 directional variations with **Mirror L/R**) right inside Blender's sidebar, point to your own **Custom Pose Folder**, or pick any single reference photo to pose your rig in one click.
4. **Copy/Paste LLM Pose Tools & Offline Parametric Presets** — one-click **Copy System Prompt**, **Copy Current Pose**, and **Paste Pose JSON** for ChatGPT, Claude, or Gemini web chat (zero API keys), plus 7 offline parametric presets and **Mirror Pose (L/R)**.

---

## Key Features

### 1. Local AI Motion In-Betweening (NVIDIA MotionBricks SOMA)
- Runs 100% locally via `onnxruntime` (~45–60 ms per transition on CPU; optional CUDA / DirectML / CoreML).
- One-click download for NVIDIA's official **Mixed FP16 (~380 MB, recommended)** or **Full FP32 (~758 MB)** SOMA ONNX checkpoints with automatic SHA-256 verification.
- **Non-destructive keyframe workflow:** Never overwrites your user key poses. AI frames are tagged distinctly (`GENERATED` in Blender 4.1+, `JITTER` green diamond in Blender 3.6–4.0) so **Clear Generated** removes only AI frames, and **Lock Frame** promotes any AI frame to a permanent user keyframe.
- **Customizable timing & physics:** **Fit to Keyframes** (keeps exact beats and auto-chains long spans > 2s) or **AI Natural Pacing** (`AI_AUTO`), Token Range (`6–16`), Momentum Chaining vs. Static Start, Endpoint Lock curve (`Smoothstep` / `Linear` / `Smootherstep`), AI **Floor Contact Clamp**, and **Keyframe Step** (bake on 1s, 2s, etc.).

### 2. Visual Pose Library & Instant Local 3D Image-to-Pose (BlazePose 3D — 5.6 MB)
- **Bundled Visual Pose Library (Royalty-Free, Commercial-Use Friendly):** Includes **13 uniform studio full-body reference photos** (`conf=1.000` on BlazePose 3D) organized across 4 categories (*Standing, Walk / Run / Jump, Action & Combat, Crouch & Sit*), browsable directly as visual thumbnails in Blender's N-Panel with **Apply Pose**, **Apply & +Nf**, **Mirror L/R** (26 directional poses), and **Auto-Ground** toggles.
- **Custom Pose Folder:** Point `Custom Dir` to any local folder of `.jpg`/`.png`/`.webp` reference photos to browse and apply your own pose library in the same thumbnail gallery.
- Uses `pose_estimation_mediapipe_2023mar.onnx` (~5.6 MB, Apache 2.0, SHA-256 verified) on the exact same `onnxruntime` CPU engine — **~15–30 ms per photo**, with automatic 2nd-pass tight person cropping for wide shots.
- Solves all 33 metric 3D world landmarks into clean, twist-stable SOMA rotations (using elbow/knee 3D bend-plane alignment) and grounds the character's shoes directly onto `z = 0`.
- Works directly on **SOMA, Sophia / Studio FK, Mixamo, Rigify, Auto-Rig Pro, VRM, Unreal Mannequin, and custom rigs**.

### 3. Frontier LLM Copy/Paste Posing & Offline Pose Library
- **Copy/Paste Workflow (Zero API Key):** Click **Copy System Prompt**, paste into ChatGPT / Claude / Gemini, copy its JSON response, and click **Paste Pose JSON at Current Frame**. Click **Copy Current Pose** to send your rig's pose JSON back for iterative refinement.
- **Anatomical Solver + Offline Pose Library:** Enforces human joint limits, rig-native auto-grounding, 7 zero-AI presets (*Relaxed Stand, Athletic Ready, Low Stealth Crouch, Martial Arts Guard, Friendly Wave, Airborne Jump, Seated Pose*) + **Mirror Pose (L/R)**.

### 4. Built-In SOMA Rig & Universal Retargeting
- **Create SOMA Rig** (+ optional proxy mannequin mesh) and **Demo Poses** (frames 1, 35, 70) to test in 10 seconds.
- Auto-detection, proportional height scaling, **rig-native auto-grounding** (handles adult, child, stylized, or giant rigs accurately), and **automatic A-pose arm compensation** for:
  - **SOMA** (native 30-joint)
  - **Mixamo** (including `0.01`-scaled FBX imports)
  - **Rigify** (FK Controls & DEF/Metarig)
  - **Studio FK (`RIG_*_ctr`)** custom studio control rigs (`RIG_root_ctr`, `ArmUp_fk.L`, `LegUp_fk.L`, etc.)
  - **Auto-Rig Pro (`c_*_fk`)**
  - **VRM / Unity Humanoid** & **Unreal Mannequin**
- **Smart IK/FK Auto-Probing:** Automatically detects whether `0.0` or `1.0` activates FK on `IK_FK` / `ik_fk` / `ik_fk_switch` / `fk_ik` limb controllers by inspecting driven constraints.
- **Constraint-Aware `convert_space()` Solver:** Automatically handles `use_inherit_rotation = False`, `Child Of`, `Copy Rotation`, and `MCH` helper bones while keeping the fast analytical path for unconstrained rigs.
- Editable 30-joint **Bone Mapping** panel with **Save/Load JSON** for any custom skeleton.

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
   - *(Optional)* Under **Image-to-Pose & Text-to-Pose**, click **Download BlazePose 3D (~5.6 MB)** for instant local Image-to-Pose.

---

## Project Structure (Easy to Customize)

| File | Responsibility |
| --- | --- |
| `motion_weave/soma_constants.py` | Official 30-joint SOMA hierarchy, offsets, T-pose rotation matrices, ONNX download metadata |
| `motion_weave/soma_math.py` | Pure-NumPy quaternion/6D/SLERP math, FK, endpoint blending, floor-contact clamping |
| `motion_weave/inference.py` | MotionBricks ONNX Runtime session manager, SOMA tensor encode/decode, single-shot & chained spans |
| `motion_weave/blazepose_3d.py` | MediaPipe BlazePose 3D ONNX (~5.6 MB) inference, 2-pass auto-crop, 33-landmark 3D-to-SOMA solver |
| `motion_weave/pose_gallery.py` & `pose_library/` | Bundled royalty-free studio pose reference photos, `manifest.json`, custom folder scanner & thumbnail previews |
| `motion_weave/anatomical_pose.py` | Copyable LLM system prompt, anatomical JSON ↔ SOMA solver, auto-grounding, offline pose presets |
| `motion_weave/rig_presets.py` | Built-in bone presets (SOMA, Mixamo, Rigify, Studio FK, Auto-Rig Pro, VRM, UE) & JSON export/import |
| `motion_weave/retargeter.py` | Bidirectional rig calibration, smart IK/FK probing, constraint-aware solver, A-pose & height scaling |
| `motion_weave/soma_rig.py` | Native SOMA armature builder, proxy mannequin, and demo keypose generator |
| `motion_weave/keyframe_ops.py` | Quick Keyframing (`Key Body Pose`, `Key & Step`, `Prev/Next`, `Delete`, `Reset`), MotionBricks generation, retargeting |
| `motion_weave/pose_ops.py` | BlazePose 3D Image-to-Pose, Copy System Prompt, Paste Pose JSON, Offline Presets, Mirror |
| `motion_weave/ui.py` & `preferences.py` | View3D N-Panel UI and Add-on Preferences |

### Development, Tests & Packaging

```bash
# Pure Python math + real MotionBricks ONNX inference tests
python3 tests/test_math_and_onnx.py

# Full headless Blender end-to-end tests (SOMA, Mixamo, Rigify, Studio FK, BlazePose 3D)
blender --factory-startup --background --python tests/test_blender_e2e.py

# Rebuild dist/motion_weave.zip after editing
python3 build_zip.py
```

---

## License

- Extension source code: **MIT License** ([LICENSE](LICENSE)).
- Bundled studio pose reference images (`motion_weave/pose_library/*.jpg`): **CC0-1.0 / MIT** — royalty-free and commercial-use friendly.
- Downloadable NVIDIA MotionBricks SOMA ONNX weights: **NVIDIA Open Model Agreement**.
- Optional downloadable MediaPipe BlazePose 3D ONNX model: **Apache 2.0 License** (OpenCV Zoo / Google MediaPipe).
