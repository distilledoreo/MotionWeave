"""Model downloader and ONNX Runtime dependency manager for MotionWeave."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Callable

from .soma_constants import MODEL_VARIANTS

# Official OpenCV Zoo MediaPipe BlazePose 3D ONNX (~5.56 MB, Apache 2.0)
BLAZEPOSE_INFO = {
    "dirname": "blazepose_3d",
    "filename": "pose_estimation_mediapipe_2023mar.onnx",
    "url": "https://huggingface.co/opencv/pose_estimation_mediapipe/resolve/main/pose_estimation_mediapipe_2023mar.onnx",
    "size_bytes": 5_560_000,
    "sha256": "9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f",
}


def default_cache_dir() -> Path:
    """Return a platform-appropriate user cache directory for models and deps."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "motion_weave"


def get_deps_dir(custom_cache_dir: str = "") -> Path:
    """Return a Python-ABI-isolated deps directory (so Blender 4.x Py3.12 and 5.x Py3.13 don't collide)."""
    base = Path(custom_cache_dir).expanduser() if custom_cache_dir.strip() else default_cache_dir()
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    versioned = base / f"deps_{py_tag}"
    legacy = base / "deps"
    if versioned.is_dir():
        return versioned
    # Reuse legacy `deps/` if it already holds binaries matching this Python ABI
    if legacy.is_dir():
        abi_token = f"cpython-{sys.version_info.major}{sys.version_info.minor}"
        abi_win = f"cp{sys.version_info.major}{sys.version_info.minor}"
        capi = legacy / "onnxruntime" / "capi"
        if capi.is_dir() and any(abi_token in p.name or abi_win in p.name for p in capi.iterdir()):
            return legacy
    return versioned


def get_models_dir(custom_cache_dir: str = "") -> Path:
    base = Path(custom_cache_dir).expanduser() if custom_cache_dir.strip() else default_cache_dir()
    return base / "models"


def ensure_deps_on_sys_path(custom_cache_dir: str = "") -> Path:
    """Ensure the isolated deps directory is present on sys.path."""
    deps_dir = get_deps_dir(custom_cache_dir)
    deps_str = str(deps_dir)
    if deps_dir.is_dir() and deps_str not in sys.path:
        sys.path.insert(0, deps_str)
    return deps_dir


def is_onnxruntime_available(custom_cache_dir: str = "") -> tuple[bool, str]:
    """Check if onnxruntime can be imported, returning (ok, version_or_error)."""
    ensure_deps_on_sys_path(custom_cache_dir)
    try:
        import onnxruntime as ort

        return True, getattr(ort, "__version__", "unknown")
    except Exception as exc:
        return False, str(exc)


def resolve_blazepose_model_path(custom_cache_dir: str = "") -> Path | None:
    """Return the local BlazePose 3D ONNX file path if downloaded."""
    candidate = get_models_dir(custom_cache_dir) / BLAZEPOSE_INFO["dirname"] / BLAZEPOSE_INFO["filename"]
    if candidate.is_file() and candidate.stat().st_size > 1_000_000:
        return candidate
    return None


def get_available_providers(custom_cache_dir: str = "") -> list[str]:
    """Return available ONNX Runtime execution providers."""
    ensure_deps_on_sys_path(custom_cache_dir)
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:
        return []


def resolve_model_path(
    variant: str = "fp16",
    custom_model_path: str = "",
    custom_cache_dir: str = "",
) -> Path | None:
    """Find an existing ONNX model file from custom path or cache directory."""
    if custom_model_path and custom_model_path.strip():
        p = Path(custom_model_path).expanduser()
        if p.is_file():
            return p
    models_dir = get_models_dir(custom_cache_dir)
    info = MODEL_VARIANTS.get(variant, MODEL_VARIANTS["fp16"])
    candidate = models_dir / info["filename"]
    if candidate.is_file() and candidate.stat().st_size > 1_000_000:
        return candidate
    # Fallback: check the other variant if present
    for key, other in MODEL_VARIANTS.items():
        if key == variant:
            continue
        alt = models_dir / other["filename"]
        if alt.is_file() and alt.stat().st_size > 1_000_000:
            return alt
    return None


class BackgroundTaskState:
    """Thread-safe progress state for model download and pip installation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.running: bool = False
        self.task_name: str = ""
        self.progress: float = 0.0
        self.message: str = ""
        self.error: str = ""
        self.cancel_requested: bool = False

    def start(self, task_name: str, message: str = "") -> bool:
        with self._lock:
            if self.running:
                return False
            self.running = True
            self.task_name = task_name
            self.progress = 0.0
            self.message = message
            self.error = ""
            self.cancel_requested = False
            return True

    def update(self, progress: float | None = None, message: str | None = None) -> None:
        with self._lock:
            if progress is not None:
                self.progress = max(0.0, min(1.0, float(progress)))
            if message is not None:
                self.message = message

    def finish(self, message: str = "", error: str = "") -> None:
        with self._lock:
            self.running = False
            if error:
                self.error = error
                self.message = f"Failed: {error}"
            else:
                self.progress = 1.0
                self.message = message or "Done."

    def request_cancel(self) -> None:
        with self._lock:
            self.cancel_requested = True

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "running": self.running,
                "task_name": self.task_name,
                "progress": self.progress,
                "message": self.message,
                "error": self.error,
                "cancel_requested": self.cancel_requested,
            }


TASK_STATE = BackgroundTaskState()


def download_model_sync(
    variant: str = "fp16",
    custom_cache_dir: str = "",
    verify_sha256: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """Download the requested MotionBricks SOMA ONNX model synchronously with atomic rename."""
    if variant not in MODEL_VARIANTS:
        raise ValueError(f"Unknown model variant: {variant!r}")
    info = MODEL_VARIANTS[variant]
    models_dir = get_models_dir(custom_cache_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / info["filename"]
    tmp = models_dir / (info["filename"] + ".part")

    expected_size = int(info["size_bytes"])
    req = urllib.request.Request(
        info["url"],
        headers={"User-Agent": "MotionWeave-Blender/1.0"},
    )
    hasher = hashlib.sha256() if verify_sha256 else None
    downloaded = 0

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length") or expected_size)
            with tmp.open("wb") as out_file:
                while True:
                    if cancel_check and cancel_check():
                        raise RuntimeError("Download canceled by user.")
                    chunk = resp.read(1024 * 512)
                    if not chunk:
                        break
                    out_file.write(chunk)
                    if hasher is not None:
                        hasher.update(chunk)
                    downloaded += len(chunk)
                    if progress_cb and total > 0:
                        mb_done = downloaded / 1e6
                        mb_tot = total / 1e6
                        progress_cb(
                            downloaded / total,
                            f"Downloading {info['filename']} ({mb_done:.1f} / {mb_tot:.1f} MB)...",
                        )

        if hasher is not None:
            digest = hasher.hexdigest()
            if digest != info["sha256"]:
                raise RuntimeError(
                    f"SHA-256 mismatch for {info['filename']}: expected {info['sha256'][:12]}..., got {digest[:12]}..."
                )

        shutil.move(str(tmp), str(dest))
        return dest
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def start_model_download_async(
    variant: str = "fp16",
    custom_cache_dir: str = "",
    on_complete: Callable[[Path | None, str], None] | None = None,
) -> bool:
    """Start downloading the ONNX model in a background daemon thread."""
    if not TASK_STATE.start("download_model", f"Starting download ({variant.upper()})..."):
        return False

    def _worker() -> None:
        try:
            path = download_model_sync(
                variant=variant,
                custom_cache_dir=custom_cache_dir,
                verify_sha256=True,
                progress_cb=lambda p, msg: TASK_STATE.update(p, msg),
                cancel_check=lambda: TASK_STATE.snapshot()["cancel_requested"],
            )
            TASK_STATE.finish(message=f"Model ready: {path.name}")
            if on_complete:
                on_complete(path, "")
        except Exception as exc:
            TASK_STATE.finish(error=str(exc))
            if on_complete:
                on_complete(None, str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return True


def download_blazepose_sync(
    custom_cache_dir: str = "",
    verify_sha256: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """Download MediaPipe BlazePose 3D ONNX (~5.56 MB) with SHA-256 verification."""
    bp_dir = get_models_dir(custom_cache_dir) / BLAZEPOSE_INFO["dirname"]
    bp_dir.mkdir(parents=True, exist_ok=True)
    dest = bp_dir / BLAZEPOSE_INFO["filename"]
    tmp = bp_dir / (BLAZEPOSE_INFO["filename"] + ".part")

    req = urllib.request.Request(BLAZEPOSE_INFO["url"], headers={"User-Agent": "MotionWeave-Blender/1.3"})
    hasher = hashlib.sha256() if verify_sha256 else None
    downloaded = 0

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length") or BLAZEPOSE_INFO["size_bytes"])
            with tmp.open("wb") as out_f:
                while True:
                    if cancel_check and cancel_check():
                        raise RuntimeError("Download canceled by user.")
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    if hasher is not None:
                        hasher.update(chunk)
                    downloaded += len(chunk)
                    if progress_cb and total > 0:
                        progress_cb(
                            min(0.99, downloaded / total),
                            f"Downloading BlazePose 3D ({downloaded / 1e6:.1f} / {total / 1e6:.1f} MB)...",
                        )
        if hasher is not None:
            digest = hasher.hexdigest()
            if digest != BLAZEPOSE_INFO["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch for BlazePose 3D ONNX: got {digest[:12]}...")
        shutil.move(str(tmp), str(dest))
        return dest
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def start_blazepose_download_async(
    custom_cache_dir: str = "",
    on_complete: Callable[[Path | None, str], None] | None = None,
) -> bool:
    """Download BlazePose 3D ONNX (~5.6 MB) in a background daemon thread."""
    if not TASK_STATE.start("download_blazepose", "Downloading BlazePose 3D (~5.6 MB)..."):
        return False

    def _worker() -> None:
        try:
            path = download_blazepose_sync(
                custom_cache_dir=custom_cache_dir,
                verify_sha256=True,
                progress_cb=lambda p, msg: TASK_STATE.update(p, msg),
                cancel_check=lambda: TASK_STATE.snapshot()["cancel_requested"],
            )
            TASK_STATE.finish(message=f"BlazePose 3D ready ({path.name})!")
            if on_complete:
                on_complete(path, "")
        except Exception as exc:
            TASK_STATE.finish(error=str(exc))
            if on_complete:
                on_complete(None, str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return True


def install_onnxruntime_sync(
    package_name: str = "onnxruntime",
    custom_cache_dir: str = "",
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Install onnxruntime into the isolated cache deps folder using Blender's Python."""
    deps_dir = get_deps_dir(custom_cache_dir)
    deps_dir.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(0.15, f"Installing {package_name} via pip...")

    # Ensure pip exists in Blender's embedded Python if needed
    pkgs = [p for p in package_name.split() if p]
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--upgrade",
        "--target",
        str(deps_dir),
        *pkgs,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # Retry after ensurepip in case Blender's Python lacked pip
        subprocess.run([sys.executable, "-m", "ensurepip"], capture_output=True, text=True)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "pip failed").strip().splitlines()[-1]
            raise RuntimeError(f"pip install {package_name} failed: {err}")

    ensure_deps_on_sys_path(custom_cache_dir)
    if progress_cb:
        progress_cb(0.95, "Verifying onnxruntime import...")
    ok, info = is_onnxruntime_available(custom_cache_dir)
    if not ok:
        raise RuntimeError(f"Installed {package_name} but import failed: {info}")
    return deps_dir


def start_onnxruntime_install_async(
    package_name: str = "onnxruntime",
    custom_cache_dir: str = "",
    on_complete: Callable[[bool, str], None] | None = None,
) -> bool:
    """Install onnxruntime asynchronously in a background daemon thread."""
    if not TASK_STATE.start("install_ort", f"Installing {package_name}..."):
        return False

    def _worker() -> None:
        try:
            install_onnxruntime_sync(
                package_name=package_name,
                custom_cache_dir=custom_cache_dir,
                progress_cb=lambda p, msg: TASK_STATE.update(p, msg),
            )
            ok, ver = is_onnxruntime_available(custom_cache_dir)
            TASK_STATE.finish(message=f"onnxruntime {ver} installed!")
            if on_complete:
                on_complete(ok, ver)
        except Exception as exc:
            TASK_STATE.finish(error=str(exc))
            if on_complete:
                on_complete(False, str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return True


def download_blazepose_sync(
    custom_cache_dir: str = "",
    verify_sha256: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """Download MediaPipe BlazePose 3D ONNX (~5.56 MB) with SHA-256 verification."""
    bp_dir = get_models_dir(custom_cache_dir) / BLAZEPOSE_INFO["dirname"]
    bp_dir.mkdir(parents=True, exist_ok=True)
    dest = bp_dir / BLAZEPOSE_INFO["filename"]
    tmp = bp_dir / (BLAZEPOSE_INFO["filename"] + ".part")

    req = urllib.request.Request(BLAZEPOSE_INFO["url"], headers={"User-Agent": "MotionWeave-Blender/1.3"})
    hasher = hashlib.sha256() if verify_sha256 else None
    downloaded = 0

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length") or BLAZEPOSE_INFO["size_bytes"])
            with tmp.open("wb") as out_f:
                while True:
                    if cancel_check and cancel_check():
                        raise RuntimeError("Download canceled by user.")
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    if hasher is not None:
                        hasher.update(chunk)
                    downloaded += len(chunk)
                    if progress_cb and total > 0:
                        progress_cb(
                            min(0.99, downloaded / total),
                            f"Downloading BlazePose 3D ({downloaded / 1e6:.1f} / {total / 1e6:.1f} MB)...",
                        )
        if hasher is not None:
            digest = hasher.hexdigest()
            if digest != BLAZEPOSE_INFO["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch for BlazePose 3D ONNX: got {digest[:12]}...")
        shutil.move(str(tmp), str(dest))
        return dest
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def start_blazepose_download_async(
    custom_cache_dir: str = "",
    on_complete: Callable[[Path | None, str], None] | None = None,
) -> bool:
    """Download BlazePose 3D ONNX (~5.6 MB) in a background daemon thread."""
    if not TASK_STATE.start("download_blazepose", "Downloading BlazePose 3D (~5.6 MB)..."):
        return False

    def _worker() -> None:
        try:
            path = download_blazepose_sync(
                custom_cache_dir=custom_cache_dir,
                verify_sha256=True,
                progress_cb=lambda p, msg: TASK_STATE.update(p, msg),
                cancel_check=lambda: TASK_STATE.snapshot()["cancel_requested"],
            )
            TASK_STATE.finish(message=f"BlazePose 3D ready ({path.name})!")
            if on_complete:
                on_complete(path, "")
        except Exception as exc:
            TASK_STATE.finish(error=str(exc))
            if on_complete:
                on_complete(None, str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return True
