"""Visual Pose Library asset loader and Blender thumbnail preview manager for MotionWeave."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import bpy
    import bpy.utils.previews as _bpy_previews
except ImportError:
    bpy = None
    _bpy_previews = None

POSE_LIBRARY_DIR = Path(__file__).resolve().parent / "pose_library"
MANIFEST_PATH = POSE_LIBRARY_DIR / "manifest.json"
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

CATEGORY_ITEMS = [
    ("ALL", "All Poses", "Show all bundled studio poses (plus custom folder images if set)"),
    ("STANDING", "Standing", "Neutral, confident, crossed arms, and thinking poses"),
    ("LOCOMOTION", "Walk / Run / Jump", "Walk stride, sprint, stealth sneak, and airborne leap"),
    ("COMBAT", "Action & Combat", "Boxing guard, forward punch, and superhero landing"),
    ("CROUCH_SIT", "Crouch & Sit", "Low stealth crouch and casual seated pose"),
    ("CUSTOM", "Custom Folder", "Images from your own local reference folder"),
]


@dataclass(frozen=True)
class PoseLibraryEntry:
    pose_id: str
    name: str
    category: str
    path: Path
    description: str
    is_custom: bool = False


_BUNDLED_CACHE: list[PoseLibraryEntry] | None = None
_PREVIEW_COLLECTION: Any = None
# Module-level reference required by Blender's C EnumProperty to prevent string GC corruption.
_ENUM_ITEMS_CACHE: list[tuple[str, str, str, int | str, int]] = []
_CURRENT_ENTRIES_BY_ID: dict[str, PoseLibraryEntry] = {}


def load_bundled_entries(force_reload: bool = False) -> list[PoseLibraryEntry]:
    """Load the bundled royalty-free studio pose manifest from motion_weave/pose_library/."""
    global _BUNDLED_CACHE
    if _BUNDLED_CACHE is not None and not force_reload:
        return list(_BUNDLED_CACHE)

    entries: list[PoseLibraryEntry] = []
    if MANIFEST_PATH.is_file():
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for raw in data.get("poses", []):
            img_path = POSE_LIBRARY_DIR / str(raw.get("filename", ""))
            if not img_path.is_file():
                continue
            entries.append(
                PoseLibraryEntry(
                    pose_id=str(raw["id"]),
                    name=str(raw.get("name", raw["id"])),
                    category=str(raw.get("category", "STANDING")),
                    path=img_path,
                    description=str(raw.get("description", "")),
                    is_custom=False,
                )
            )
    _BUNDLED_CACHE = entries
    return list(entries)


def scan_custom_folder(custom_dir: str) -> list[PoseLibraryEntry]:
    """Scan an optional user folder for additional pose reference images."""
    raw = (custom_dir or "").strip()
    if not raw:
        return []
    if bpy is not None:
        raw = bpy.path.abspath(raw)
    folder = Path(raw).expanduser()
    if not folder.is_dir():
        return []

    entries: list[PoseLibraryEntry] = []
    files = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS),
        key=lambda p: p.name.lower(),
    )
    for idx, img_path in enumerate(files):
        label = img_path.stem.replace("_", " ").replace("-", " ").strip().title() or img_path.name
        entries.append(
            PoseLibraryEntry(
                pose_id=f"custom::{idx}::{img_path.name}",
                name=label,
                category="CUSTOM",
                path=img_path,
                description=f"Custom reference image: {img_path.name}",
                is_custom=True,
            )
        )
    return entries


def get_filtered_entries(category: str = "ALL", custom_dir: str = "") -> list[PoseLibraryEntry]:
    """Return pose library entries matching `category`, optionally including `custom_dir`."""
    bundled = load_bundled_entries()
    custom = scan_custom_folder(custom_dir)

    if category == "CUSTOM":
        return custom
    if category == "ALL":
        return bundled + custom
    return [e for e in bundled if e.category == category]


def register_previews() -> None:
    """Create the Blender preview collection used for thumbnail gallery icons."""
    global _PREVIEW_COLLECTION
    if _bpy_previews is None:
        return
    if _PREVIEW_COLLECTION is None:
        _PREVIEW_COLLECTION = _bpy_previews.new()


def unregister_previews() -> None:
    """Release all loaded Blender thumbnail previews cleanly."""
    global _PREVIEW_COLLECTION
    if _bpy_previews is not None and _PREVIEW_COLLECTION is not None:
        try:
            _bpy_previews.remove(_PREVIEW_COLLECTION)
        except Exception:
            pass
    _PREVIEW_COLLECTION = None
    _ENUM_ITEMS_CACHE.clear()
    _CURRENT_ENTRIES_BY_ID.clear()


def refresh_previews() -> None:
    """Clear cached thumbnails and reload the bundled manifest + custom folder."""
    global _BUNDLED_CACHE
    _BUNDLED_CACHE = None
    if _bpy_previews is not None and _PREVIEW_COLLECTION is not None:
        _PREVIEW_COLLECTION.clear()
    _ENUM_ITEMS_CACHE.clear()
    _CURRENT_ENTRIES_BY_ID.clear()


def _get_or_load_icon_id(img_path: Path) -> int:
    """Lazily load an image thumbnail into Blender's preview collection and return its icon_id."""
    if _bpy_previews is None:
        return 0
    if _PREVIEW_COLLECTION is None:
        register_previews()
    if _PREVIEW_COLLECTION is None:
        return 0

    key = str(img_path.resolve())
    if key not in _PREVIEW_COLLECTION:
        try:
            _PREVIEW_COLLECTION.load(key, key, "IMAGE")
        except Exception:
            return 0
    return int(_PREVIEW_COLLECTION[key].icon_id)


def get_pose_enum_items(self: Any, context: Any) -> list[tuple[str, str, str, int | str, int]]:
    """Dynamic EnumProperty items callback with thumbnail preview icons for template_icon_view."""
    category = getattr(self, "pose_library_category", "ALL") if self is not None else "ALL"
    custom_dir = getattr(self, "custom_pose_library_dir", "") if self is not None else ""
    entries = get_filtered_entries(category=category, custom_dir=custom_dir)

    _CURRENT_ENTRIES_BY_ID.clear()
    items: list[tuple[str, str, str, int | str, int]] = []
    for idx, entry in enumerate(entries):
        _CURRENT_ENTRIES_BY_ID[entry.pose_id] = entry
        icon_id = _get_or_load_icon_id(entry.path)
        items.append((entry.pose_id, entry.name, entry.description, icon_id, idx))

    if not items:
        items.append(("NONE", "No Images Found", "Set a Custom Pose Folder containing .jpg/.png images", "IMAGE_DATA", 0))

    _ENUM_ITEMS_CACHE[:] = items
    return _ENUM_ITEMS_CACHE


def resolve_selected_library_entry(settings: Any) -> PoseLibraryEntry | None:
    """Resolve the currently selected pose library entry from scene settings."""
    pose_id = getattr(settings, "pose_library_item", "")
    if not pose_id or pose_id == "NONE":
        return None
    if pose_id in _CURRENT_ENTRIES_BY_ID:
        entry = _CURRENT_ENTRIES_BY_ID[pose_id]
        if entry.path.is_file():
            return entry

    # Fallback lookup across bundled + custom entries
    custom_dir = getattr(settings, "custom_pose_library_dir", "")
    for entry in get_filtered_entries(category="ALL", custom_dir=custom_dir):
        if entry.pose_id == pose_id and entry.path.is_file():
            return entry
    return None
