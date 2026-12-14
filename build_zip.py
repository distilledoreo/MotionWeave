"""Build the installable MotionWeave Blender extension/add-on zip archive."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG_DIR = ROOT / "motion_weave"
OUT_ZIP = ROOT / "dist" / "motion_weave.zip"


def build() -> Path:
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(PKG_DIR.rglob("*")):
            if path.is_dir():
                continue
            if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
                continue
            arcname = path.relative_to(ROOT)
            zf.write(path, arcname)
    size_kb = OUT_ZIP.stat().st_size / 1024.0
    print(f"Built {OUT_ZIP} ({size_kb:.1f} KB)")
    return OUT_ZIP


if __name__ == "__main__":
    build()
