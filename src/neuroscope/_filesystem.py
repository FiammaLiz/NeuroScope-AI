"""Small filesystem compatibility helpers shared by persistent stores."""

from __future__ import annotations

import os
from pathlib import Path


def windows_long_path(path: str | Path) -> Path:
    """Return an extended-length absolute path on Windows, unchanged elsewhere."""
    if os.name != "nt":
        return Path(path)
    value = os.path.abspath(os.fspath(path))
    if value.startswith("\\\\?\\"):
        return Path(value)
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)
