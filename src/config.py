from __future__ import annotations
from pathlib import Path

def get_project_root(markers=("pyproject.toml", ".git", "data")) -> Path:
    """
    Find project root by walking up from this file's location until we see
    one of the marker files/folders.
    """
    here = Path(__file__).resolve()
    for parent in (here, *here.parents):
        if any((parent / m).exists() for m in markers):
            return parent
    # Fallback: assume repo root is two levels up: repo/src/config.py -> repo/
    return here.parents[1]

PROJECT_ROOT: Path = get_project_root()

DATA_DIR: Path = PROJECT_ROOT / "data"
UNIVERSE_DIR: Path = DATA_DIR / "universe"
FACTORS_DIR: Path = DATA_DIR / "factors"
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"

def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
