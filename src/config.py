from __future__ import annotations
from pathlib import Path


# -----------------------------------------------------------
# Project Root (repo/)
# -----------------------------------------------------------
# Assumes this file is located at:
# repo/src/config.py
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]


# -----------------------------------------------------------
# Data Directories
# -----------------------------------------------------------
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"


# -----------------------------------------------------------
# Subdirectories (optional but recommended)
# -----------------------------------------------------------
UNIVERSE_DIR: Path = RAW_DIR / "universe"
FACTORS_DIR: Path = RAW_DIR / "factors"


# -----------------------------------------------------------
# Utility: ensure directories exist
# -----------------------------------------------------------
def ensure_dirs() -> None:
    """
    Create essential directories if they don't exist.
    Safe to call multiple times.
    """
    for path in [DATA_DIR, RAW_DIR, PROCESSED_DIR]:
        path.mkdir(parents=True, exist_ok=True)