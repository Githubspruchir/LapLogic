# src/config.py
import os
from pathlib import Path

# ---------- FastF1 cache ----------
def _default_cache_dir() -> str:
    env = os.getenv("FASTF1_CACHE_DIR")
    if env:
        return os.path.expandvars(os.path.expanduser(env))
    if os.name == "nt":  # Windows
        local = os.getenv("LOCALAPPDATA")
        if local:
            return os.path.join(local, "fastf1", "cache")
    return str(Path.home() / ".cache" / "fastf1")

FASTF1_CACHE_DIR = _default_cache_dir()

# ---------- Project paths ----------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"

# Track metadata CSV (used for degradation & pit loss lookups)
# You can override via env var TRACK_INFO_CSV if needed.
# Example (Windows): set TRACK_INFO_CSV=C:\path\to\Track-...-Degradation.csv
TRACK_INFO_CSV = (
    Path(os.getenv("TRACK_INFO_CSV"))
    if os.getenv("TRACK_INFO_CSV")
    else DATA_DIR / "Track-Difficulty-PitStopLossseconds-Degradation.csv"
)

# ---------- Ensure directories exist (safer for writers like predict.py) ----------
for d in (DATA_DIR, RAW_DIR, PROC_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

__all__ = [
    "FASTF1_CACHE_DIR",
    "ROOT", "DATA_DIR", "RAW_DIR", "PROC_DIR", "MODELS_DIR",
    "TRACK_INFO_CSV",
]
