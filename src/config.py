# src/config.py
from __future__ import annotations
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

# Track metadata CSVs (env override supported)
TRACK_INFO_CSV = (
    Path(os.getenv("TRACK_INFO_CSV"))
    if os.getenv("TRACK_INFO_CSV")
    else DATA_DIR / "Track-Difficulty-PitStopLossseconds-Degradation.csv"
)

# Overtake difficulty + DRS zones CSV (env override supported)
OVERTAKE_DRS_CSV = (
    Path(os.getenv("OVERTAKE_DRS_CSV"))
    if os.getenv("OVERTAKE_DRS_CSV")
    else DATA_DIR / "TrackGrandPrix-DifficultyofOvertakingRankEasytoHard-NumberofDRSZones.csv"
)

# Optional driver ratings CSV (not strictly required)
DRIVER_RATINGS_CSV = (
    Path(os.getenv("DRIVER_RATINGS_CSV"))
    if os.getenv("DRIVER_RATINGS_CSV")
    else DATA_DIR / "Driver-OverallRTG-EXP-RAC-AWA-PAC.csv"
)

# ---------- Ensure directories exist ----------
for d in (DATA_DIR, RAW_DIR, PROC_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

__all__ = [
    "FASTF1_CACHE_DIR",
    "ROOT", "DATA_DIR", "RAW_DIR", "PROC_DIR", "MODELS_DIR",
    "TRACK_INFO_CSV", "OVERTAKE_DRS_CSV", "DRIVER_RATINGS_CSV",
]
