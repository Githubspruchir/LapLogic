from __future__ import annotations
from pathlib import Path
import os

import fastf1
import pandas as pd
from .config import FASTF1_CACHE_DIR

def _resolve_cache_dir(path_str: str) -> str:
    if not path_str:
        raise ValueError("FASTF1_CACHE_DIR is empty; check src/config.py")
    expanded = os.path.expandvars(os.path.expanduser(path_str))
    Path(expanded).mkdir(parents=True, exist_ok=True)
    return expanded

# Enable FastF1 cache (first run may be slower)
_CACHE_DIR = _resolve_cache_dir(FASTF1_CACHE_DIR)
fastf1.Cache.enable_cache(_CACHE_DIR)

def load_race_session(year: int, gp_name: str):
    """Load the Race (R) session with weather & laps."""
    s = fastf1.get_session(year, gp_name, "R")
    s.load(telemetry=False, weather=True, laps=True)
    return s

def maybe_load_qualifying(year: int, gp_name: str):
    try:
        q = fastf1.get_session(year, gp_name, "Q")
        q.load(telemetry=False, weather=False, laps=False)
        return q
    except Exception:
        return None

def basics(session) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (results, laps, weather)."""
    results = session.results.copy()
    laps = session.laps.copy()
    weather = session.weather_data.copy()
    return results, laps, weather
