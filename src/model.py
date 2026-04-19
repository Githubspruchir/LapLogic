# src/model.py
from __future__ import annotations
from typing import List

# Feature set for classification (points/finished/top10)
FEATURE_COLS: List[str] = [
    "QualPos", "BestQTimeSeconds", "GridPosition",
    "DriverPoints_L3", "DriverPoints_L5",
    "DriverAvgFinish_L3", "DriverDNFs_L5",
    "TeamPoints_L3",
    "LapTime_min", "LapTime_mean", "LapCount", "PitStops", "PitStops_perLap",
    "AirTemp_mean", "TrackTemp_mean", "Humidity_mean", "Pressure_mean", "WindSpeed_mean",
    "AirTemp_std",  "TrackTemp_std",  "Humidity_std",  "Pressure_std",  "WindSpeed_std",
    "OvertakeDifficultyScore", "DRSZones",
]

# Feature set for lap time prediction (regression)
LAPTIME_FEATURE_COLS: List[str] = FEATURE_COLS + [
    "StintLength", "CompoundSoft", "CompoundMedium", "CompoundHard",
    "TyreAgeStart", "LapInStint",
]

LAPTIME_TARGET_COL = "LapTimeSeconds"
