# src/merge_external.py
from __future__ import annotations

import pandas as pd


def _pick_time_col(df: pd.DataFrame) -> str:
    for c in ("LapStartTime", "Time"):
        if c in df.columns:
            return c
    raise KeyError("No suitable time column found in laps (expected 'LapStartTime' or 'Time').")


def _as_str(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


def merge_all(
    results: pd.DataFrame,
    laps: pd.DataFrame,
    weather: pd.DataFrame,
    season: int | None = None,
    track_id: str | None = None,
) -> pd.DataFrame:
    """
    Merge per-driver aggregates (from laps + weather) back onto race results.
    - Weather joined to laps by nearest time.
    - Per-driver aggregates: lap stats, pit count, weather means/variance.
    - Derived: PitStops_perLap.
    - Joins aggregates to results on DriverNumber.
    - Optionally attaches Season and EventName.
    """
    results = results.copy()
    laps = laps.copy()
    weather = weather.copy()

    # ---------- Normalize keys ----------
    if "DriverNumber" not in results.columns:
        for alt in ("DriverNumber", "DriverNum", "Driver No", "Number"):
            if alt in results.columns:
                results = results.rename(columns={alt: "DriverNumber"})
                break
        else:
            raise KeyError("results is missing 'DriverNumber'.")
    if "DriverNumber" not in laps.columns:
        if "Driver" in laps.columns:
            raise KeyError("laps missing 'DriverNumber' (only 'Driver' present).")
        raise KeyError("laps is missing 'DriverNumber'.")

    results["DriverNumber"] = _as_str(results["DriverNumber"])
    laps["DriverNumber"] = _as_str(laps["DriverNumber"])

    # ---------- Weather → Laps (nearest) ----------
    lap_tcol = _pick_time_col(laps)
    if "Time" not in weather.columns:
        raise KeyError("weather is missing 'Time' column.")

    laps_sorted = laps.sort_values(lap_tcol)
    weather_sorted = weather.sort_values("Time")

    keep_w = [c for c in weather_sorted.columns if c in {
        "Time", "AirTemp", "TrackTemp", "Humidity", "Pressure", "WindSpeed", "WindDirection", "Rainfall"
    }]
    weather_sorted = weather_sorted[keep_w]

    tol = None
    if pd.api.types.is_timedelta64_dtype(laps_sorted[lap_tcol]):
        tol = pd.Timedelta("3min")

    laps_w = pd.merge_asof(
        laps_sorted,
        weather_sorted,
        left_on=lap_tcol,
        right_on="Time",
        direction="nearest",
        tolerance=tol
    )

    # ---------- Per-driver aggregates ----------
    def _exists(col: str) -> bool:
        return col in laps_w.columns

    agg_dict: dict[str, tuple[str, str] | tuple[str, object]] = {}

    if _exists("LapTime"):
        agg_dict["LapTime_min"] = ("LapTime", "min")
        agg_dict["LapTime_mean"] = ("LapTime", "mean")
        agg_dict["LapCount"] = ("LapTime", "count")
    else:
        agg_dict["LapCount"] = ("DriverNumber", "count")

    if _exists("PitOutTime"):
        laps_w["_pit_flag"] = laps_w["PitOutTime"].notna().astype(int)
        agg_dict["PitStops"] = ("_pit_flag", "sum")

    # Weather means + variance
    for col in ("AirTemp", "TrackTemp", "Humidity", "Pressure", "WindSpeed"):
        if _exists(col):
            agg_dict[f"{col}_mean"] = (col, "mean")
            agg_dict[f"{col}_std"] = (col, "std")

    # Stint/Compound (optional modes)
    for col in ("Stint", "Compound", "TyreLife"):
        if _exists(col):
            agg_dict[f"{col}_mode"] = (col, lambda s: s.mode().iloc[0] if not s.mode().empty else pd.NA)

    per_driver = laps_w.groupby("DriverNumber").agg(**agg_dict).reset_index()

    # timedelta → seconds
    for c in list(per_driver.columns):
        if pd.api.types.is_timedelta64_dtype(per_driver[c]):
            per_driver[c] = per_driver[c].dt.total_seconds()

    # Derived: pit intensity
    if "PitStops" in per_driver.columns and "LapCount" in per_driver.columns:
        per_driver["PitStops_perLap"] = per_driver["PitStops"] / per_driver["LapCount"].replace(0, pd.NA)

    merged = results.merge(per_driver, on="DriverNumber", how="left")

    if season is not None:
        merged["Season"] = season
    if track_id is not None:
        merged["EventName"] = track_id

    return merged


__all__ = ["merge_all"]
