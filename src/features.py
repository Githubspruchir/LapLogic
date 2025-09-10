from __future__ import annotations
import math
import pandas as pd

DEG_ORDER = {"low": 0, "medium": 1, "high": 2, "super_high": 3}


def stint_features(laps: pd.DataFrame) -> pd.DataFrame:
    """Compute up to 3 stints per driver: length (laps) and compound one-hots."""
    if not {"Driver", "Stint", "Compound", "LapNumber"}.issubset(laps.columns):
        return pd.DataFrame()

    g = (
        laps.groupby(["Driver", "Stint", "Compound"], as_index=False)["LapNumber"].count()
        .rename(columns={"LapNumber": "stint_len"})
        .sort_values(["Driver", "Stint"])
    )
    g = g[g["Stint"] <= 3]

    rows = []
    for drv, df in g.groupby("Driver"):
        rec = {"driver_code": drv}
        for _, r in df.iterrows():
            s = int(r["Stint"])
            if 1 <= s <= 3:
                rec[f"stint{s}_len"] = int(r["stint_len"])
                comp = str(r["Compound"]).strip().upper()
                for c in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"):
                    rec[f"stint{s}_{c}"] = 1 if comp == c else 0
        rows.append(rec)

    out = pd.DataFrame(rows).fillna(0)
    for s in (1, 2, 3):
        out[f"stint{s}_len"] = out.get(f"stint{s}_len", 0)
        for c in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"):
            col = f"stint{s}_{c}"
            if col not in out.columns:
                out[col] = 0
    return out


def weather_features(weather: pd.DataFrame) -> pd.DataFrame:
    if weather is None or weather.empty:
        return pd.DataFrame({"any_rain": [0], "wet_frac": [0.0], "weather_transitions": [0], "first_rain_lap": [float("nan")]})

    w = weather.copy()
    cols = {c.lower(): c for c in w.columns}
    rain_col = None
    for key in ("rainfall", "rain", "precip", "precipitation"):
        if key in cols:
            rain_col = cols[key]
            break

    if rain_col is None:
        any_rain = 0
        wet_frac = 0.0
    else:
        any_rain = int((w[rain_col] > 0).any())
        wet_frac = float((w[rain_col] > 0).mean())

    transitions = 0
    if rain_col is not None:
        r = (w[rain_col] > 0).astype(int)
        transitions = int((r.diff().abs().fillna(0) > 0).sum())

    return pd.DataFrame({
        "any_rain": [any_rain],
        "wet_frac": [wet_frac],
        "weather_transitions": [transitions],
        "first_rain_lap": [float("nan")],
    })


def merge_driver_keys(results: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame()
    if "Abbreviation" in results.columns:
        df["driver_code"] = results["Abbreviation"].astype(str)
    elif "Driver" in results.columns:
        df["driver_code"] = results["Driver"].astype(str)
    else:
        df["driver_code"] = results.index.astype(str)

    if "GridPosition" in results.columns:
        df["grid_pos"] = pd.to_numeric(results["GridPosition"], errors="coerce")
    else:
        df["grid_pos"] = pd.NA

    if "Position" in results.columns:
        df["finish_pos"] = pd.to_numeric(results["Position"], errors="coerce")
    else:
        df["finish_pos"] = pd.NA

    return df