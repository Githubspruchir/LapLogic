# src/predict.py
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd
import fastf1

from .data_fetch import load_race_session, basics, maybe_load_qualifying
from .merge_external import merge_all
from .model import FEATURE_COLS, predict_proba
from .config import MODELS_DIR, PROC_DIR, TRACK_INFO_CSV

# ---------------- Aliases / constants ----------------

ALIASES = {
    "COTA": "United States",
    "Austin": "United States",
    "US": "United States",
    "USA": "United States",
    "AbuDhabi": "Abu Dhabi",
    "LasVegas": "Las Vegas",
    "Baku": "Azerbaijan",
    "Imola": "EmiliaRomagna",
    "Monza": "Italy",
    "Silverstone": "GreatBritain",
}

DRY_COMPOUNDS = ["Soft", "Medium", "Hard"]
WET_COMPOUNDS = ["Inter", "Wet"]

BAD_STATUS_TOKENS = ("DNF", "DNS", "DSQ", "RET")


# ---------------- Utilities ----------------

def _normalize_track(name: str) -> str:
    return ALIASES.get(name.strip(), name.strip())


def _load_latest_model():
    import joblib
    mp = sorted(MODELS_DIR.glob("clf_*.joblib"))
    if not mp:
        raise FileNotFoundError(f"No saved model found in {MODELS_DIR}")
    latest = mp[-1]
    return latest.name, joblib.load(latest)


def _maybe_load_trackinfo() -> pd.DataFrame:
    try:
        df = pd.read_csv(TRACK_INFO_CSV)
        # Expected columns (best-effort): EventName, Difficulty, PitStopLossseconds, Degradation
        return df
    except Exception:
        # Fallback: empty frame
        return pd.DataFrame()


def _estimate_total_laps(year: int, track: str) -> Optional[int]:
    """Try to get total laps from FastF1; fallback to a small map."""
    try:
        s = fastf1.get_session(year, track, "R")
        s.load(telemetry=False, weather=False, laps=True)
        # total laps = leader's max lap number
        if s.laps is not None and not s.laps.empty and "LapNumber" in s.laps.columns:
            return int(s.laps["LapNumber"].max())
    except Exception:
        pass
    # Fallback common totals (approximate; OK for planning)
    COMMON_LAPS = {
        "United States": 56,      # COTA
        "Bahrain": 57,
        "SaudiArabia": 50,
        "Monaco": 78,
        "Spain": 66,
        "Azerbaijan": 51,
        "Austria": 71,
        "GreatBritain": 52,
        "Hungary": 70,
        "Belgium": 44,
        "Netherlands": 72,
        "Italy": 53,
        "EmiliaRomagna": 63,
        "Canada": 70,
        "Mexico": 71,
        "Brazil": 71,
        "Singapore": 62,
        "Japan": 53,
        "China": 56,
        "Las Vegas": 50,
        "Miami": 57,
        "Qatar": 57,
        "Abu Dhabi": 58
    }
    return COMMON_LAPS.get(track)


def _lookup_track_degradation(trackinfo: pd.DataFrame, track: str) -> str:
    """Return 'Low'|'Medium'|'High' degradation label (fallback Medium)."""
    if trackinfo is not None and not trackinfo.empty:
        # Try to find best match in any event-name-like column
        for c in trackinfo.columns:
            if "event" in c.lower() or "track" in c.lower() or "name" in c.lower():
                matches = trackinfo[trackinfo[c].astype(str).str.strip().str.lower() == track.lower()]
                if not matches.empty:
                    for dcol in trackinfo.columns:
                        if "degrad" in dcol.lower():
                            val = str(matches.iloc[0][dcol]).strip().title()
                            if val in {"Low", "Medium", "High"}:
                                return val
    return "Medium"


def _durability_laps(deg_label: str, compound: str) -> int:
    """Very rough base stint lengths by degradation & compound; tuned for planning only."""
    base = {
        "Low":    {"Soft": 20, "Medium": 26, "Hard": 32, "Inter": 18, "Wet": 15},
        "Medium": {"Soft": 16, "Medium": 22, "Hard": 28, "Inter": 15, "Wet": 12},
        "High":   {"Soft": 12, "Medium": 18, "Hard": 24, "Inter": 12, "Wet": 10},
    }
    return base.get(deg_label, base["Medium"]).get(compound, 18)


def _choose_dry_mix(deg_label: str, stints: int) -> List[str]:
    """
    Choose a set of dry compounds for the number of stints.
    Guarantee >=2 distinct compounds; favors harder tires as degradation rises.
    """
    if stints <= 1:
        return ["Medium"]
    if deg_label == "High":
        palette = ["Hard", "Medium", "Hard", "Medium", "Hard"]
    elif deg_label == "Low":
        palette = ["Soft", "Medium", "Soft", "Medium", "Soft"]
    else:
        palette = ["Medium", "Hard", "Medium", "Soft", "Medium"]

    seq = palette[:stints]
    # Ensure at least two different compounds
    if len(set(seq)) == 1 and stints >= 2:
        seq[-1] = "Medium" if seq[0] != "Medium" else "Hard"
    return seq


def _inject_rain(compounds: List[str], rain_start: int, rain_end: int) -> List[Tuple[int, int, str]]:
    """
    Place Inter/Wet segment over [rain_start, rain_end]; keep dry segments around it.
    Returns list of (start_lap, end_lap, compound) with 'Rain' block forced.
    """
    return []  # We'll generate segments holistically in the planner below.


# ---------------- Feature assembly from user inputs ----------------

def _make_feature_frame_from_inputs(
    year: int,
    track: str,
    grid_pos: int,
    driver_num: str | int,
    trackinfo: pd.DataFrame,
    total_laps_hint: Optional[int] = None
) -> Tuple[pd.DataFrame, int, str]:
    """
    Build a one-row (or per-driver) frame with as many model features as we can fill
    from inputs & track metadata; everything else NaN (pipeline will handle).
    Returns (df, total_laps, degradation_label).
    """
    # Try to get a real session (for total laps) but don't fail if not available
    total_laps = _estimate_total_laps(year, track) or total_laps_hint or 56
    deg_label = _lookup_track_degradation(trackinfo, track)

    # Base 'results' skeleton for the chosen driver only
    results = pd.DataFrame({
        "DriverNumber": [str(driver_num)],
        "TeamName": [np.nan],
        "Abbreviation": [np.nan],
        "GridPosition": [grid_pos],
        "QualPos": [grid_pos],           # proxy if quali not known
        "BestQTimeSeconds": [np.nan],    # unknown pre-event
        "Season": [year],
        "EventName": [track],
    })

    # ---- Schema-friendly empties so merge_all() can align & not crash ----
    laps = pd.DataFrame({
        "DriverNumber": pd.Series(dtype=str),
        "Time": pd.to_datetime(pd.Series([], dtype="datetime64[ns]")),
    })

    weather = pd.DataFrame({
        "Time": pd.to_datetime(pd.Series([], dtype="datetime64[ns]")),
        # Optional: add common weather cols if your merge expects them; harmless if unused
        # "AirTemp": pd.Series(dtype=float),
        # "TrackTemp": pd.Series(dtype=float),
        # "Humidity": pd.Series(dtype=float),
        # "Pressure": pd.Series(dtype=float),
        # "WindSpeed": pd.Series(dtype=float),
        # "WindDirection": pd.Series(dtype=float),
        # "Rainfall": pd.Series(dtype=float),
    })

    df = merge_all(results, laps, weather, season=year, track_id=track)

    # Ensure feature columns exist; fill with what we know
    for c in FEATURE_COLS:
        if c not in df.columns:
            df[c] = np.nan
    df["GridPosition"] = grid_pos
    df["QualPos"] = df["QualPos"].fillna(grid_pos)

    return df, total_laps, deg_label


# ---------------- Achievability model (no retrain) ----------------

def _achievability_score(
    model_bundle: dict,
    df_features: pd.DataFrame,
    target_pos: int,
    grid_pos: int,
    rain_prob: float,
    rain_window: Optional[Tuple[int, int]],
    sc_window: Optional[int],
    total_laps: int
) -> Tuple[float, str]:
    """
    Heuristic: if target_pos <= 10, use the model's P(points) as baseline.
    Then nudge +/- for race specifics (rain, SC, big delta).
    If target_pos > 10, blend a simpler heuristic.
    """
    model = model_bundle["model"]
    feat_names = model_bundle["features"]

    # Align features
    for c in feat_names:
        if c not in df_features.columns:
            df_features[c] = np.nan

    # Baseline probability: points (proxy for 'finish <=10')
    p_points = float(predict_proba(model, df_features)[0, 1])

    # Position delta desired
    delta = grid_pos - target_pos  # positive means need to gain places
    # Heuristic adjustments
    adj = 0.0
    # Rain tends to increase variance and opportunity; small positive if chasing
    if rain_window is not None and delta > 0:
        if rain_prob >= 0.8:
            adj += 0.08
        elif rain_prob >= 0.5:
            adj += 0.05
        elif rain_prob >= 0.2:
            adj += 0.03
    # Safety car can compress field; small positive
    if sc_window is not None and delta > 0:
        adj += 0.04

    # Large required delta is hard → small penalty
    if delta >= 6:
        adj -= 0.06
    elif delta >= 3:
        adj -= 0.03

    # If target outside points, use a blended heuristic around grid-relative goals
    if target_pos > 10:
        # Want to avoid being too pessimistic; base on modest improvement likelihood
        base = 0.55 if delta <= 2 else (0.45 if delta <= 4 else 0.35)
        p = 0.5 * p_points + 0.5 * base + adj
    else:
        p = p_points + adj

    # Clamp
    p = max(0.0, min(1.0, p))

    # Decision threshold: slightly optimistic if delta small
    thr = 0.6 if delta > 2 else 0.55
    decision = "YES" if p >= thr else "NO"
    return p, decision


# ---------------- Strategy planner ----------------

def _plan_strategy(
    total_laps: int,
    pit_stops: int,
    deg_label: str,
    rain_prob: float,
    rain_start: Optional[int],
    rain_duration: Optional[int],
) -> List[Tuple[int, int, str]]:
    """
    Build a stint plan with compounds and lap windows.
    - Dry: Soft/Medium/Hard mix based on degradation and #stops
    - Wet: Insert Inter/Wet segment over the rain window
    - Ensure number of stints = pit_stops + 1
    """
    stints_needed = pit_stops + 1

    # Build dry skeleton compounds
    dry_mix = _choose_dry_mix(deg_label, stints_needed)

    # If rain provided, decide Inter vs Wet and insert a weather stint
    rain_segment: Optional[Tuple[int, int, str]] = None
    if rain_start is not None and rain_duration is not None and rain_duration > 0:
        rain_end = min(total_laps, rain_start + rain_duration)
        rain_tyre = "Wet" if rain_prob >= 0.8 else "Inter"
        rain_segment = (rain_start, rain_end, rain_tyre)

    # Estimate base lengths per compound
    base_len = {c: _durability_laps(deg_label, c) for c in DRY_COMPOUNDS + WET_COMPOUNDS}

    segments: List[Tuple[int, int, str]] = []

    if rain_segment is None:
        # Pure dry plan: split total laps proportionally to base durability
        weights = [base_len[c] for c in dry_mix]
        s = sum(weights)
        lengths = [max(6, int(round(total_laps * w / s))) for w in weights]  # min stint length 6 laps
        # Adjust to match exactly
        diff = total_laps - sum(lengths)
        if diff != 0:
            lengths[-1] += diff
        # Build segments
        start = 1
        for comp, L in zip(dry_mix, lengths):
            end = min(total_laps, start + L - 1)
            segments.append((start, end, comp))
            start = end + 1
    else:
        # With rain, split pre-rain / rain / post-rain across dry_mix but inject rain as its own stint
        rs, re, rain_comp = rain_segment

        # Decide how many dry stints before and after rain
        before_laps = max(0, rs - 1)
        after_laps = max(0, total_laps - re)

        # Determine count distribution: keep at least 1 stint for rain
        dry_stints = stints_needed - 1
        if dry_stints <= 0:
            dry_stints = 1  # at least one dry stint somewhere

        # Split dry stints roughly half before, half after
        before_stints = max(0, dry_stints // 2)
        after_stints = max(0, dry_stints - before_stints)
        if before_laps == 0:
            after_stints = dry_stints
        if after_laps == 0:
            before_stints = dry_stints

        # Choose compounds for each side
        dry_compounds = dry_mix  # already length == stints_needed
        # Remove one element to make room for rain stint
        if len(dry_compounds) >= 1:
            dry_compounds.pop(len(dry_compounds)//2)
        # Now we have dry_stints compounds for dry parts
        if len(dry_compounds) < dry_stints:
            # pad if necessary
            dry_compounds += _choose_dry_mix(deg_label, dry_stints - len(dry_compounds))

        dry_before = dry_compounds[:before_stints]
        dry_after = dry_compounds[before_stints:before_stints + after_stints]

        # Allocate lengths proportional to durability on each side
        def alloc(part_laps: int, comps: List[str]) -> List[int]:
            if part_laps <= 0 or not comps:
                return []
            ws = [base_len[c] for c in comps]
            s = sum(ws)
            lens = [max(5, int(round(part_laps * w / s))) for w in ws]
            diff = part_laps - sum(lens)
            if lens:
                lens[-1] += diff
            return lens

        lens_before = alloc(before_laps, dry_before)
        lens_after = alloc(after_laps, dry_after)
        rain_len = rain_duration

        # Build segments: before → rain → after
        start = 1
        for comp, L in zip(dry_before, lens_before):
            end = min(total_laps, start + L - 1)
            segments.append((start, end, comp))
            start = end + 1

        # rain
        if start <= rs:
            if start < rs and segments:
                s0, e0, c0 = segments[-1]
                if rs - 1 >= s0:
                    segments[-1] = (s0, rs - 1, c0)
            start = rs
        end_rain = min(total_laps, start + rain_len - 1)
        segments.append((start, end_rain, rain_comp))
        start = end_rain + 1

        for comp, L in zip(dry_after, lens_after):
            end = min(total_laps, start + L - 1)
            segments.append((start, end, comp))
            start = end + 1

        # If number of stints mismatches, lightly merge/split last dry stint to hit target count
        while len(segments) > stints_needed:
            if len(segments) >= 2:
                a = segments[-2]
                b = segments[-1]
                if a[2] == b[2]:
                    segments[-2] = (a[0], b[1], a[2])
                    segments.pop()
                else:
                    s, e, c = segments[-1]
                    if e - s + 1 > 8:
                        mid = s + (e - s) // 2
                        segments[-1] = (s, mid - 1, c)
                        segments.append((mid, e, c))
                        continue
                    else:
                        segments.pop()
            else:
                break

        while len(segments) < stints_needed:
            s, e, c = segments[-1]
            if e - s + 1 >= 12:
                mid = s + (e - s) // 2
                segments[-1] = (s, mid - 1, c)
                alt = "Medium" if c != "Medium" else ("Hard" if c != "Hard" else "Soft")
                segments.append((mid, e, alt))
            else:
                segments.append((max(1, e - 5), e, "Hard"))
                break

    # Ensure at least two different compounds overall
    uniq = {c for _, _, c in segments if c in DRY_COMPOUNDS + WET_COMPOUNDS}
    if len(uniq) < 2 and len(segments) >= 2:
        for i in range(len(segments) - 1, -1, -1):
            s, e, c = segments[i]
            if c in DRY_COMPOUNDS:
                segments[i] = (s, e, "Medium" if c != "Medium" else "Hard")
                break

    # Clip to race length and ensure continuity
    fixed: List[Tuple[int, int, str]] = []
    cur = 1
    for s, e, c in segments:
        s = max(1, s)
        e = min(total_laps, e)
        if e < s:
            continue
        if s > cur:
            s = cur
        fixed.append((s, e, c))
        cur = e + 1
        if cur > total_laps:
            break
    if fixed and fixed[-1][1] < total_laps:
        s, e, c = fixed[-1]
        fixed[-1] = (s, total_laps, c)

    return fixed


# ---------------- Interactive prompt ----------------

def _prompt_if_none(val: Optional[str], label: str, cast=int):
    if val is not None:
        return val
    while True:
        raw = input(f"{label}: ").strip()
        try:
            return cast(raw) if cast else raw
        except Exception:
            print(f"Invalid {label}, please try again.")


def build_parser():
    p = argparse.ArgumentParser(
        description="Strategy feasibility & plan generator (no retrain). "
                    "Works with unseen seasons/tracks; can use only manual inputs."
    )
    p.add_argument("--year", type=int, help="Season year, e.g. 2025")
    p.add_argument("--track", type=str, help="Event name (aliases ok), e.g. COTA")
    p.add_argument("--driver", type=str, help="Driver car number (e.g. 1, 16)")
    p.add_argument("--grid", type=int, help="Starting grid position (1-based)")
    p.add_argument("--target", type=int, help="Target finishing position (1-based)")
    p.add_argument("--stops", type=int, help="Number of pit stops (stints = stops + 1)")

    # Tri-state flags: 0/1 or None (prompt). Auto-enabled by sub-args.
    p.add_argument("--rain", type=int, choices=[0, 1], default=None,
                   help="Rain expected? 1=yes, 0=no. If omitted, will prompt unless implied by other rain args.")
    p.add_argument("--rain-prob", type=float, default=None, help="Rain probability 0..1 (e.g. 0.6)")
    p.add_argument("--rain-lap", type=int, default=None, help="Lap when rain starts")
    p.add_argument("--rain-duration", type=int, default=None, help="Duration of rain (laps)")

    p.add_argument("--sc", type=int, choices=[0, 1], default=None,
                   help="Safety car expected? 1=yes, 0=no. If omitted, will prompt unless implied by --sc-lap.")
    p.add_argument("--sc-lap", type=int, default=None, help="Lap of safety car trigger")

    p.add_argument("--total-laps", type=int, default=None, help="Override total laps if known")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    # Interactive prompts if missing (core)
    year = args.year or _prompt_if_none(None, "Year", int)
    track = _normalize_track(args.track) if args.track else _normalize_track(_prompt_if_none(None, "Track (e.g. COTA/United States)", str))
    driver = args.driver or _prompt_if_none(None, "Driver number", str)
    grid = args.grid or _prompt_if_none(None, "Starting position", int)
    target = args.target or _prompt_if_none(None, "Target position", int)
    stops = args.stops or _prompt_if_none(None, "Number of pit stops", int)

    # --- Rain handling (tri-state + auto-enable via args) ---
    rain_flag = args.rain
    if rain_flag is None and (args.rain_prob is not None or args.rain_lap is not None or args.rain_duration is not None):
        rain_flag = 1
    if rain_flag is None:
        rain_flag = 1 if _prompt_if_none(None, "Rain? (1 yes / 0 no)", int) == 1 else 0
    rain_flag = bool(rain_flag)

    if rain_flag:
        rain_prob = args.rain_prob if args.rain_prob is not None else float(_prompt_if_none(None, "Rain probability 0..1", float))
        rain_lap = args.rain_lap if args.rain_lap is not None else int(_prompt_if_none(None, "Rain start lap", int))
        rain_dur = args.rain_duration if args.rain_duration is not None else int(_prompt_if_none(None, "Rain duration (laps)", int))
    else:
        rain_prob, rain_lap, rain_dur = 0.0, None, None

    # --- Safety car handling (tri-state + auto-enable via args) ---
    sc_flag = args.sc
    if sc_flag is None and (args.sc_lap is not None):
        sc_flag = 1
    if sc_flag is None:
        sc_flag = 1 if _prompt_if_none(None, "Safety car? (1 yes / 0 no)", int) == 1 else 0
    sc_flag = bool(sc_flag)

    if sc_flag:
        sc_lap = args.sc_lap if args.sc_lap is not None else int(_prompt_if_none(None, "Safety car lap", int))
    else:
        sc_lap = None

    total_laps_override = args.total_laps

    # Load model bundle (latest)
    model_name, bundle = _load_latest_model()

    # Load track metadata (for degradation, pit loss)
    trackinfo = _maybe_load_trackinfo()

    # Build feature row from inputs (no laps required)
    df_features, total_laps, deg_label = _make_feature_frame_from_inputs(
        year, track, grid, driver, trackinfo, total_laps_hint=total_laps_override
    )

    # Compute achievability score
    rain_window = None
    if rain_flag and rain_lap is not None and rain_dur is not None and rain_dur > 0:
        rain_window = (rain_lap, min(total_laps, rain_lap + rain_dur))

    score, decision = _achievability_score(
        bundle, df_features, target_pos=target, grid_pos=grid,
        rain_prob=rain_prob or 0.0,
        rain_window=rain_window,
        sc_window=(sc_lap if sc_flag else None),
        total_laps=total_laps
    )

    # Plan strategy
    plan = _plan_strategy(
        total_laps=total_laps,
        pit_stops=stops,
        deg_label=deg_label,
        rain_prob=rain_prob or 0.0,
        rain_start=(rain_lap if rain_flag else None),
        rain_duration=(rain_dur if rain_flag else None),
    )

    # Ensure PROC_DIR exists before writing
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    # Save output CSV
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = PROC_DIR / f"scenario_{year}_{track}_drv{driver}_{ts}.csv"
    out_df = pd.DataFrame(plan, columns=["LapStart", "LapEnd", "Compound"])
    out_df.insert(0, "DriverNumber", driver)
    out_df.insert(1, "GridPosition", grid)
    out_df.insert(2, "TargetPosition", target)
    out_df.insert(3, "Achievable", decision)
    out_df.insert(4, "Score", round(float(score), 4))
    out_df.to_csv(out_path, index=False)

    # Pretty print
    print(f"\n[INFO] Using model: {model_name}")
    print(f"[INFO] {year} {track}  Driver {driver}  Grid P{grid} → Target P{target}  Stops={stops}")
    if rain_flag:
        print(f"[INFO] Rain: prob={rain_prob:.2f}  laps {rain_lap}–{(rain_lap or 0)+(rain_dur or 0)}")
    if sc_flag:
        print(f"[INFO] Safety Car: lap {sc_lap}")
    print(f"[INFO] Total laps (est.): {total_laps}   Track degradation: {deg_label}")

    print(f"\nACHIEVABLE: {decision}   (score={score:.3f})")
    print("Strategy suggestion:")
    for (s, e, comp) in plan:
        print(f"  Lap {s:>2}-{e:<2}  {comp}")

    print(f"\n[OK] Saved strategy → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
