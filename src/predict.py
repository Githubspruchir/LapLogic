from __future__ import annotations

import argparse
from datetime import datetime
from typing import Optional, Tuple, List
from pathlib import Path
import numpy as np
import pandas as pd
import fastf1
import os

from .data_fetch import load_race_session, basics, maybe_load_qualifying
from .merge_external import merge_all
from .model import FEATURE_COLS, LAPTIME_TARGET_COL
from .config import MODELS_DIR, PROC_DIR, TRACK_INFO_CSV, OVERTAKE_DRS_CSV
from .model_utils import load_latest_bundle, predict_proba_from_bundle

# --- wet/ tyre model & planner (shared) ---
from .wet_model import plan_strategy

# --- strategy generation ---
from .strategies import (
    predict_optimal_stops,
    generate_strategy_candidates,
    rank_strategies,
    StrategyRecommendation
)

# --- RAG (optional) ---
try:
    from .retrieval import rag_suggest
except Exception:
    rag_suggest = None

# --- Monte Carlo simulator (optional) ---
try:
    from .simulator import simulate_strategy_mc
except Exception:
    simulate_strategy_mc = None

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

def _normalize_track(name: str) -> str:
    return ALIASES.get(name.strip(), name.strip())

def _maybe_load_trackinfo() -> pd.DataFrame:
    try:
        return pd.read_csv(TRACK_INFO_CSV)
    except Exception:
        return pd.DataFrame()

def _maybe_load_overtake_drs() -> pd.DataFrame:
    try:
        return pd.read_csv(OVERTAKE_DRS_CSV)
    except Exception:
        return pd.DataFrame()

def _estimate_total_laps(year: int, track: str) -> Optional[int]:
    try:
        s = fastf1.get_session(year, track, "R")
    except Exception:
        s = None
    if s is not None:
        try:
            s.load(telemetry=False, weather=False, laps=True)
            if s.laps is not None and not s.laps.empty and "LapNumber" in s.laps.columns:
                return int(s.laps["LapNumber"].max())
        except Exception:
            pass
    COMMON = {"United States":56,"Bahrain":57,"SaudiArabia":50,"Monaco":78,"Spain":66,"Azerbaijan":51,
              "Austria":71,"GreatBritain":52,"Hungary":70,"Belgium":44,"Netherlands":72,"Italy":53,
              "EmiliaRomagna":63,"Canada":70,"Mexico":71,"Brazil":71,"Singapore":62,"Japan":53,
              "China":56,"Las Vegas":50,"Miami":57,"Qatar":57,"Abu Dhabi":58}
    return COMMON.get(track)

def _lookup_track_degradation(trackinfo: pd.DataFrame, track: str) -> str:
    if trackinfo is not None and not trackinfo.empty:
        for c in trackinfo.columns:
            if "event" in c.lower() or "track" in c.lower() or "name" in c.lower():
                matches = trackinfo[trackinfo[c].astype(str).str.strip().str.lower() == track.lower()]
                if not matches.empty:
                    for dcol in trackinfo.columns:
                        if "degrad" in dcol.lower():
                            val = str(matches.iloc[0][dcol]).strip().title()
                            if val in {"Low","Medium","High"}:
                                return val
    return "Medium"

def _lookup_pit_loss(trackinfo: pd.DataFrame, track: str) -> float:
    if trackinfo is not None and not trackinfo.empty:
        for c in trackinfo.columns:
            if "event" in c.lower() or "track" in c.lower() or "name" in c.lower():
                matches = trackinfo[trackinfo[c].astype(str).str.strip().str.lower() == track.lower()]
                if not matches.empty:
                    for pcol in trackinfo.columns:
                        if "pit" in pcol.lower() and "loss" in pcol.lower():
                            val = pd.to_numeric(matches.iloc[0][pcol], errors="coerce")
                            if pd.notna(val):
                                return float(val)
    return 20.0

def _load_laptime_model(models_dir: Path):
    try:
        import joblib
        pattern = "xgb_laptime_*.joblib"
        files = list(models_dir.glob(pattern))
        if not files:
            return None, None
        latest = max(files, key=lambda p: p.stat().st_mtime)
        bundle = joblib.load(latest)
        return latest, bundle
    except Exception:
        return None, None

def _predict_laptime(bundle, X: pd.DataFrame) -> float:
    try:
        import xgboost as xgb
        model = bundle["model"]
        if isinstance(model, xgb.XGBRegressor):
            return float(model.predict(X)[0])
    except Exception:
        pass
    try:
        preds = bundle["model"].predict(X)
        return float(preds[0]) if len(preds) > 0 else 90.0
    except Exception:
        return 90.0

def _attach_track_metadata_row(df: pd.DataFrame, overtake_drs: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if overtake_drs is None or overtake_drs.empty or "EventName" not in out.columns:
        out["OvertakeDifficultyScore"] = out.get("OvertakeDifficultyScore", np.nan)
        out["DRSZones"] = out.get("DRSZones", 0)
        return out
    def _norm(x: pd.Series) -> pd.Series:
        return x.astype(str).str.strip().str.lower()
    od = overtake_drs.copy()
    name_col = None
    for c in od.columns:
        if "event" in c.lower() or "grand" in c.lower() or "track" in c.lower() or "name" in c.lower():
            name_col = c; break
    if name_col is None:
        out["OvertakeDifficultyScore"] = out.get("OvertakeDifficultyScore", np.nan)
        out["DRSZones"] = out.get("DRSZones", 0)
        return out
    ocol = None
    for c in od.columns:
        if "overtake" in c.lower() and ("diff" in c.lower() or "rank" in c.lower() or "score" in c.lower()):
            ocol = c; break
    dzcol = None
    for c in od.columns:
        if "drs" in c.lower() and "zone" in c.lower():
            dzcol = c; break
    od["_k"] = _norm(od[name_col])
    out["_k"] = _norm(out["EventName"])
    if ocol is not None:
        s = pd.to_numeric(od[ocol], errors="coerce")
        if s.dropna().astype(float).apply(float.is_integer).all():
            s_norm = (s - s.min()) / (s.max() - s.min() + 1e-9)
            od["OvertakeDifficultyScore"] = s_norm.clip(0,1)
        else:
            od["OvertakeDifficultyScore"] = s.clip(0,1)
    else:
        od["OvertakeDifficultyScore"] = np.nan
    if dzcol is not None:
        od["DRSZones"] = pd.to_numeric(od[dzcol], errors="coerce").fillna(0).astype(int)
    else:
        od["DRSZones"] = 0
    out = out.merge(od[["_k", "OvertakeDifficultyScore", "DRSZones"]], on="_k", how="left").drop(columns=["_k"])
    return out

def _make_feature_frame_from_inputs(
    year: int,
    track: str,
    grid_pos: int,
    driver_num: str | int,
    trackinfo: pd.DataFrame,
    overtake_drs: pd.DataFrame,
    total_laps_hint: Optional[int] = None
) -> Tuple[pd.DataFrame, int, str]:
    total_laps = _estimate_total_laps(year, track) or total_laps_hint or 56
    deg_label = _lookup_track_degradation(trackinfo, track)

    results = pd.DataFrame({
        "DriverNumber": [str(driver_num)],
        "TeamName": [np.nan],
        "Abbreviation": [np.nan],
        "GridPosition": [grid_pos],
        "QualPos": [grid_pos],
        "BestQTimeSeconds": [np.nan],
        "Season": [year],
        "EventName": [track],
    })
    laps = pd.DataFrame({"DriverNumber": pd.Series(dtype=str),
                         "Time": pd.to_datetime(pd.Series([], dtype="datetime64[ns]"))})
    weather = pd.DataFrame({"Time": pd.to_datetime(pd.Series([], dtype="datetime64[ns]"))})

    df = merge_all(results, laps, weather, season=year, track_id=track)
    df = _attach_track_metadata_row(df, overtake_drs)
    for c in FEATURE_COLS:
        if c not in df.columns:
            df[c] = np.nan
    df["GridPosition"] = grid_pos
    df["QualPos"] = df["QualPos"].fillna(grid_pos)
    return df, total_laps, deg_label

# ---------------- Interactive helpers ----------------

def _ask_int(prompt: str) -> int:
    while True:
        raw = input(prompt).strip()
        try:
            return int(raw)
        except Exception:
            print("Please enter an integer.")

def _ask_str(prompt: str) -> str:
    while True:
        raw = input(prompt).strip()
        if raw:
            return raw

def _ask_optional_int(prompt: str) -> Optional[int]:
    raw = input(prompt).strip()
    if raw == "":
        return None
    try:
        return int(raw)
    except Exception:
        print("Invalid number; leaving empty.")
        return None

def _ask_list(prompt: str, count: int, cast=int) -> List:
    while True:
        raw = input(prompt).strip()
        parts = [p for p in raw.split() if p]
        if len(parts) != count:
            print(f"Expected {count} values, got {len(parts)}. Try again.")
            continue
        try:
            return [cast(p) for p in parts]
        except Exception:
            print("Invalid values, try again.")

# ---------------- CLI/Interactive ----------------

def build_parser():
    p = argparse.ArgumentParser(description="Strategy feasibility & plan (interactive by default).")
    p.add_argument("--year", type=int)
    p.add_argument("--track", type=str)
    p.add_argument("--driver", type=str)
    p.add_argument("--grid", type=int)
    p.add_argument("--target", type=int)
    p.add_argument("--stops", type=int)
    p.add_argument("--auto-stops", action="store_true", help="Automatically predict optimal stops")
    p.add_argument("--show-recommendations", action="store_true", help="Show top 3 strategy recommendations")
    # Rain / SC optional CLI
    p.add_argument("--rain", type=int, choices=[0,1], default=None)
    p.add_argument("--rain-count", type=int, default=None)
    p.add_argument("--rain-laps", type=str, default=None)
    p.add_argument("--rain-durations", type=str, default=None)
    p.add_argument("--rain-classes", type=str, default=None)
    p.add_argument("--sc", type=int, choices=[0,1], default=None)
    p.add_argument("--sc-count", type=int, default=None)
    p.add_argument("--sc-laps", type=str, default=None)
    p.add_argument("--sc-durations", type=str, default=None)
    p.add_argument("--total-laps", type=int, default=None)
    # Monte Carlo
    p.add_argument("--mc", type=int, default=0, help="Number of Monte Carlo sims (0 to skip)")
    return p

def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    # ---- Interactive core ----
    year = args.year if args.year is not None else _ask_int("Year: ")
    track = _normalize_track(args.track) if args.track else _normalize_track(_ask_str("Track (e.g. COTA/United States): "))
    driver = args.driver if args.driver else _ask_str("Driver number: ")
    grid = args.grid if args.grid is not None else _ask_int("Starting position: ")
    target = args.target if args.target is not None else _ask_int("Target position: ")
    
    # ---- Rain inputs ----
    if args.rain is None:
        rain_flag = 1 if _ask_int("Rain? (1 yes / 0 no): ") == 1 else 0
    else:
        rain_flag = int(args.rain)
    rain_windows: List[Tuple[int,int,int]] = []
    if rain_flag == 1:
        if args.rain_count is None:
            n_rain = _ask_int("How many rain events?: ")
            laps = _ask_list("Rain start laps (space-separated): ", n_rain, int)
            durs = _ask_list("Rain durations (laps, space-separated): ", n_rain, int)
            cls  = _ask_list("Rain classes (1=Light 2=Moderate 3=Heavy 4=Violent, space-separated): ", n_rain, int)
        else:
            n_rain = int(args.rain_count)
            laps = [int(x) for x in (args.rain_laps or "").split()]
            durs = [int(x) for x in (args.rain_durations or "").split()]
            cls  = [int(x) for x in (args.rain_classes or "").split()]
            if not (len(laps)==len(durs)==len(cls)==n_rain):
                raise ValueError("Rain lists must match rain-count.")
        for s,d,c in zip(laps,durs,cls):
            rain_windows.append((max(1,s), max(1, s+d-1), int(c)))

    # ---- Safety Car inputs ----
    if args.sc is None:
        sc_flag = 1 if _ask_int("Safety car? (1 yes / 0 no): ") == 1 else 0
    else:
        sc_flag = int(args.sc)
    sc_windows: List[Tuple[int,int]] = []
    if sc_flag == 1:
        if args.sc_count is None:
            n_sc = _ask_int("How many safety cars?: ")
            sc_laps = _ask_list("SC start laps (space-separated): ", n_sc, int)
            sc_durs = _ask_list("SC durations (laps, space-separated): ", n_sc, int)
        else:
            n_sc = int(args.sc_count)
            sc_laps = [int(x) for x in (args.sc_laps or "").split()]
            sc_durs = [int(x) for x in (args.sc_durations or "").split()]
            if not (len(sc_laps)==len(sc_durs)==n_sc):
                raise ValueError("SC lists must match sc-count.")
        for s,d in zip(sc_laps, sc_durs):
            sc_windows.append((max(1,s), max(1, s+d-1)))

    total_laps_override = args.total_laps if args.total_laps and args.total_laps>0 else _ask_optional_int("Total race laps (press Enter to auto-detect): ")

    # Load model & metadata
    model_path, bundle = load_latest_bundle(MODELS_DIR)
    trackinfo = _maybe_load_trackinfo()
    overtake_drs = _maybe_load_overtake_drs()

    # Build feature row
    df_features, total_laps, deg_label = _make_feature_frame_from_inputs(
        year, track, grid, driver, trackinfo, overtake_drs, total_laps_hint=total_laps_override
    )

    # Load lap time model (XGBoost)
    base_lap_time = 90.0
    lt_model_path, lt_bundle = _load_laptime_model(MODELS_DIR)
    if lt_bundle is not None:
        try:
            feat_names = lt_bundle["features"]
            X_lt = df_features[feat_names]
            base_lap_time = _predict_laptime(lt_bundle, X_lt)
            print(f"[INFO] Lap time model: {lt_model_path.name} (predicted: {base_lap_time:.2f}s)")
        except Exception as e:
            print(f"[WARN] Could not predict lap time: {e}")
            base_lap_time = 90.0

    # Get pit loss for track
    pit_loss = _lookup_pit_loss(trackinfo, track)

    # Predict achievability (points proxy)
    feat_names = bundle["features"]
    X = df_features[feat_names]
    p_points = float(predict_proba_from_bundle(bundle, X)[0])

    delta = grid - target
    adj = 0.0
    if rain_windows and delta > 0: adj += 0.04
    if sc_windows and delta > 0:   adj += 0.03
    if   delta >= 6: adj -= 0.06
    elif delta >= 3: adj -= 0.03
    score = max(0.0, min(1.0, p_points + adj))
    thr = 0.6 if delta > 2 else 0.55
    decision = "YES" if score >= thr else "NO"

    # Auto-stop prediction and strategy recommendations
    has_rain = len(rain_windows) > 0
    optimal_stops = predict_optimal_stops(total_laps, deg_label, has_rain, base_lap_time)
    
    show_recommendations = args.show_recommendations
    
    if args.auto_stops:
        stops = optimal_stops
    elif args.stops is not None:
        stops = args.stops
    else:
        print(f"\n[INFO] Recommended stops: {optimal_stops} (range: {max(1,optimal_stops-1)} to {min(4,optimal_stops+1)})")
        override = _ask_optional_int(f"Override (press Enter for {optimal_stops}): ")
        stops = override if override is not None else optimal_stops
        if override is not None:
            show_recommendations = True

    # Generate and rank strategy candidates
    candidates = generate_strategy_candidates(optimal_stops, total_laps, deg_label, rain_windows)
    recommendations = rank_strategies(candidates, base_lap_time, pit_loss, rain_windows, sc_windows, total_laps)

    if show_recommendations and recommendations:
        print("\n[STRATEGY] Top Recommendations:")
        print(f"{'#':<3} {'Stops':<7} {'Compounds':<30} {'Time (s)':<12} {'Delta':<8}")
        print("-" * 65)
        for i, rec in enumerate(recommendations, 1):
            comps_str = " / ".join(rec.compounds)
            print(f"{i:<3} {rec.stops:<7} {comps_str:<30} {rec.total_time:<12.1f} +{rec.delta_from_fastest:<7.1f}")
    elif recommendations:
        print(f"\n[STRATEGY] Using {recommendations[0].stops} stops: {' / '.join(recommendations[0].compounds)}")

    # Use recommended strategy or fallback to plan_strategy
    if recommendations:
        plan = recommendations[0].stints
    else:
        plan = plan_strategy(total_laps=total_laps, pit_stops=stops, deg_label=deg_label,
                           rain_windows=rain_windows, sc_windows=sc_windows)

    # ---- RAG similar races (optional) ----
    rag_info = None
    if rag_suggest is not None:
        try:
            rag_info = rag_suggest(df_features, total_laps, deg_label, k=5)
            if rag_info and rag_info.get("print_lines"):
                print("\n[INFO] Similar past races (RAG):")
                for ln in rag_info["print_lines"]:
                    print("  " + ln)
        except Exception:
            pass

    # Save CSV
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_df = pd.DataFrame(plan, columns=["LapStart","LapEnd","Compound"]) if plan else pd.DataFrame(columns=["LapStart","LapEnd","Compound"])
    out_df.insert(0, "DriverNumber", driver)
    out_df.insert(1, "GridPosition", grid)
    out_df.insert(2, "TargetPosition", target)
    out_df.insert(3, "Achievable", decision)
    out_df.insert(4, "Score", round(float(score), 4))
    out_path = PROC_DIR / f"scenario_{year}_{track}_drv{driver}_{ts}.csv"
    out_df.to_csv(out_path, index=False)

    # Pretty print
    print(f"\n[INFO] Using model: {model_path.name}")
    print(f"[INFO] {year} {track}  Driver {driver}  Grid P{grid} → Target P{target}  Stops={stops}")
    if rain_windows:
        def fmt(win): return f"{win[0]}–{win[1]} (class {win[2]})"
        print(f"[INFO] Rain windows: {', '.join(fmt(w) for w in rain_windows)}")
    if sc_windows:
        print(f"[INFO] SC windows: {', '.join(f'{s}–{e}' for s,e in sc_windows)}")
    print(f"[INFO] Total laps (est.): {total_laps}   Track degradation: {deg_label}")
    print(f"[INFO] Base lap time: {base_lap_time:.2f}s   Pit loss: {pit_loss:.1f}s")
    print(f"\nACHIEVABLE: {decision}   (score={score:.3f})")
    if not out_df.empty:
        print("Strategy suggestion:")
        for _, r in out_df.iterrows():
            print(f"  Lap {int(r['LapStart']):>2}-{int(r['LapEnd']):<2}  {r['Compound']}")
    print(f"\n[OK] Saved strategy → {out_path}")

    # --- Monte Carlo on top 3 recommendations ---
    n_mc = args.mc if args.mc and args.mc > 0 else 0
    if n_mc == 0:
        try:
            run_mc = _ask_int("Run Monte Carlo on recommendations? (1 yes / 0 no): ")
            if run_mc == 1:
                n_mc = _ask_int("Number of simulations (default 200): ")
        except Exception:
            n_mc = 0
    
    if n_mc and simulate_strategy_mc is not None and recommendations:
        print(f"\n[SIM] Running Monte Carlo on {len(recommendations)} strategies...")
        over = float(df_features.get("OvertakeDifficultyScore", np.nan).iloc[0]) if "OvertakeDifficultyScore" in df_features.columns else np.nan
        drs = int(df_features.get("DRSZones", 0).iloc[0]) if "DRSZones" in df_features.columns else 0
        
        print(f"\n{'Strategy':^10} | {'Stops':^6} | {'P(Target)':^10} | {'Mean Time':^12} | {'Std':^8}")
        print("-" * 55)
        
        for i, rec in enumerate(recommendations):
            mc = simulate_strategy_mc(
                total_laps=total_laps,
                plan=rec.stints,
                deg_label=deg_label,
                rain_windows=rain_windows,
                sc_windows=sc_windows,
                grid_pos=grid,
                target_pos=target,
                overtake_score=over,
                drs_zones=drs,
                pit_loss_s=pit_loss,
                base_lap_time_s=base_lap_time,
                n_iter=n_mc,
                seed=42
            )
            comps_str = "/".join(rec.compounds[:2])
            print(f"{i+1:^10} | {rec.stops:^6} | {mc['p_target']:^10.1%} | {mc['race_time_mean']:^10.1f}s | {mc['race_time_std']:^6.2f}s")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
