# src/train.py
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from typing import Iterable, List, Literal

import numpy as np
import pandas as pd
import fastf1

from .data_fetch import load_race_session, basics, maybe_load_qualifying
from .merge_external import merge_all
from .model import FEATURE_COLS, fit_model, predict_proba
from .config import MODELS_DIR, PROC_DIR

BAD_STATUS_TOKENS = ("DNF", "DNS", "DSQ", "RET")
TargetType = Literal["finished", "points", "top10"]

# ---- BIG fallback list of canonical F1 event names (2018–2024 coverage) ----
CANONICAL_EVENTS = [
    # Middle East
    "Bahrain", "SaudiArabia", "Qatar", "Abu Dhabi", "AbuDhabi", "Sakhir",
    # Europe
    "Spain", "Catalunya", "Monaco", "Azerbaijan", "Baku", "Austria", "Styria",
    "GreatBritain", "Britain", "Silverstone", "Hungary", "Belgium", "Netherlands",
    "Italy", "Monza", "EmiliaRomagna", "Imola", "Tuscany", "Eifel", "Portugal",
    "Turkey", "France", "Germany", "Russia",
    # Americas
    "Canada", "United States", "USA", "Miami", "Austin", "COTA", "Mexico",
    "Brazil", "Sao Paulo", "Las Vegas", "LasVegas",
    # Asia
    "Japan", "Singapore", "China", "Vietnam",
    # Middle East misc aliases already above
]

# Normalize and deduplicate the canonical names
CANONICAL_EVENTS = list(dict.fromkeys(CANONICAL_EVENTS))

# ---------- Helpers ----------
def _ensure_dirs() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

def _derive_target(results: pd.DataFrame, which: TargetType) -> pd.Series:
    r = results.copy()
    if which == "finished":
        if "Status" in r.columns:
            status = r["Status"].astype(str)
            return (~status.str.upper().str.contains("|".join(BAD_STATUS_TOKENS), na=False)).astype(int)
        return pd.Series(1, index=r.index, dtype=int)
    if which == "points":
        if "Points" not in r.columns:
            r["Points"] = 0.0
        return (r["Points"].fillna(0) > 0).astype(int)
    if which == "top10":
        pos_col = "Position" if "Position" in r.columns else "PositionOrder"
        if pos_col not in r.columns:
            return pd.Series(1, index=r.index, dtype=int)
        return (pd.to_numeric(r[pos_col], errors="coerce") <= 10).fillna(False).astype(int)
    raise ValueError(f"Unknown target type: {which}")

def _event_list_for_year(year: int) -> List[str]:
    """Best-effort event discovery for a season; falls back to canonical names if API/schedule fails."""
    try:
        sch = fastf1.get_event_schedule(year, include_testing=False)
        names = sch["EventName"].dropna().astype(str).tolist()
        # Some schedules contain aliases; return unique in order
        return list(dict.fromkeys(names))
    except Exception:
        # Fallback: return a broad canonical set and let build_rowset try/skip
        print(f"[WARN] Schedule fetch failed for {year}; falling back to canonical event list.", flush=True)
        return CANONICAL_EVENTS

# Rolling form cache (driver/team) keyed by DriverNumber/TeamName
class RollingForm:
    def __init__(self, window3: int = 3, window5: int = 5):
        self.win3 = window3
        self.win5 = window5
        self.driver_hist: dict[str, list[dict]] = {}
        self.team_hist: dict[str, list[dict]] = {}

    def _append(self, hist: dict[str, list[dict]], key: str, row: dict):
        hist.setdefault(key, []).append(row)
        if len(hist[key]) > 10:
            hist[key] = hist[key][-10:]

    def features_for_event(self, results: pd.DataFrame) -> pd.DataFrame:
        out = results.copy()
        for c in ["DriverPoints_L3", "DriverPoints_L5", "DriverAvgFinish_L3", "DriverDNFs_L5", "TeamPoints_L3"]:
            out[c] = np.nan

        for idx, r in out.iterrows():
            dno = str(r.get("DriverNumber"))
            team = r.get("TeamName", None)
            # driver
            dh = self.driver_hist.get(dno, [])
            if dh:
                pts = [d.get("Points", 0.0) for d in dh]
                fin = [d.get("FinishPos", np.nan) for d in dh]
                dnf = [1 if str(d.get("Status", "")).upper() in BAD_STATUS_TOKENS else 0 for d in dh]
                out.at[idx, "DriverPoints_L3"] = np.nanmean(pts[-self.win3:]) if pts else np.nan
                out.at[idx, "DriverPoints_L5"] = np.nanmean(pts[-self.win5:]) if pts else np.nan
                out.at[idx, "DriverAvgFinish_L3"] = np.nanmean(fin[-self.win3:]) if fin else np.nan
                out.at[idx, "DriverDNFs_L5"] = np.nansum(dnf[-self.win5:]) if dnf else np.nan
            # team
            if isinstance(team, str):
                th = self.team_hist.get(team, [])
                if th:
                    tpts = [t.get("Points", 0.0) for t in th]
                    out.at[idx, "TeamPoints_L3"] = np.nanmean(tpts[-self.win3:]) if tpts else np.nan
        return out

    def update_after_event(self, results: pd.DataFrame):
        for _, r in results.iterrows():
            dno = str(r.get("DriverNumber"))
            team = r.get("TeamName", None)
            row = {
                "Points": float(r.get("Points", 0.0)) if pd.notna(r.get("Points", np.nan)) else 0.0,
                "FinishPos": float(pd.to_numeric(r.get("Position", r.get("PositionOrder", np.nan)), errors="coerce")),
                "Status": str(r.get("Status", "")),
            }
            self._append(self.driver_hist, dno, row)
            if isinstance(team, str):
                self._append(self.team_hist, team, row)

def _add_qual_grid(results: pd.DataFrame, year: int, track: str) -> pd.DataFrame:
    res = results.copy()
    q = None
    try:
        q = maybe_load_qualifying(year, track)
    except Exception:
        q = None
    if q is not None and hasattr(q, "results"):
        qres = q.results.copy()
        if "DriverNumber" in qres.columns:
            for c in ("Q1", "Q2", "Q3"):
                if c in qres.columns:
                    qres[c] = pd.to_timedelta(qres[c], errors="coerce")
            if any(c in qres.columns for c in ("Q1", "Q2", "Q3")):
                qres["BestQTimeSeconds"] = qres[["Q1", "Q2", "Q3"]].min(axis=1).dt.total_seconds()
            else:
                qres["BestQTimeSeconds"] = np.nan
            qres = qres.rename(columns={"Position": "QualPos"})
            res = res.merge(qres[["DriverNumber", "QualPos", "BestQTimeSeconds"]], on="DriverNumber", how="left")
    if "GridPosition" not in res.columns:
        for alt in ("Grid", "GridPos"):
            if alt in res.columns:
                res = res.rename(columns={alt: "GridPosition"})
                break
        if "GridPosition" not in res.columns:
            res["GridPosition"] = np.nan
    return res

def build_rowset(year: int, track: str, target: TargetType, form: RollingForm) -> pd.DataFrame:
    print(f"[INFO] Loading {year} {track} (Race)...", flush=True)
    session = load_race_session(year, track)
    results, laps, weather = basics(session)

    # Pre-race signals
    results = _add_qual_grid(results, year, track)
    # Rolling form (previous events only)
    results = form.features_for_event(results)

    # Target first
    results = results.copy()
    results["__Target__"] = _derive_target(results, target)

    # Merge capability features
    merged = merge_all(results, laps, weather, season=year, track_id=track)

    keep_id = [c for c in ("DriverNumber", "Abbreviation", "TeamName", "Position", "PositionOrder", "Points",
                           "Season", "EventName") if c in merged.columns]
    keep_feat = [c for c in FEATURE_COLS if c in merged.columns]

    merged = merged.rename(columns={"__Target__": f"__target_{target}__"})
    cols = keep_id + [f"__target_{target}__"] + keep_feat
    merged = merged.loc[:, dict.fromkeys(cols).keys()]

    print(f"[INFO] {year} {track}: shape={merged.shape} features_present={len(keep_feat)}", flush=True)

    # Update rolling caches using the *outcome* of this event for the next events
    form.update_after_event(results)

    return merged

def _collect_chronological(years: Iterable[int], tracks: Iterable[str] | None, target: TargetType) -> list[pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    form = RollingForm(window3=3, window5=5)
    for y in sorted(set(years)):
        if tracks is None or (len(tracks) == 1 and tracks[0].upper() == "ALL"):
            event_names = _event_list_for_year(y)
        else:
            event_names = list(tracks)

        # Respect schedule order when available; otherwise iterate as-is
        for t in event_names:
            try:
                frames.append(build_rowset(y, t, target, form))
            except Exception as e:
                print(f"[WARN] Skipping {y} {t} due to error: {e}", flush=True)
    return frames

def _fit_and_save(train_df: pd.DataFrame, target_col: str, class_weight: str | None, model_name: str) -> str:
    print(f"[INFO] Training on {train_df.shape[0]} rows, {len(FEATURE_COLS)} features…", flush=True)
    model, feats = fit_model(
        train_df.rename(columns={target_col: "___TARGET___"}),
        target_col="___TARGET___",
        class_weight=class_weight,
        model_name=model_name
    )
    proba = predict_proba(model, train_df)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = MODELS_DIR / f"clf_{ts}.joblib"
    csv_path = PROC_DIR / f"train_frame_{ts}.csv"
    proba_path = PROC_DIR / f"train_proba_{ts}.csv"

    import joblib
    bundle = {
        "model": model,
        "features": feats,
        "target": "___TARGET___",
        "original_target_col": target_col,
        "timestamp": ts,
        "sklearn_version": getattr(model, "__module__", "sklearn"),
        "class_weight": class_weight,
        "model_name": model_name,
    }
    joblib.dump(bundle, model_path)
    train_df.to_csv(csv_path, index=False)
    pd.DataFrame(proba).to_csv(proba_path, index=False)

    print(f"[OK] Saved model to: {model_path}")
    print(f"[OK] Saved training frame to: {csv_path}")
    print(f"[OK] Saved train probabilities to: {proba_path}")
    return str(model_path)

# ---------- CLI ----------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train LapLogic model from FastF1 data.")
    p.add_argument("--years", nargs="+", type=int,
                   default=[2018, 2019, 2020, 2021, 2022, 2023, 2024],
                   help="Seasons, e.g., --years 2018 2019 ...")
    p.add_argument("--tracks", nargs="+", type=str, default=["ALL"],
                   help="FastF1 EventName values. Use 'ALL' to include all tracks in each season (with fallback).")
    p.add_argument("--limit", type=int, default=None, help="Train on at most N rows.")
    p.add_argument("--target", type=str, choices=["finished", "points", "top10"], default="points",
                   help="Target label; default: points (>0).")
    p.add_argument("--class-weight", dest="class_weight", choices=["none", "balanced"], default="balanced",
                   help="LogReg class_weight; default: balanced")
    p.add_argument("--model", type=str, choices=["logreg", "xgb"], default="xgb",
                   help="Which model to train. Default: xgb")
    return p

def main(argv: List[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)

    _ensure_dirs()
    class_weight = None if args.class_weight == "none" else "balanced"

    frames = _collect_chronological(args.years, args.tracks, args.target)
    if not frames:
        print("[ERROR] No data frames collected. Check years/tracks.", file=sys.stderr)
        return 2

    df = pd.concat(frames, ignore_index=True)
    target_col = f"__target_{args.target}__"

    present_feats = [c for c in FEATURE_COLS if c in df.columns]
    if not present_feats:
        print("[ERROR] None of the expected features present. Check merge step and FEATURE_COLS.", file=sys.stderr)
        return 3

    df = df.dropna(subset=[target_col])
    if args.limit:
        df = df.head(args.limit)

    _fit_and_save(df, target_col=target_col, class_weight=class_weight, model_name=args.model)
    print("[DONE] Training complete.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
