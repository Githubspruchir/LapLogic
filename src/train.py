# src/train.py
from __future__ import annotations

import sys
from datetime import datetime
from typing import Iterable, List, Literal, Dict, Any
import re

import numpy as np
import pandas as pd
import fastf1

from sklearn.model_selection import train_test_split

try:
    from xgboost import XGBRegressor, XGBClassifier
except Exception as e:
    raise ImportError("XGBoost not installed. Install with: pip install xgboost") from e

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

from .data_fetch import load_race_session, basics, maybe_load_qualifying
from .merge_external import merge_all
from .model import FEATURE_COLS, LAPTIME_FEATURE_COLS, LAPTIME_TARGET_COL
from .config import MODELS_DIR, PROC_DIR, DRIVER_RATINGS_CSV
from .model_utils import save_bundle

BAD_STATUS_TOKENS = ("DNF", "DNS", "DSQ", "RET")
TargetType = Literal["finished", "points", "top10"]

MIN_YEAR = 2018
MAX_YEAR = datetime.now().year

CANONICAL_EVENTS = [
    "Bahrain","SaudiArabia","Qatar","Abu Dhabi","AbuDhabi","Sakhir",
    "Spain","Catalunya","Monaco","Azerbaijan","Baku","Austria","Styria",
    "GreatBritain","Britain","Silverstone","Hungary","Belgium","Netherlands",
    "Italy","Monza","EmiliaRomagna","Imola","Tuscany","Eifel","Portugal",
    "Turkey","France","Germany","Russia","Canada","United States","USA","Miami",
    "Austin","COTA","Mexico","Brazil","Sao Paulo","Las Vegas","LasVegas",
    "Japan","Singapore","China","Vietnam",
]
CANONICAL_EVENTS = list(dict.fromkeys(CANONICAL_EVENTS))

def _parse_year_input(user_input: str) -> List[int]:
    user_input = user_input.strip().lower()
    if not user_input or user_input == "all":
        return list(range(MIN_YEAR, MAX_YEAR + 1))
    
    if user_input.isdigit():
        n_years = int(user_input)
        return list(range(MAX_YEAR - n_years + 1, MAX_YEAR + 1))
    
    if "-" in user_input or ".." in user_input:
        sep = "-" if "-" in user_input else ".."
        parts = user_input.split(sep)
        if len(parts) == 2:
            try:
                start = int(parts[0].strip())
                end = int(parts[1].strip())
                return list(range(start, end + 1))
            except ValueError:
                pass
    
    years = []
    for part in re.split(r'[\s,]+', user_input):
        part = part.strip()
        if part.isdigit():
            years.append(int(part))
    
    if years:
        return sorted(years)
    
    return list(range(MIN_YEAR, MAX_YEAR + 1))

def _ask_years() -> List[int]:
    while True:
        print(f"\n=== Training Configuration ===")
        print(f"Available years: {MIN_YEAR} to {MAX_YEAR}")
        user_input = input(
            "Enter years of data to train on:\n"
            "  - Specific years: 2018 2019 2020\n"
            "  - Range: 2018-2024 or 2018..2024\n"
            "  - Number of years: 5 (latest 5 years)"
            "  - Press Enter for all available\n"
            "Your choice: "
        ).strip()
        
        years = _parse_year_input(user_input)
        if years:
            valid = [y for y in years if MIN_YEAR <= y <= MAX_YEAR]
            if valid:
                print(f"Selected years: {valid}")
                confirm = input("Confirm? (y/n) [y]: ").strip().lower() or "y"
                if confirm == "y":
                    return sorted(valid)
        print("Invalid input. Please try again.")

def _ask_target() -> TargetType:
    while True:
        user_input = input("\nTarget (points/top10/finished) [default: points]: ").strip().lower() or "points"
        if user_input in ("points", "top10", "finished"):
            return user_input
        print("Invalid. Choose from: points, top10, finished")

def _ask_limit() -> int | None:
    user_input = input("\nLimit rows (optional, press Enter for all): ").strip()
    if not user_input:
        return None
    try:
        limit = int(user_input)
        if limit > 0:
            return limit
    except ValueError:
        pass
    print("Invalid number. Using all data.")
    return None

def _ask_laptime() -> bool:
    while True:
        user_input = input("\nTrain lap time model? (y/N) [default: n]: ").strip().lower() or "n"
        if user_input in ("y", "yes"):
            return True
        elif user_input in ("n", "no", ""):
            return False
        print("Invalid. Enter y or n.")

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
    try:
        sch = fastf1.get_event_schedule(year, include_testing=False)
        names = sch["EventName"].dropna().astype(str).tolist()
        return list(dict.fromkeys(names))
    except Exception:
        return CANONICAL_EVENTS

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
        for c in ["DriverPoints_L3","DriverPoints_L5","DriverAvgFinish_L3","DriverDNFs_L5","TeamPoints_L3"]:
            out[c] = np.nan
        for idx, r in out.iterrows():
            dno = str(r.get("DriverNumber"))
            team = r.get("TeamName", None)
            dh = self.driver_hist.get(dno, [])
            if dh:
                pts = [d.get("Points", 0.0) for d in dh]
                fin = [d.get("FinishPos", np.nan) for d in dh]
                dnf = [1 if str(d.get("Status", "")).upper() in BAD_STATUS_TOKENS else 0 for d in dh]
                out.at[idx, "DriverPoints_L3"] = np.nanmean(pts[-self.win3:]) if pts else np.nan
                out.at[idx, "DriverPoints_L5"] = np.nanmean(pts[-self.win5:]) if pts else np.nan
                out.at[idx, "DriverAvgFinish_L3"] = np.nanmean(fin[-self.win3:]) if fin else np.nan
                out.at[idx, "DriverDNFs_L5"] = np.nansum(dnf[-self.win5:]) if dnf else np.nan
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
            for c in ("Q1","Q2","Q3"):
                if c in qres.columns:
                    qres[c] = pd.to_timedelta(qres[c], errors="coerce")
            if any(c in qres.columns for c in ("Q1","Q2","Q3")):
                qres["BestQTimeSeconds"] = qres[["Q1","Q2","Q3"]].min(axis=1).dt.total_seconds()
            else:
                qres["BestQTimeSeconds"] = np.nan
            qres = qres.rename(columns={"Position": "QualPos"})
            res = res.merge(qres[["DriverNumber","QualPos","BestQTimeSeconds"]], on="DriverNumber", how="left")
    if "GridPosition" not in res.columns:
        for alt in ("Grid","GridPos"):
            if alt in res.columns:
                res = res.rename(columns={alt: "GridPosition"})
                break
        if "GridPosition" not in res.columns:
            res["GridPosition"] = np.nan
    return res

def build_rowset(year: int, track: str, target: TargetType, form: RollingForm) -> pd.DataFrame:
    session = load_race_session(year, track)
    results, laps, weather = basics(session)

    results = _add_qual_grid(results, year, track)
    results = form.features_for_event(results)

    results = results.copy()
    results["__Target__"] = _derive_target(results, target)

    merged = merge_all(results, laps, weather, season=year, track_id=track)

    keep_id = [c for c in ("DriverNumber","Abbreviation","TeamName","Position","PositionOrder","Points","Season","EventName") if c in merged.columns]
    keep_feat = [c for c in FEATURE_COLS if c in merged.columns]

    merged = merged.rename(columns={"__Target__": f"__target_{target}__"})
    cols = keep_id + [f"__target_{target}__"] + keep_feat
    merged = merged.loc[:, dict.fromkeys(cols).keys()]
    form.update_after_event(results)
    return merged

def _collect_chronological(years: Iterable[int], target: TargetType, show_progress: bool = True) -> list[pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    form = RollingForm(window3=3, window5=5)
    
    all_tasks = []
    for y in sorted(set(years)):
        event_names = _event_list_for_year(y)
        for t in event_names:
            all_tasks.append((y, t))
    
    iterator = tqdm(all_tasks, desc="Collecting race data", disable=not show_progress) if tqdm else all_tasks
    
    for y, t in iterator:
        try:
            frames.append(build_rowset(y, t, target, form))
        except Exception:
            pass
    
    return frames

def _train_xgboost(X: pd.DataFrame, y: pd.Series, is_regression: bool, show_progress: bool = True) -> XGBRegressor | XGBClassifier:
    if is_regression:
        model = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            reg_alpha=0.5,
            min_child_weight=10,
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=42,
            verbosity=0,
        )
    else:
        model = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            reg_alpha=0.5,
            min_child_weight=10,
            objective="binary:logistic",
            n_jobs=-1,
            random_state=42,
            verbosity=0,
        )
    
    print("\nTraining XGBoost model...")
    
    if show_progress and tqdm:
        from tqdm import trange
        n_rounds = model.n_estimators
        pbar = trange(n_rounds, desc="Training", unit="tree")
        
        model.set_params(n_jobs=1)
        for i in pbar:
            model.set_params(n_estimators=i+1)
            model.fit(X, y, xgb_model=model.get_booster() if i > 0 else None, verbose=False)
            pbar.set_postfix({"loss": f"{model.evals_result()['validation_0']['logloss'][-1]:.4f}" if hasattr(model, 'evals_result') and i > 0 else "..."})
    else:
        model.fit(X, y)
    
    return model

def _compute_metrics(model, X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, float]:
    prob = model.predict_proba(X_val)[:,1]
    pred = (prob >= 0.5).astype(int)
    from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, brier_score_loss
    out = {
        "accuracy": accuracy_score(y_val, pred),
        "roc_auc": roc_auc_score(y_val, prob) if len(np.unique(y_val))==2 else float("nan"),
        "logloss": log_loss(y_val, np.clip(prob,1e-6,1-1e-6)),
        "brier": brier_score_loss(y_val, prob),
    }
    return out

def _compute_regression_metrics(model, X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, float]:
    pred = model.predict(X_val)
    mae = float(np.mean(np.abs(y_val - pred)))
    rmse = float(np.sqrt(np.mean((y_val - pred) ** 2)))
    mape = float(np.mean(np.abs((y_val - pred) / y_val))) * 100 if (y_val != 0).all() else float("nan")
    return {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
    }

def _feature_importance_xgb(model, feature_names: List[str]) -> List[Dict[str, Any]]:
    try:
        gain = model.feature_importances_
        return [{"feature": f, "gain": float(g)} for f,g in sorted(zip(feature_names, gain), key=lambda x: x[1], reverse=True)]
    except Exception:
        return []

def _maybe_read_driver_ratings() -> pd.DataFrame:
    try:
        return pd.read_csv(DRIVER_RATINGS_CSV)
    except Exception:
        return pd.DataFrame()

def main(argv: List[str] | None = None) -> int:
    years = _ask_years()
    target = _ask_target()
    limit = _ask_limit()
    is_laptime = _ask_laptime()
    
    print(f"\n=== Training Summary ===")
    print(f"Years: {years}")
    print(f"Target: {target}")
    print(f"Limit: {limit if limit else 'All data'}")
    print(f"Lap time model: {'Yes' if is_laptime else 'No'}")
    print("-" * 30)
    
    print("\nCollecting data...")
    frames = _collect_chronological(years, target, show_progress=True)
    
    if not frames:
        print("[ERROR] No training data collected.")
        return 2
    
    print(f"Collected {len(frames)} race sessions")
    df = pd.concat(frames, ignore_index=True)
    print(f"Total rows: {len(df)}")

    if is_laptime:
        target_col = LAPTIME_TARGET_COL
        present_feats = [c for c in LAPTIME_FEATURE_COLS if c in df.columns]
        if not present_feats:
            print("[ERROR] None of the expected lap time features present.")
            return 3
    else:
        target_col = f"__target_{target}__"
        present_feats = [c for c in FEATURE_COLS if c in df.columns]
        if not present_feats:
            print("[ERROR] None of the expected features present.")
            return 3

    df = df.dropna(subset=[target_col])
    if limit:
        df = df.head(limit)

    X = df[present_feats].copy()
    for c in present_feats:
        X[c] = pd.to_numeric(X[c], errors="coerce")
        med = X[c].median() if X[c].notna().any() else 0.0
        X[c] = X[c].fillna(med)

    if is_laptime:
        y = df[target_col].astype(float)
    else:
        y = df[target_col].astype(int)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.20, random_state=42)

    print(f"\nTraining set: {len(X_train)} | Validation set: {len(X_val)}")
    
    model = _train_xgboost(X_train, y_train, is_regression=is_laptime, show_progress=True)

    if is_laptime:
        metrics = _compute_regression_metrics(model, X_val, y_val)
        fi = _feature_importance_xgb(model, present_feats)
        bundle_path = save_bundle(model, present_feats, target_col, MODELS_DIR, 
                                  extra_meta={"sklearn":"yes","xgboost":"yes","laptime":"yes"})
        algo = "XGBoost (Lap Time)"
    else:
        metrics = _compute_metrics(model, X_val, y_val)
        fi = _feature_importance_xgb(model, present_feats)
        bundle_path = save_bundle(model, present_feats, target_col, MODELS_DIR, 
                                  extra_meta={"sklearn":"yes","xgboost":"yes"})
        algo = "XGBoost (Classification)"

    df.to_csv(PROC_DIR / f"train_frame_{bundle_path.stem}.csv", index=False)

    ratings = _maybe_read_driver_ratings()
    out_metrics = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "algorithm": algo,
        "target": target_col,
        "train_size": int(X_train.shape[0]),
        "val_size": int(X_val.shape[0]),
        "metrics": metrics,
        "feature_importance": fi,
        "features_used": present_feats,
        "target_type": target if not is_laptime else "laptime",
        "n_estimators": int(getattr(model, "n_estimators", 0)),
        "driver_ratings_columns": list(ratings.columns) if not ratings.empty else [],
    }
    
    import json
    (MODELS_DIR / "metrics.json").write_text(json.dumps(out_metrics, ensure_ascii=False, indent=2))
    
    print("\n" + "=" * 30)
    print("[RESULTS]")
    print(f"Model saved: {bundle_path.name}")
    
    if is_laptime:
        print(f"MAE: {metrics['mae']:.2f}s")
        print(f"RMSE: {metrics['rmse']:.2f}s")
    else:
        print(f"Accuracy: {metrics['accuracy']:.2%}")
        print(f"ROC-AUC: {metrics['roc_auc']:.3f}")
    
    print("[DONE]")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
