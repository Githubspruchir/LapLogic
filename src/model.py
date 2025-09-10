# src/model.py
from __future__ import annotations
from typing import List, Tuple, Optional
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

try:
    from xgboost import XGBClassifier  # optional; used if model_name='xgb'
except Exception:
    XGBClassifier = None  # type: ignore

# Feature set (now includes qual/grid + derived/variance)
FEATURE_COLS: List[str] = [
    # pre-race signals
    "QualPos", "BestQTimeSeconds", "GridPosition",
    # rolling form (driver/team) — created in train.py
    "DriverPoints_L3", "DriverPoints_L5",
    "DriverAvgFinish_L3", "DriverDNFs_L5",
    "TeamPoints_L3",
    # capability from laps + weather
    "LapTime_min", "LapTime_mean", "LapCount", "PitStops", "PitStops_perLap",
    "AirTemp_mean", "TrackTemp_mean", "Humidity_mean", "Pressure_mean", "WindSpeed_mean",
    "AirTemp_std",  "TrackTemp_std",  "Humidity_std",  "Pressure_std",  "WindSpeed_std",
]

TARGET_COL = "Finished"  # default fallback; overridden by train.py

def _ensure_columns(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            out[c] = np.nan
        if pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].astype(float)
        else:
            out[c] = out[c].astype("category").cat.codes.replace(-1, np.nan).astype(float)
        med = out[c].median()
        out[c] = out[c].fillna(med if not np.isnan(med) else 0.0)
    return out

def _build_estimator(model_name: str, class_weight: Optional[str], y: pd.Series):
    if model_name.lower() == "xgb":
        if XGBClassifier is None:
            raise ImportError("xgboost is not installed. Install with: pip install xgboost")
        neg = int((y == 0).sum())
        pos = int((y == 1).sum())
        scale = max(1.0, neg / max(1, pos))
        clf = XGBClassifier(
            n_estimators=600,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            min_child_weight=2,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            scale_pos_weight=scale,
            n_jobs=4,
        )
        # Trees don't need scaling, but StandardScaler is harmless (keep consistent API)
        return Pipeline([("scaler", StandardScaler(with_mean=True, with_std=True)), ("clf", clf)])
    else:
        # Logistic Regression baseline
        return Pipeline([
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("clf", LogisticRegression(max_iter=200, class_weight=class_weight)),
        ])

def fit_model(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    class_weight: Optional[str] = None,   # None or 'balanced' (for logreg)
    model_name: str = "xgb"
) -> Tuple[Pipeline, List[str]]:
    if target_col not in df.columns:
        raise KeyError(f"target_col '{target_col}' not in DataFrame.")
    X = _ensure_columns(df, FEATURE_COLS)[FEATURE_COLS]
    y = df[target_col]
    pipe = _build_estimator(model_name, class_weight, y)
    pipe.fit(X, y)
    return pipe, FEATURE_COLS

def predict_proba(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    X = _ensure_columns(df, FEATURE_COLS)[FEATURE_COLS]
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    if hasattr(model, "decision_function"):
        s = model.decision_function(X)
        if s.ndim == 1:
            from scipy.special import expit
            p1 = expit(s)
            return np.vstack([1 - p1, p1]).T
        e = np.exp(s - s.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
    raise AttributeError("Model has neither predict_proba nor decision_function.")
