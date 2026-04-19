from __future__ import annotations
from pathlib import Path
from datetime import datetime
from typing import Tuple, Dict, Any
import joblib
import numpy as np
import pandas as pd

def save_bundle(model, features, target_name: str, models_dir: Path, extra_meta: Dict[str, Any] | None = None) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    bundle = {
        "model": model,
        "features": list(features),
        "target": target_name,
        "timestamp": ts,
        "algorithm": getattr(model, "__class__", type("X", (), {})).__name__,
    }
    if extra_meta:
        bundle.update(extra_meta)
    path = models_dir / f"clf_{ts}.joblib"
    joblib.dump(bundle, path)
    return path

def load_latest_bundle(models_dir: Path) -> Tuple[Path, Dict[str, Any]]:
    cand = sorted(models_dir.glob("clf_*.joblib"))
    if not cand:
        raise FileNotFoundError(f"No saved model found in {models_dir}")
    latest = cand[-1]
    return latest, joblib.load(latest)

def predict_proba_from_bundle(bundle: Dict[str, Any], X: pd.DataFrame | np.ndarray) -> np.ndarray:
    model = bundle["model"]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        # return probability of positive class as 1D if binary
        if proba.ndim == 2 and proba.shape[1] == 2:
            return proba[:, 1:2]
        return proba
    if hasattr(model, "decision_function"):
        s = model.decision_function(X)
        if s.ndim == 1:
            from scipy.special import expit
            p1 = expit(s)
            return p1.reshape(-1, 1)
        e = np.exp(s - s.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        return p[:, 1:2]
    raise AttributeError("Model has neither predict_proba nor decision_function.")
