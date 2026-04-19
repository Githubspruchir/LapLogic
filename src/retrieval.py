from __future__ import annotations
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from .config import PROC_DIR
from .predict import _durability_laps  # if not present, can use wet_model.durability_laps

VECTOR_COLS = [
    "total_laps",
    "avg_stint_len",
    "avg_pit_per_driver",
    "frac_wet_tyres",
    "wet_frac_weather",
    "overtake_score",
    "drs_zones",
    "deg_numeric",
]

def _deg_to_num(deg_label: str | None) -> float:
    if not deg_label:
        return np.nan
    d = str(deg_label).strip().lower()
    return {"low":0.0,"medium":1.0,"high":2.0}.get(d, np.nan)

def _safe_float(x) -> float:
    try:
        f = float(x)
        if np.isfinite(f):
            return f
    except Exception:
        pass
    return np.nan

def _context_vector(df_features: pd.DataFrame, total_laps: int, deg_label: str | None) -> np.ndarray:
    """Build query vector in the same order as the index uses."""
    over = _safe_float(df_features.get("OvertakeDifficultyScore", np.nan).iloc[0] if not df_features.empty else np.nan)
    drs  = _safe_float(df_features.get("DRSZones", np.nan).iloc[0] if not df_features.empty else np.nan)

    # Rough guess for avg_stint_len from degradation on Medium
    durM = _durability_laps(deg_label or "Medium", "Medium")
    vec = np.array([
        float(total_laps or np.nan),
        float(durM),
        np.nan,
        np.nan,
        np.nan,
        over,
        drs,
        _deg_to_num(deg_label),
    ], dtype=np.float32)
    return vec

def _load_artifacts():
    db = PROC_DIR / "races_db.parquet"
    vec = PROC_DIR / "races_vectors.npy"
    nn = PROC_DIR / "races_index.pkl"
    if not (db.exists() and vec.exists() and nn.exists()):
        raise FileNotFoundError("RAG artifacts not found. Run: python -m src.embed_races")
    df = pd.read_parquet(db)
    X = np.load(vec)
    obj = joblib.load(nn)
    return df, X, obj["scaler"], obj["nn"], obj["feature_names"]

def retrieve_similar(df_features: pd.DataFrame, total_laps: int, deg_label: str | None,
                     k: int = 5) -> Dict[str, Any]:
    df_db, X_all, scaler, nn, fnames = _load_artifacts()
    q = _context_vector(df_features, total_laps, deg_label)
    med = np.nanmedian(X_all, axis=0)
    q = np.where(np.isnan(q), med, q)
    q_scaled = scaler.transform(q.reshape(1, -1))
    dists, idx = nn.kneighbors(q_scaled, n_neighbors=min(k, len(df_db)))
    idx = idx[0].tolist()
    matches = df_db.iloc[idx].copy()
    matches["distance"] = dists[0]

    out = {
        "matches": matches[["Season","EventName","total_laps","avg_stint_len","avg_pit_per_driver",
                            "frac_wet_tyres","wet_frac_weather","overtake_score","drs_zones","deg_numeric","distance"]],
    }
    s = matches
    def _nanmean(col):
        v = pd.to_numeric(s[col], errors="coerce")
        return float(v.mean()) if v.notna().any() else float("nan")
    summary = {
        "avg_stops_approx": float(np.nan) if not s["avg_pit_per_driver"].notna().any()
                            else float(np.nanmean(s["avg_pit_per_driver"].values)),
        "avg_stint_len": _nanmean("avg_stint_len"),
        "wet_tyres_frac": _nanmean("frac_wet_tyres"),
        "wet_weather_frac": _nanmean("wet_frac_weather"),
        "overtake_score": _nanmean("overtake_score"),
        "drs_zones": float(np.nan) if not s["drs_zones"].notna().any() else float(s["drs_zones"].mean()),
    }
    out["summary"] = summary
    return out

def rag_suggest(df_features: pd.DataFrame, total_laps: int, deg_label: str | None, k: int = 5) -> Optional[Dict[str, Any]]:
    try:
        res = retrieve_similar(df_features, total_laps, deg_label, k=k)
    except Exception:
        return None
    M = res["matches"]
    lines = []
    for _, r in M.iterrows():
        lines.append(f"{int(r['Season'])} {r['EventName']} — laps:{int(r['total_laps'])}  stint_avg:{r['avg_stint_len']:.1f}  wet_tyres:{r['frac_wet_tyres']:.2f}  dist:{r['distance']:.2f}")
    res["print_lines"] = lines
    return res
