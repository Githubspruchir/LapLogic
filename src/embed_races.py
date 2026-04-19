from __future__ import annotations
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd
import fastf1
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import joblib

from .config import PROC_DIR, TRACK_INFO_CSV, OVERTAKE_DRS_CSV
from .data_fetch import load_race_session, basics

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

def _norm_name(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()

def _lookup_track_meta(event_name: str,
                       track_info: pd.DataFrame,
                       over_drs: pd.DataFrame) -> Tuple[float, int]:
    # overtake_score (0..1), drs_zones (int)
    score = np.nan
    drs = 0
    if over_drs is not None and not over_drs.empty:
        name_col = None
        for c in over_drs.columns:
            if any(k in c.lower() for k in ("event", "grand", "track", "name")):
                name_col = c; break
        if name_col is not None:
            dd = over_drs.copy()
            dd["_k"] = _norm_name(dd[name_col])
            row = dd.loc[dd["_k"] == event_name.lower()]
            if not row.empty:
                # overtake score/rank
                ocol = None
                for c in dd.columns:
                    if "overtake" in c.lower() and ("diff" in c.lower() or "rank" in c.lower() or "score" in c.lower()):
                        ocol = c; break
                if ocol is not None:
                    s = pd.to_numeric(row.iloc[0][ocol], errors="coerce")
                    if pd.notna(s):
                        score = float(s)
                # drs
                dz = None
                for c in dd.columns:
                    if "drs" in c.lower() and "zone" in c.lower():
                        dz = c; break
                if dz is not None:
                    drs = int(pd.to_numeric(row.iloc[0][dz], errors="coerce") or 0)
    return score, drs

def _deg_to_num(track_info: pd.DataFrame, event_name: str) -> float:
    if track_info is None or track_info.empty:
        return np.nan
    name_col = None
    for c in track_info.columns:
        if any(k in c.lower() for k in ("event", "track", "name")):
            name_col = c; break
    if name_col is None:
        return np.nan
    df = track_info.copy()
    df["_k"] = _norm_name(df[name_col])
    row = df.loc[df["_k"] == event_name.lower()]
    if row.empty:
        return np.nan
    dcol = None
    for c in df.columns:
        if "degrad" in c.lower():
            dcol = c; break
    if dcol is None:
        return np.nan
    val = str(row.iloc[0][dcol]).strip().lower()
    mapping = {"low": 0.0, "medium": 1.0, "high": 2.0}
    return mapping.get(val, np.nan)

def _race_vector(year: int, event: str,
                 track_info: pd.DataFrame,
                 over_drs: pd.DataFrame) -> Tuple[Dict[str, Any], np.ndarray]:
    ses = load_race_session(year, event)
    results, laps, weather = basics(ses)

    # total laps
    total_laps = int(laps["LapNumber"].max()) if (laps is not None and not laps.empty) else np.nan

    # avg stint length (per driver stint lengths from LapNumber counts)
    avg_stint_len = np.nan
    if not laps.empty and {"Driver", "Stint", "LapNumber"}.issubset(laps.columns):
        g = (laps.groupby(["Driver", "Stint"])["LapNumber"].count()).reset_index(name="len")
        if not g.empty:
            avg_stint_len = float(g["len"].mean())

    # avg pits per driver
    avg_pit_per_driver = np.nan
    if not laps.empty and "PitOutTime" in laps.columns and "Driver" in laps.columns:
        tmp = laps.assign(_pit=(laps["PitOutTime"].notna()).astype(int))
        pc = tmp.groupby("Driver")["_pit"].sum()
        if not pc.empty:
            avg_pit_per_driver = float(pc.mean())

    # fraction of laps on INTER/WET (by compound)
    frac_wet_tyres = np.nan
    if not laps.empty and "Compound" in laps.columns:
        comp = laps["Compound"].astype(str).str.upper()
        wet_mask = comp.isin(["INTERMEDIATE", "WET"])
        frac_wet_tyres = float(wet_mask.mean())

    # wet fraction from weather (Rainfall boolean)
    wet_frac_weather = np.nan
    if weather is not None and not weather.empty:
        rcol = None
        for key in ("Rainfall", "Rain", "Precip", "Precipitation"):
            if key in weather.columns:
                rcol = key; break
        if rcol:
            wet_frac_weather = float((weather[rcol] > 0).mean())

    # track meta
    over_score, drs_zones = _lookup_track_meta(event, track_info, over_drs)
    deg_num = _deg_to_num(track_info, event)

    meta = {
        "race_id": f"{year}-{event}",
        "Season": year,
        "EventName": event,
        "total_laps": total_laps,
        "avg_stint_len": avg_stint_len,
        "avg_pit_per_driver": avg_pit_per_driver,
        "frac_wet_tyres": frac_wet_tyres,
        "wet_frac_weather": wet_frac_weather,
        "overtake_score_raw": over_score,
        "drs_zones": drs_zones,
        "deg_numeric": deg_num,
    }
    vec = np.array([
        total_laps, avg_stint_len, avg_pit_per_driver,
        frac_wet_tyres, wet_frac_weather,
        over_score if over_score is not None else np.nan,
        drs_zones, deg_num
    ], dtype=np.float32)
    return meta, vec

def _event_list(year: int) -> List[str]:
    try:
        sch = fastf1.get_event_schedule(year, include_testing=False)
        names = sch["EventName"].dropna().astype(str).tolist()
        return list(dict.fromkeys(names))
    except Exception:
        return []

def build_parser():
    p = argparse.ArgumentParser(description="Build per-race embeddings from FastF1.")
    p.add_argument("--years", nargs="+", type=int, default=[2018,2019,2020,2021,2022,2023,2024])
    p.add_argument("--tracks", nargs="+", type=str, default=["ALL"])
    p.add_argument("--neighbors", type=int, default=20)
    return p

def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    try:
        track_info = pd.read_csv(TRACK_INFO_CSV)
    except Exception:
        track_info = pd.DataFrame()
    try:
        over_drs = pd.read_csv(OVERTAKE_DRS_CSV)
    except Exception:
        over_drs = pd.DataFrame()

    metas: List[Dict[str,Any]] = []
    vecs: List[np.ndarray] = []

    for y in sorted(set(args.years)):
        events = _event_list(y) if (args.tracks==["ALL"]) else list(args.tracks)
        for ev in events:
            try:
                meta, v = _race_vector(y, ev, track_info, over_drs)
                metas.append(meta); vecs.append(v)
                print(f"[OK] {y} {ev}")
            except Exception as e:
                print(f"[WARN] skip {y} {ev}: {e}")

    if not metas:
        print("[ERROR] no races embedded.")
        return 2

    df = pd.DataFrame(metas)

    # Normalize overtake score if it looks like a rank
    if df["overtake_score_raw"].notna().any():
        s = df["overtake_score_raw"].astype(float)
        smin, smax = float(s.min()), float(s.max())
        if np.isfinite(smin) and np.isfinite(smax) and smax > smin:
            df["overtake_score"] = (s - smin) / (smax - smin)
        else:
            df["overtake_score"] = s.clip(0,1)
    else:
        df["overtake_score"] = np.nan

    # Final vector matrix in the fixed order
    def _vec_from_row(r: pd.Series) -> np.ndarray:
        z = [
            r["total_laps"],
            r["avg_stint_len"],
            r["avg_pit_per_driver"],
            r["frac_wet_tyres"],
            r["wet_frac_weather"],
            r["overtake_score"],
            r["drs_zones"],
            r["deg_numeric"],
        ]
        return np.array(z, dtype=np.float32)

    df_vec = np.vstack([_vec_from_row(r) for _, r in df.iterrows()]).astype(np.float32)

    # Impute NaNs with column medians (only for indexing)
    med = np.nanmedian(df_vec, axis=0)
    mask = np.isnan(df_vec)
    df_vec[mask] = np.take(med, np.where(mask)[1])

    # Scale + NN index
    scaler = StandardScaler()
    Xs = scaler.fit_transform(df_vec)
    nn = NearestNeighbors(n_neighbors=min(args.neighbors, len(df_vec)), metric="euclidean")
    nn.fit(Xs)

    # Save artifacts
    out_db = PROC_DIR / "races_db.parquet"
    out_vec = PROC_DIR / "races_vectors.npy"
    out_nn = PROC_DIR / "races_index.pkl"

    df.to_parquet(out_db, index=False)
    np.save(out_vec, df_vec)
    joblib.dump({"scaler": scaler, "nn": nn, "feature_names": VECTOR_COLS}, out_nn)

    print(f"[OK] saved {out_db}")
    print(f"[OK] saved {out_vec}")
    print(f"[OK] saved {out_nn}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
