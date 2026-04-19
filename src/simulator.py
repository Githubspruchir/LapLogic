from __future__ import annotations
from typing import List, Tuple, Dict, Any
import numpy as np
from .wet_model import simulate_water_depth, choose_dry_mix, durability_laps

def _compound_base_delta(comp: str) -> float:
    comp = comp.title()
    if comp == "Soft":   return 0.0
    if comp == "Medium": return 0.20
    if comp == "Hard":   return 0.45
    if comp == "Inter":  return 1.20
    if comp == "Wet":    return 2.80
    return 0.0

def _water_penalty(comp: str, w: float) -> float:
    comp = comp.title()
    if comp in ("Soft","Medium","Hard"):
        if w < 0.2:  return 0.0
        if w < 0.8:  return 2.0
        if w < 1.5:  return 5.0
        return 8.0
    if comp == "Inter":
        if w < 0.6:  return 1.5
        if w <= 2.5: return 0.0
        if w <= 3.5: return 0.7
        return 1.8
    if comp == "Wet":
        if w < 2.0:  return 3.0
        if w <= 5.0: return 0.0
        return 0.8
    return 0.0

def _deg_per_lap(comp: str) -> float:
    d = {"Soft":0.06,"Medium":0.045,"Hard":0.03,"Inter":0.04,"Wet":0.04}
    return d.get(comp.title(), 0.04)

def _in_windows(wins: List[Tuple[int,int]], lap: int) -> bool:
    for s,e in wins:
        if s <= lap <= e:
            return True
    return False

def _time_for_segments(total_laps: int,
                       segs: List[Tuple[int,int,str]],
                       W: np.ndarray,
                       sc_windows: List[Tuple[int,int]],
                       base_lap_s: float,
                       pit_loss_s: float,
                       pit_sc_factor: float,
                       rng: np.random.Generator) -> float:
    ttot = 0.0
    for idx,(s,e,comp) in enumerate(segs):
        if idx > 0:
            sc_on = _in_windows(sc_windows, s)
            ttot += pit_loss_s * (pit_sc_factor if sc_on else 1.0)
        for lap in range(s, e+1):
            if _in_windows(sc_windows, lap):
                ttot += base_lap_s * 0.45
                continue
            laps_on_tyre = lap - s
            lt = base_lap_s + _compound_base_delta(comp) + _water_penalty(comp, W[lap]) + _deg_per_lap(comp) * laps_on_tyre
            lt += rng.normal(0.0, 0.12)
            ttot += max(lt, base_lap_s * 0.7)
    return ttot

def _baseline_naive_dry(total_laps: int, stops: int, deg_label: str) -> List[Tuple[int,int,str]]:
    stints = max(1, stops+1)
    comps = choose_dry_mix(deg_label, stints)
    weights = np.array([durability_laps(deg_label, c) for c in comps], dtype=float)
    wsum = weights.sum()
    lengths = [max(6, int(round(total_laps * w / wsum))) for w in weights]
    diff = total_laps - sum(lengths)
    if diff != 0:
        lengths[-1] += diff
    segs=[]; st=1
    for c,L in zip(comps, lengths):
        en = min(total_laps, st+L-1)
        segs.append((st,en,c)); st=en+1
    return segs

def simulate_strategy_mc(total_laps: int,
                         plan: List[Tuple[int,int,str]],
                         deg_label: str,
                         rain_windows: List[Tuple[int,int,int]],
                         sc_windows: List[Tuple[int,int]],
                         grid_pos: int,
                         target_pos: int,
                         overtake_score: float = 0.5,
                         drs_zones: int = 2,
                         pit_loss_s: float = 20.0,
                         base_lap_time_s: float = 90.0,
                         n_iter: int = 400,
                         seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    naive = _baseline_naive_dry(total_laps, stops=max(0, len(plan)-1), deg_label=deg_label)

    pass_cost = 1.6 + 2.2 * float(np.clip(overtake_score if np.isfinite(overtake_score) else 0.5, 0.0, 1.0)) - 0.15*min(drs_zones,4)
    pass_cost = float(np.clip(pass_cost, 0.9, 3.8))

    successes = 0
    samples = []

    for _ in range(n_iter):
        rain_scale = float(rng.normal(1.0, 0.18))
        dry_scale  = float(rng.normal(1.0, 0.12))
        pit_loss   = float(rng.normal(pit_loss_s, pit_loss_s*0.08))
        base_lap   = float(rng.normal(base_lap_time_s, 1.0))

        W_plan  = simulate_water_depth(total_laps, rain_windows, sc_windows, base_lap, rain_scale, dry_scale)
        W_naive = simulate_water_depth(total_laps, rain_windows, sc_windows, base_lap, rain_scale, dry_scale)

        pit_sc_factor = 0.55
        t_plan  = _time_for_segments(total_laps, plan,  W_plan,  sc_windows, base_lap, pit_loss, pit_sc_factor, rng)
        t_naive = _time_for_segments(total_laps, naive, W_naive, sc_windows, base_lap, pit_loss, pit_sc_factor, rng)

        gain_s = max(0.0, t_naive - t_plan)
        pos_gain = gain_s / pass_cost
        exp_finish = grid_pos - pos_gain
        success = 1 if exp_finish <= target_pos else 0
        successes += success
        samples.append(t_plan)

    samples = np.array(samples, dtype=float)
    return {
        "p_target": float(successes / n_iter),
        "race_time_mean": float(samples.mean()),
        "race_time_std":  float(samples.std(ddof=1)),
        "n_iter": int(n_iter),
        "pass_cost_s": pass_cost,
    }
