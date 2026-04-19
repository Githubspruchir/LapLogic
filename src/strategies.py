from __future__ import annotations
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import numpy as np
import pandas as pd

from .wet_model import durability_laps, choose_dry_mix, simulate_water_depth

BASE_STRATEGIES: List[Dict] = [
    {"n_stops": 1, "stints": [("MEDIUM", 30), ("HARD", 30)]},
    {"n_stops": 1, "stints": [("SOFT", 25), ("HARD", 35)]},
    {"n_stops": 2, "stints": [("SOFT", 15), ("MEDIUM", 25), ("HARD", 20)]},
    {"n_stops": 2, "stints": [("MEDIUM", 20), ("MEDIUM", 20), ("HARD", 20)]},
]

COMPS = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")
DRY_COMPS = ("SOFT", "MEDIUM", "HARD")
WET_COMPS = ("INTERMEDIATE", "WET")

@dataclass
class StrategyRecommendation:
    stops: int
    compounds: List[str]
    stint_lengths: List[int]
    total_time: float
    delta_from_fastest: float
    stints: List[Tuple[int, int, str]]

def encode_strategy(strat: Dict) -> Dict:
    rec = {"n_stops": strat.get("n_stops", len(strat.get("stints", [])) - 1)}
    stints = strat.get("stints", [])
    stints = stints + [(None, 0)] * (3 - len(stints))
    for i, (comp, ln) in enumerate(stints[:3], start=1):
        rec[f"stint{i}_len"] = int(ln)
        for c in COMPS:
            rec[f"stint{i}_{c}"] = 1 if comp == c else 0
    return rec

def catalogue_df() -> pd.DataFrame:
    return pd.DataFrame([encode_strategy(s) for s in BASE_STRATEGIES])

def predict_optimal_stops(total_laps: int,
                         deg_label: str,
                         has_rain: bool,
                         base_lap_time: float = 90.0) -> int:
    max_stint_hard = durability_laps(deg_label, "Hard") * 1.2
    max_stint_medium = durability_laps(deg_label, "Medium") * 1.1
    max_stint = max(max_stint_hard, max_stint_medium)
    
    min_stops = max(1, int(np.ceil(total_laps / max_stint)))
    
    if has_rain:
        optimal = min_stops + 1
    else:
        optimal = min_stops + 1
    
    return max(1, min(4, optimal))

def _generate_stint_distribution(total_laps: int, num_stints: int, deg_label: str) -> List[int]:
    if num_stints <= 0:
        return []
    
    base_comps = choose_dry_mix(deg_label, num_stints)
    weights = np.array([durability_laps(deg_label, c) for c in base_comps], dtype=float)
    wsum = weights.sum()
    if wsum == 0:
        lengths = [total_laps // num_stints] * num_stints
    else:
        lengths = [max(6, int(round(total_laps * w / wsum))) for w in weights]
    
    diff = total_laps - sum(lengths)
    if diff != 0:
        lengths[-1] += diff
    
    lengths = [max(5, l) for l in lengths]
    
    while sum(lengths) < total_laps:
        idx = np.argmax([durability_laps(deg_label, base_comps[i]) - lengths[i] 
                        for i in range(len(lengths))])
        lengths[idx] += 1
    
    while sum(lengths) > total_laps:
        idx = np.argmax(lengths)
        if lengths[idx] > 5:
            lengths[idx] -= 1
    
    return lengths

def _is_wet_race(rain_windows: List[Tuple[int, int, int]]) -> bool:
    return len(rain_windows) > 0

def _uses_multiple_compounds(stints: List[Tuple[int, int, str]]) -> bool:
    dry_used = set()
    for _, _, comp in stints:
        if comp in DRY_COMPS:
            dry_used.add(comp)
    return len(dry_used) >= 2

def generate_strategy_candidates(optimal_stops: int,
                                total_laps: int,
                                deg_label: str,
                                rain_windows: List[Tuple[int, int, int]] = None) -> List[Dict]:
    if rain_windows is None:
        rain_windows = []
    
    is_wet = _is_wet_race(rain_windows)
    
    stop_range = range(max(1, optimal_stops - 1), min(5, optimal_stops + 2))
    
    candidates = []
    
    for num_stops in stop_range:
        num_stints = num_stops + 1
        
        if is_wet:
            candidates.extend(_generate_wet_strategies(total_laps, num_stints, deg_label))
        else:
            candidates.extend(_generate_dry_strategies(total_laps, num_stints, deg_label))
    
    unique = []
    seen = set()
    for c in candidates:
        key = tuple(sorted([(s, e, comp) for s, e, comp in c["stints"]]))
        if key not in seen:
            seen.add(key)
            unique.append(c)
    
    return unique

def _generate_dry_strategies(total_laps: int, num_stints: int, deg_label: str) -> List[Dict]:
    strategies = []
    
    base_comps = choose_dry_mix(deg_label, num_stints)
    
    lengths = _generate_stint_distribution(total_laps, num_stints, deg_label)
    stints = []
    start = 1
    for i, (comp, length) in enumerate(zip(base_comps, lengths)):
        end = min(start + length - 1, total_laps)
        stints.append((start, end, comp))
        start = end + 1
        if start > total_laps:
            break
    
    if stints and stints[-1][1] < total_laps:
        s, e, c = stints[-1]
        stints[-1] = (s, total_laps, c)
    
    if sum(e - s + 1 for s, e, _ in stints) >= total_laps:
        strategies.append({"n_stops": len(stints) - 1, "stints": stints})
    
    if num_stints >= 2:
        alt_comps = list(DRY_COMPS)
        for i in range(num_stints):
            for alt_comp in alt_comps:
                if alt_comp == base_comps[i]:
                    continue
                alt_combo = base_comps.copy()
                alt_combo[i] = alt_comp
                
                lengths = _generate_stint_distribution(total_laps, num_stints, deg_label)
                stints = []
                start = 1
                for j, (comp, length) in enumerate(zip(alt_combo, lengths)):
                    end = min(start + length - 1, total_laps)
                    stints.append((start, end, comp))
                    start = end + 1
                    if start > total_laps:
                        break
                
                if stints and stints[-1][1] < total_laps:
                    s, e, c = stints[-1]
                    stints[-1] = (s, total_laps, c)
                
                if sum(e - s + 1 for s, e, _ in stints) >= total_laps:
                    strategies.append({"n_stops": len(stints) - 1, "stints": stints})
    
    return strategies

def _generate_wet_strategies(total_laps: int, num_stints: int, deg_label: str) -> List[Dict]:
    strategies = []
    
    lengths = _generate_stint_distribution(total_laps, num_stints, deg_label)
    stints = []
    start = 1
    for length in lengths:
        end = min(start + length - 1, total_laps)
        stints.append((start, end, "INTERMEDIATE"))
        start = end + 1
        if start > total_laps:
            break
    
    if stints and stints[-1][1] < total_laps:
        s, e, c = stints[-1]
        stints[-1] = (s, total_laps, c)
    
    if sum(e - s + 1 for s, e, _ in stints) >= total_laps:
        strategies.append({"n_stops": len(stints) - 1, "stints": stints})
    
    for i in range(len(stints)):
        for wet_comp in WET_COMPS:
            new_stints = stints.copy()
            s, e, _ = new_stints[i]
            new_stints[i] = (s, e, wet_comp)
            strategies.append({"n_stops": len(new_stints) - 1, "stints": new_stints})
    
    return strategies

def _compound_delta(comp: str) -> float:
    comp = comp.upper()
    if comp == "SOFT":
        return 0.0
    elif comp == "MEDIUM":
        return 0.20
    elif comp == "HARD":
        return 0.45
    elif comp == "INTERMEDIATE":
        return 1.20
    elif comp == "WET":
        return 2.80
    return 0.0

def _deg_per_lap(comp: str) -> float:
    d = {"SOFT": 0.06, "MEDIUM": 0.045, "HARD": 0.03, "INTERMEDIATE": 0.04, "WET": 0.04}
    return d.get(comp.upper(), 0.04)

def calculate_race_time(strategy: Dict,
                        base_lap_time: float,
                        pit_loss: float = 20.0,
                        rain_windows: List[Tuple[int, int, int]] = None,
                        sc_windows: List[Tuple[int, int]] = None,
                        total_laps: int = None) -> float:
    if rain_windows is None:
        rain_windows = []
    if sc_windows is None:
        sc_windows = []
    
    stints = strategy.get("stints", [])
    if not stints:
        return float('inf')
    
    if total_laps is None:
        total_laps = max(e for _, e, _ in stints)
    
    W = simulate_water_depth(total_laps, rain_windows, sc_windows, base_lap_time)
    
    total_time = 0.0
    
    for idx, (start, end, comp) in enumerate(stints):
        if idx > 0:
            in_sc = any(s <= start <= e for s, e in sc_windows)
            pit_factor = 0.55 if in_sc else 1.0
            total_time += pit_loss * pit_factor
        
        for lap in range(start, end + 1):
            in_sc = any(s <= lap <= e for s, e in sc_windows)
            if in_sc:
                total_time += base_lap_time * 0.45
                continue
            
            laps_on_tyre = lap - start
            water_depth = W[lap]
            
            water_penalty = 0.0
            comp_upper = comp.upper()
            if comp_upper in ("SOFT", "MEDIUM", "HARD"):
                if water_depth < 0.2:
                    water_penalty = 0.0
                elif water_depth < 0.8:
                    water_penalty = 2.0
                elif water_depth < 1.5:
                    water_penalty = 5.0
                else:
                    water_penalty = 8.0
            elif comp_upper == "INTERMEDIATE":
                if water_depth < 0.6:
                    water_penalty = 1.5
                elif water_depth <= 2.5:
                    water_penalty = 0.0
                elif water_depth <= 3.5:
                    water_penalty = 0.7
                else:
                    water_penalty = 1.8
            elif comp_upper == "WET":
                if water_depth < 2.0:
                    water_penalty = 3.0
                elif water_depth <= 5.0:
                    water_penalty = 0.0
                else:
                    water_penalty = 0.8
            
            lap_time = (base_lap_time + 
                       _compound_delta(comp) + 
                       water_penalty + 
                       _deg_per_lap(comp) * laps_on_tyre)
            
            total_time += max(lap_time, base_lap_time * 0.7)
    
    return total_time

def rank_strategies(candidates: List[Dict],
                   base_lap_time: float,
                   pit_loss: float = 20.0,
                   rain_windows: List[Tuple[int, int, int]] = None,
                   sc_windows: List[Tuple[int, int]] = None,
                   total_laps: int = None) -> List[StrategyRecommendation]:
    if rain_windows is None:
        rain_windows = []
    if sc_windows is None:
        sc_windows = []
    if total_laps is None:
        total_laps = max((e for s, e, _ in c.get("stints", []) for c in candidates), default=56)
    
    is_wet = _is_wet_race(rain_windows)
    
    valid_strategies = []
    
    for strategy in candidates:
        stints = strategy.get("stints", [])
        if not stints:
            continue
        
        num_stops = len(stints) - 1
        if num_stops < 0:
            continue
        
        if not is_wet:
            if not _uses_multiple_compounds(stints):
                continue
        
        total_time = calculate_race_time(strategy, base_lap_time, pit_loss, 
                                        rain_windows, sc_windows, total_laps)
        
        compounds = [comp for _, _, comp in stints]
        stint_lengths = [e - s + 1 for s, e, _ in stints]
        
        valid_strategies.append({
            "strategy": strategy,
            "stops": num_stops,
            "compounds": compounds,
            "stint_lengths": stint_lengths,
            "total_time": total_time,
            "stints": stints
        })
    
    if not valid_strategies:
        return []
    
    valid_strategies.sort(key=lambda x: x["total_time"])
    
    fastest_time = valid_strategies[0]["total_time"]
    
    filtered = []
    for s in valid_strategies:
        delta = s["total_time"] - fastest_time
        if delta <= 5.0:
            filtered.append({
                **s,
                "delta_from_fastest": delta
            })
    
    top_3 = filtered[:3]
    
    recommendations = []
    for s in top_3:
        recommendations.append(StrategyRecommendation(
            stops=s["stops"],
            compounds=s["compounds"],
            stint_lengths=s["stint_lengths"],
            total_time=s["total_time"],
            delta_from_fastest=s["delta_from_fastest"],
            stints=s["stints"]
        ))
    
    return recommendations
