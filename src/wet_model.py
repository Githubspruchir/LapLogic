from __future__ import annotations
from typing import List, Tuple
import numpy as np

RAIN_CLASS_TO_MMHR = {1: 1.0, 2: 5.0, 3: 12.0, 4: 60.0}
DRY_COMPOUNDS = ["Soft", "Medium", "Hard"]

def simulate_water_depth(total_laps: int,
                         rain_windows: List[Tuple[int,int,int]],
                         sc_windows: List[Tuple[int,int]],
                         base_lap_time_s: float = 90.0,
                         rain_scale: float = 1.0,
                         dry_scale: float = 1.0) -> np.ndarray:
    W = np.zeros(total_laps + 1, dtype=float)
    def in_any(win, lap) -> bool:
        for s,e in win:
            if s <= lap <= e:
                return True
        return False
    for t in range(1, total_laps + 1):
        rain_rate = 0.0
        for s,e,rc in rain_windows:
            if s <= t <= e:
                rain_rate += RAIN_CLASS_TO_MMHR.get(int(rc), 0.0)
        rain_rate *= float(rain_scale)
        dry_rate = 1.2 * float(dry_scale)
        if in_any(sc_windows, t):
            dry_rate *= 0.5
        dt_h = base_lap_time_s / 3600.0
        W[t] = max(0.0, W[t-1] + (rain_rate - dry_rate) * dt_h)
    return W

def tyre_mode_from_water(W: np.ndarray,
                         slick_to_inter: float = 0.8,
                         inter_to_slick: float = 0.5,
                         inter_to_wet: float = 2.5,
                         wet_to_inter: float = 1.8,
                         confirm_laps: int = 2) -> List[str]:
    total_laps = len(W) - 1
    mode = ["Slick"] * (total_laps + 1)
    cur = "Slick"; above = 0; below = 0
    for t in range(1, total_laps + 1):
        w = W[t]; nxt = cur
        if cur == "Slick":
            if w >= slick_to_inter:
                above += 1
                if above >= confirm_laps:
                    nxt = "Inter"; above = below = 0
            else:
                above = 0
        elif cur == "Inter":
            if w >= inter_to_wet:
                above += 1; below = 0
                if above >= confirm_laps:
                    nxt = "Wet"; above = below = 0
            elif w <= inter_to_slick:
                below += 1; above = 0
                if below >= confirm_laps:
                    nxt = "Slick"; above = below = 0
            else:
                above = below = 0
        else:  # Wet
            if w <= wet_to_inter:
                below += 1
                if below >= confirm_laps:
                    nxt = "Inter"; above = below = 0
            else:
                below = 0
        cur = nxt
        mode[t] = cur
    return mode

def segments_from_mode(mode: List[str]) -> List[Tuple[int,int,str]]:
    total_laps = len(mode) - 1
    segs: List[Tuple[int,int,str]] = []
    start = 1
    cur = mode[1]
    for lap in range(2, total_laps + 1):
        if mode[lap] != cur:
            segs.append((start, lap-1, "Medium" if cur=="Slick" else cur))
            start = lap
            cur = mode[lap]
    segs.append((start, total_laps, "Medium" if cur=="Slick" else cur))
    return segs

def durability_laps(deg_label: str, compound: str) -> int:
    base = {
        "Low":    {"Soft": 20, "Medium": 26, "Hard": 32, "Inter": 18, "Wet": 15},
        "Medium": {"Soft": 16, "Medium": 22, "Hard": 28, "Inter": 15, "Wet": 12},
        "High":   {"Soft": 12, "Medium": 18, "Hard": 24, "Inter": 12, "Wet": 10},
    }
    return base.get(deg_label, base["Medium"]).get(compound, 18)

def choose_dry_mix(deg_label: str, stints: int) -> List[str]:
    if stints <= 1:
        return ["Medium"]
    if deg_label == "High":
        palette = ["Hard", "Medium", "Hard", "Medium", "Hard"]
    elif deg_label == "Low":
        palette = ["Soft", "Medium", "Soft", "Medium", "Soft"]
    else:
        palette = ["Medium", "Hard", "Medium", "Soft", "Medium"]
    seq = palette[:stints]
    if len(set(seq)) == 1 and stints >= 2:
        seq[-1] = "Medium" if seq[0] != "Medium" else "Hard"
    return seq

def _fit_stops_to_budget(segs: List[Tuple[int,int,str]],
                         total_laps: int, stops: int, deg_label: str) -> List[Tuple[int,int,str]]:
    need = max(1, stops + 1)
    cur = segs[:]
    def seg_len(s): return s[1]-s[0]+1

    while len(cur) > need and len(cur) > 1:
        idx = 0; best_pen = 1e9
        for i in range(len(cur)-1):
            a, b = cur[i], cur[i+1]
            pen = 0.0 if a[2]==b[2] else 0.2
            if pen < best_pen: best_pen, idx = pen, i
        a, b = cur[idx], cur[idx+1]
        cur[idx] = (a[0], b[1], a[2]); cur.pop(idx+1)

    while len(cur) < need:
        i = int(np.argmax([seg_len(s) for s in cur]))
        s,e,c = cur[i]
        if e-s+1 < 12:
            cur.append((max(1, e-5), e, "Hard"))
        else:
            mid = s + (e-s)//2
            alt = "Medium" if c!="Medium" else ("Hard" if c!="Hard" else "Soft")
            cur[i] = (s, mid, c); cur.insert(i+1, (mid+1, e, alt))

    fixed=[]
    for (s,e,c) in cur:
        if c not in ("Inter","Wet"):
            lens = e-s+1
            if lens >= durability_laps(deg_label,"Hard")+4:
                c2="Hard"
            elif lens >= durability_laps(deg_label,"Medium")-2:
                c2="Medium"
            else:
                c2="Soft"
            fixed.append((s,e,c2))
        else:
            fixed.append((s,e,c))
    fixed[0] = (1, fixed[0][1], fixed[0][2])
    if fixed[-1][1] != total_laps:
        s,e,c = fixed[-1]; fixed[-1]=(s,total_laps,c)
    return fixed

def plan_strategy(total_laps: int,
                  pit_stops: int,
                  deg_label: str,
                  rain_windows: List[Tuple[int,int,int]],
                  sc_windows: List[Tuple[int,int]]) -> List[Tuple[int,int,str]]:
    W = simulate_water_depth(total_laps, rain_windows, sc_windows, base_lap_time_s=90.0)
    mode = tyre_mode_from_water(W)
    segs = segments_from_mode(mode)
    segs = _fit_stops_to_budget(segs, total_laps, pit_stops, deg_label)
    return segs
