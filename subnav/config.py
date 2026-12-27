"""World, sensor-noise and controller settings."""
from dataclasses import dataclass

@dataclass
class EnvConfig:
    # --- world ---
    arena: float = 100.0
    n_obstacles: int = 8
    obs_r_min: float = 4.0
    obs_r_max: float = 9.0
    sub_radius: float = 1.5
    goal_radius: float = 4.0
    # --- dynamics ---
    dt: float = 0.5
    max_steps: int = 300
    v_max: float = 2.0
    turn_rate: float = 0.22
    inertia: float = 0.25
    current_max: float = 0.5
    # --- sensors ---
    n_rays: int = 7
    ray_span_deg: float = 200.0
    ray_range: float = 30.0
    # --- energy model (power ~ speed^3) ---
    drag_k: float = 1.0
    hotel_load: float = 0.5
    # --- difficulty features (0 = off) ---
    n_gates: int = 0              # full-width walls, each with ONE narrow opening
    gate_gap: float = 12.0        # width of that opening (m); the submarine is 3 m wide
    gate_r: float = 5.0

HARD = EnvConfig(n_obstacles=10, current_max=0.8, n_gates=1, gate_gap=12.0, max_steps=400)


# Standard deviations (rng, pos, head, cur) and per-beam probabilities (drop, false).
NOISE = {"none": dict(rng=0.0, drop=0.00, false=0.000, pos=0.0, head=0.00, cur=0.00),
         "low":  dict(rng=0.3, drop=0.02, false=0.005, pos=0.5, head=0.01, cur=0.05),
         "high": dict(rng=1.5, drop=0.10, false=0.030, pos=1.5, head=0.05, cur=0.15)}


@dataclass
class ControllerConfig:
    """Controller settings, tuned on validation seeds 50000-50191."""
    horizon: int = 18          # look-ahead steps (9 s)
    safe: float = 2.8          # preferred clearance from the centre to an obstacle (m)
    hard: float = 1.9          # predicted clearance below this counts as a collision (hull = 1.5 m)
    w_clear: float = 1.5
    w_hit: float = 300.0
    block: float = 1.7         # route planner: cells with less clearance than this are closed (m)
    prefer: float = 3.5        # route planner: below this clearance a cell costs extra
    w_route: float = 0.6
    w_scan: float = 4.0        # weight of the body-frame sonar check (independent of position drift)
    scan_safe: float = 2.4
    temp: float = 6.0          # >1 because neighbouring beams are correlated
    patience: int = 25         # steps without progress before the margins are relaxed
    w_idle: float = 3.0        # cost of choosing a low throttle
    no_idle: bool = True       # when stuck, forbid the lowest throttle
    median: int = 9            # beams in the median filter (1 = off)
    seen_thr: float = 1.5      # log-odds needed before a cell counts as an obstacle
    localize: bool = True      # correct position drift against the chart
