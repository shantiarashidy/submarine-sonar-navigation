"""Draw all figures for the evolved driver (1_routes ... 9_original_vs_finetuned).

Code taken from the Phase 10 plots notebook; only the settings became command-line options.

    python scripts/make_figures.py            # uses the weights in weights/
    python scripts/make_figures.py --quick    # check that it runs (figures are meaningless)
"""
import argparse
import json, heapq, math, time, warnings
from dataclasses import dataclass, asdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import distance_transform_edt
import torch, torch.nn as nn, torch.nn.functional as F
warnings.filterwarnings("ignore", category=RuntimeWarning)

_ROOT = Path(__file__).resolve().parents[1]
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--weights", default=str(_ROOT / "weights"))
_ap.add_argument("--out", default="results_figures")
_ap.add_argument("--quick", action="store_true")
ARGS = _ap.parse_args()

QUICK = ARGS.quick
WEIGHTS = Path(ARGS.weights)
P9_DIR = WEIGHTS / "drivers"
OUT = Path(ARGS.out); OUT.mkdir(parents=True, exist_ok=True)
N_VAL, N_TEST = (16, 16) if QUICK else (48, 200)
ITERS = EPISODES = UPDATES = 0      # no training here
N_HIDDEN, MAP_RAYS, BATCH = 3, 61, 32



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

MAX_WALL_CIRCLES = 16

def _wall(rng, env):
    x = rng.uniform(38, 62); yg = rng.uniform(25, 75); g, r = env.gate_gap, env.gate_r
    step = 1.6 * r; out = []
    y = yg - g/2 - r
    while y > -r: out.append((x, y, r)); y -= step
    y = yg + g/2 + r
    while y < env.arena + r: out.append((x, y, r)); y += step
    return out

def plan_check(start, goal, obs, env, margin=0.5):
    # Dijkstra on a 1 m grid. Returns (solvable, detour_ratio).
    n = int(env.arena); xs = np.arange(n) + 0.5
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    blocked = (X < env.sub_radius) | (X > env.arena - env.sub_radius) | (Y < env.sub_radius) | (Y > env.arena - env.sub_radius)
    for ox, oy, r in obs:
        if r > 0.5: blocked |= (X - ox)**2 + (Y - oy)**2 < (r + env.sub_radius + margin)**2
    s = (int(start[0]), int(start[1]))
    if blocked[s]: return False, np.inf
    dist = np.full((n, n), np.inf); dist[s] = 0.0; heap = [(0.0, s)]
    nb = [(1,0,1.0),(-1,0,1.0),(0,1,1.0),(0,-1,1.0),(1,1,1.414),(1,-1,1.414),(-1,1,1.414),(-1,-1,1.414)]
    while heap:
        d, (i, j) = heapq.heappop(heap)
        if d > dist[i, j]: continue
        for di, dj, c in nb:
            a, b = i + di, j + dj
            if 0 <= a < n and 0 <= b < n and not blocked[a, b] and d + c < dist[a, b]:
                dist[a, b] = d + c; heapq.heappush(heap, (d + c, (a, b)))
    gm = (X - goal[0])**2 + (Y - goal[1])**2 < env.goal_radius**2
    best = dist[gm & ~blocked].min() if (gm & ~blocked).any() else np.inf
    return bool(np.isfinite(best)), float(best / np.linalg.norm(goal - start))

_SCEN_CACHE = {}

def make_scenarios(seeds, env):
    key = (tuple(seeds), json.dumps(asdict(env), sort_keys=True))
    if key in _SCEN_CACHE: return _SCEN_CACHE[key]
    S = len(seeds); K = env.n_obstacles + env.n_gates * MAX_WALL_CIRCLES
    starts = np.zeros((S, 2)); goals = np.zeros((S, 2)); heading0 = np.zeros(S)
    obs = np.zeros((S, K, 3)); cur = np.zeros((S, 5)); detour = np.zeros(S)
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(int(sd))
        for attempt in range(500):                      # regenerate until the world is solvable
            st = np.array([rng.uniform(6, 14), rng.uniform(15, 85)])
            go = np.array([rng.uniform(86, 94), rng.uniform(15, 85)])
            circles = []
            for _ in range(env.n_gates): circles += _wall(rng, env)
            n_free = 0
            while n_free < env.n_obstacles:
                c = np.array([rng.uniform(20, 80), rng.uniform(8, 92)])
                r = rng.uniform(env.obs_r_min, env.obs_r_max)
                if np.linalg.norm(c - st) > r + 10 and np.linalg.norm(c - go) > r + 10:
                    circles.append((c[0], c[1], r)); n_free += 1
            ang, mag = rng.uniform(0, 2*np.pi), rng.uniform(0, env.current_max)
            cu = [mag*np.cos(ang), mag*np.sin(ang), rng.uniform(0, 0.5*env.current_max),
                  rng.uniform(0.05, 0.15), rng.uniform(0, 2*np.pi)]
            h0 = np.arctan2(*(go - st)[::-1]) + rng.uniform(-0.4, 0.4)
            ok, dr = plan_check(st, go, circles, env)
            if ok: break
        else:
            raise RuntimeError(f"no solvable world found for seed {sd}")
        arr = np.full((K, 3), [-1000.0, -1000.0, 0.1]); arr[:len(circles)] = circles
        starts[i], goals[i], obs[i], cur[i], heading0[i], detour[i] = st, go, arr, cu, h0, dr
    out = dict(seeds=list(seeds), starts=starts, goals=goals, heading0=heading0, obs=obs, cur=cur, detour=detour)
    _SCEN_CACHE[key] = out
    return out

def current_at(x, y, cur):
    bx, by, amp, k, ph = [cur[:, i][None, :] for i in range(5)]
    return bx + amp*np.sin(k*y + ph), by + amp*np.cos(k*x + ph)

def wrap(a): return (a + np.pi) % (2*np.pi) - np.pi

def cast_rays(x, y, h, scen, env, rel):
    ang = h[..., None] + rel
    dx, dy = np.cos(ang), np.sin(ang)
    o = scen["obs"]
    ox = x[:, :, None, None] - o[None, :, None, :, 0]
    oy = y[:, :, None, None] - o[None, :, None, :, 1]
    r2 = o[None, :, None, :, 2] ** 2
    b = ox*dx[..., None] + oy*dy[..., None]
    c = ox*ox + oy*oy - r2
    disc = b*b - c
    t = -b - np.sqrt(np.maximum(disc, 0.0))
    t = np.where((disc >= 0) & (t >= 0), t, np.inf).min(axis=-1)
    A = env.arena
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(dx > 1e-9, (A - x[..., None])/dx, np.where(dx < -1e-9, -x[..., None]/dx, np.inf))
        ty = np.where(dy > 1e-9, (A - y[..., None])/dy, np.where(dy < -1e-9, -y[..., None]/dy, np.inf))
    t = np.minimum(np.minimum(t, np.minimum(tx, ty)), env.ray_range)
    return t / env.ray_range

def geodesic_field(goal, obs, env, margin=0.5):
    # Distance-to-goal ALONG the feasible route on a 1 m grid (same obstacle inflation as plan_check).
    # Blocked cells get the value of the nearest free cell plus the straight distance to it, so the field is defined everywhere.
    n = int(env.arena); xs = np.arange(n) + 0.5
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    blocked = (X < env.sub_radius) | (X > env.arena - env.sub_radius) | (Y < env.sub_radius) | (Y > env.arena - env.sub_radius)
    for ox, oy, r in obs:
        if r > 0.5: blocked |= (X - ox)**2 + (Y - oy)**2 < (r + env.sub_radius + margin)**2
    free = ~blocked
    gi = (min(int(goal[0]), n-1), min(int(goal[1]), n-1))
    if blocked[gi]:
        d_, (ii, jj) = distance_transform_edt(blocked, return_indices=True); gi = (int(ii[gi]), int(jj[gi]))
    ids = np.arange(n*n).reshape(n, n); rows, cols, w = [], [], []
    for di, dj, c in [(1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.4142), (1, -1, 1.4142)]:
        i0, i1 = 0, n - di
        j0, j1 = (0, n - dj) if dj >= 0 else (-dj, n)
        a = (slice(i0, i1), slice(j0, j1)); b = (slice(i0+di, i1+di), slice(j0+dj, j1+dj))
        ok = free[a] & free[b]
        rows.append(ids[a][ok]); cols.append(ids[b][ok]); w.append(np.full(int(ok.sum()), c))
    g = csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n*n, n*n))
    dist = dijkstra(g, directed=False, indices=int(ids[gi])).reshape(n, n)
    fin = np.isfinite(dist)
    dt, (ii, jj) = distance_transform_edt(~fin, return_indices=True)
    return dist[ii, jj] + dt

def route_cue(geo, x, y, h, k=3):
    # direction of steepest descent of the geodesic field, relative to the heading -> (sin, cos)
    n = geo.shape[1]; S = np.arange(geo.shape[0])[None, :]
    ix, iy = np.clip(x.astype(int), 0, n-1), np.clip(y.astype(int), 0, n-1)
    gx = geo[S, np.clip(ix+k, 0, n-1), iy] - geo[S, np.clip(ix-k, 0, n-1), iy]
    gy = geo[S, ix, np.clip(iy+k, 0, n-1)] - geo[S, ix, np.clip(iy-k, 0, n-1)]
    rel = wrap(np.arctan2(-gy, -gx) - h)
    return np.sin(rel), np.cos(rel)

@dataclass
class Arch:
    hidden: tuple = (16, 16)
    rec: int = 0                   # size of the recurrent (memory) layer; 0 = plain feed-forward
    n_in: int = 14
    n_out: int = 2
    def dense_sizes(self):
        return [self.rec if self.rec > 0 else self.n_in, *self.hidden, self.n_out]
    def genome_size(self):
        n = self.n_in*self.rec + self.rec*self.rec + self.rec if self.rec > 0 else 0
        s = self.dense_sizes()
        return n + sum(a*b + b for a, b in zip(s[:-1], s[1:]))
    def label(self):
        base_ = "-".join(map(str, self.hidden))
        return f"RNN{self.rec}>{base_}" if self.rec > 0 else f"MLP {base_}"

def forward(genomes, arch, x, state):
    # Batched forward pass. genomes (P,G), x (P,S,n_in), state (P,S,max(rec,1)).
    # Returns steering (P,S), throttle (P,S), new state.
    P = genomes.shape[0]; p = 0; h = x; new_state = state
    if arch.rec > 0:
        a, r = arch.n_in, arch.rec
        Wx = genomes[:, p:p+a*r].reshape(P, a, r); p += a*r
        Wh = genomes[:, p:p+r*r].reshape(P, r, r); p += r*r
        b = genomes[:, p:p+r][:, None, :];          p += r
        new_state = np.tanh(x @ Wx + state @ Wh + b)
        h = new_state
    s = arch.dense_sizes()
    for li, (a, b_) in enumerate(zip(s[:-1], s[1:])):
        W = genomes[:, p:p+a*b_].reshape(P, a, b_); p += a*b_
        B = genomes[:, p:p+b_][:, None, :];         p += b_
        h = h @ W + B
        if li < len(s) - 2: h = np.tanh(h)
    steer = np.tanh(h[..., 0])
    thr = 1.0 / (1.0 + np.exp(-np.clip(h[..., 1], -30, 30)))
    return steer, thr, new_state

def geo_at(geo, x, y):
    n = geo.shape[1]; S = np.arange(geo.shape[0])[None, :]
    return geo[S, np.clip(x.astype(int), 0, n-1), np.clip(y.astype(int), 0, n-1)]

@dataclass
class FitnessConfig:
    w_progress: float = 100.0
    reach_bonus: float = 200.0
    time_bonus: float = 100.0
    crash_pen: float = 50.0
    w_energy: float = 100.0
    w_smooth: float = 30.0

@dataclass
class OptConfig:
    pop: int = 40
    gens: int = 60
    init_sigma: float = 0.5
    bound: float = 3.0
    ga_elite: int = 2
    ga_tourn: int = 3
    ga_mut_rate: float = 0.10
    ga_mut_sigma: float = 0.30
    pso_w_start: float = 0.9
    pso_w_end: float = 0.4
    pso_c1: float = 1.6
    pso_c2: float = 1.6
    pso_vmax_frac: float = 0.25

def _log(hist, gen, pop_size, fit, best_so_far, pop, t0):
    hist.append(dict(gen=gen, evals=(gen+1)*pop_size, best_gen=float(fit.max()), mean=float(fit.mean()),
                     std=float(fit.std()), best_so_far=float(best_so_far),
                     diversity=float(pop.std(axis=0).mean()), time_s=time.time()-t0))

def run_cma(fit_fn, init_pop, oc, rng, sigma0=None, return_archive=False):
    """fit_fn(G, gen) -> fitness (P,). Generation 0 IS init_pop (same start population as PSO per seed); mean 0, sigma0 = init_sigma."""
    P, n = init_pop.shape; lam = P; mu = lam // 2; sigma = float(sigma0 or oc.init_sigma)
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); mueff = 1.0 / (w**2).sum()
    cs = (mueff + 2) / (n + mueff + 5); ds = 1 + 2*max(0, np.sqrt((mueff - 1)/(n + 1)) - 1) + cs
    cc = (4 + mueff/n) / (n + 4 + 2*mueff/n)
    fac = (n + 2) / 3.0                                              # sep-CMA: faster learning rates because C is diagonal
    c1 = fac * 2 / ((n + 1.3)**2 + mueff); cmu = min(1 - c1, fac * 2*(mueff - 2 + 1/mueff) / ((n + 2)**2 + mueff))
    chiN = np.sqrt(n) * (1 - 1/(4*n) + 1/(21*n*n))
    m = np.zeros(n); c = np.ones(n); ps = np.zeros(n); pc = np.zeros(n)
    hist, t0, best_f, best_g, archive = [], time.time(), -np.inf, None, []
    X = np.clip(init_pop, -oc.bound, oc.bound)
    for g in range(oc.gens):
        fit = fit_fn(X, g); order = np.argsort(-fit); i = int(order[0])
        if fit[i] > best_f: best_f, best_g = float(fit[i]), X[i].copy()
        archive.append(X[i].copy()); _log(hist, g, P, fit, best_f, X, t0); hist[-1]["sigma"] = float(sigma)
        Y = (X[order[:mu]] - m) / sigma                              # steps of the mu best (computed from the CLIPPED candidates)
        yw = w @ Y; m = m + sigma * yw
        ps = (1 - cs)*ps + np.sqrt(cs*(2 - cs)*mueff) * yw / np.sqrt(c)
        hs = float(np.linalg.norm(ps) / np.sqrt(1 - (1 - cs)**(2*(g + 1))) / chiN < 1.4 + 2/(n + 1))
        pc = (1 - cc)*pc + hs*np.sqrt(cc*(2 - cc)*mueff) * yw
        c = (1 - c1 - cmu)*c + c1*(pc**2 + (1 - hs)*cc*(2 - cc)*c) + cmu*(w @ Y**2)
        sigma *= np.exp(cs/ds * (np.linalg.norm(ps)/chiN - 1))
        X = np.clip(m + sigma*np.sqrt(c)*rng.standard_normal((lam, n)), -oc.bound, oc.bound)
    out = (hist, best_g, best_f)
    return out + (np.array(archive), m.copy()) if return_archive else out

def evaluate3(genomes, arch, scen, env, fc, fit_mode="euclid", cue=False, record=False, policy=None, cue_spec=None, mapper_cfg=None):
    genomes = np.atleast_2d(genomes).astype(np.float64)
    P, S = genomes.shape[0], scen["starts"].shape[0]
    rel = np.deg2rad(np.linspace(-env.ray_span_deg/2, env.ray_span_deg/2, env.n_rays))
    bc = lambda a: np.broadcast_to(a[None, :], (P, S)).copy()
    geo = scen["geo"]; ou = None
    mapper = OnlineMap(P, S, scen, env, **mapper_cfg) if (cue and mapper_cfg is not None) else None   # online-map cue (Phase 6); None = oracle cue
    x, y = bc(scen["starts"][:, 0]), bc(scen["starts"][:, 1]); h = bc(scen["heading0"])
    gx, gy = bc(scen["goals"][:, 0]), bc(scen["goals"][:, 1])
    d0 = np.hypot(gx - x, gy - y); g0 = geo_at(geo, x, y)
    speed = np.full((P, S), 0.5); prev_steer = np.zeros((P, S))
    state = np.zeros((P, S, max(arch.rec, 1)))
    alive = np.ones((P, S), bool); reached = np.zeros((P, S), bool); crashed = np.zeros((P, S), bool)
    energy = np.zeros((P, S)); smooth = np.zeros((P, S)); steps = np.zeros((P, S)); path_len = np.zeros((P, S))
    xmax = x.copy(); o = scen["obs"]
    traj = [np.stack([x, y], -1)] if record else None
    for t in range(env.max_steps):
        active = alive & ~reached
        if not active.any(): break
        rays = cast_rays(x, y, h, scen, env, rel)
        ex, ey = gx - x, gy - y; dist = np.hypot(ex, ey)
        ga = wrap(np.arctan2(ey, ex) - h)
        cx, cy = current_at(x, y, scen["cur"])
        cf = (cx*np.cos(h) + cy*np.sin(h)) / env.v_max
        cl = (-cx*np.sin(h) + cy*np.cos(h)) / env.v_max
        cols = [rays, np.stack([np.sin(ga), np.cos(ga), dist/(env.arena*np.sqrt(2)), cf, cl, speed/env.v_max, prev_steer], -1)]
        if cue:
            if mapper is not None:
                mapper.update(x, y, h, rays, active, t)          # integrate this step's sonar hits into the map
                cs, cc = mapper.cue(x, y, h, t)                  # route direction computed FROM THE MAP (no oracle)
            else:
                cs, cc = route_cue(geo, x, y, h)
            if cue_spec:                                            # degraded cue (information ladder)
                ang = np.arctan2(cs, cc)
                if cue_spec.get("noise"):
                    e_t = scen["eps"][:, t][None, :]                # (1, S): one noise stream per world, shared by all genomes
                    sig, tau = cue_spec["noise"], cue_spec.get("tau")
                    if tau:                                         # Ornstein-Uhlenbeck: slowly drifting bias, correlation time tau steps
                        rho = np.exp(-1.0 / tau)
                        ou = sig * e_t if ou is None else rho * ou + np.sqrt(1 - rho**2) * sig * e_t
                        ang = ang + ou
                    else:                                           # independent noise every step
                        ang = ang + sig * e_t
                if cue_spec.get("coarse"): ang = np.where(np.abs(ang) < 0.3, 0.0, np.sign(ang) * 0.8)   # only left / straight / right
                cs, cc = np.sin(ang), np.cos(ang)
                if cue_spec.get("near") is not None:                # cue only visible within `near` metres (in x) of the wall
                    vis = (np.abs(x - scen["wall_x"][None, :]) < cue_spec["near"]); cs, cc = cs * vis, cc * vis
            cols.append(np.stack([cs, cc], -1))
        inp = np.concatenate(cols, axis=-1)
        if policy is None: steer, thr, new_state = forward(genomes, arch, inp, state)
        else:              steer, thr = policy(inp); new_state = state
        speed_n = speed + env.inertia * (thr*env.v_max - speed)
        h_n = wrap(h + steer * env.turn_rate * (0.3 + 0.7*speed/env.v_max))
        vx = speed_n*np.cos(h_n) + cx; vy = speed_n*np.sin(h_n) + cy
        x_n, y_n = x + vx*env.dt, y + vy*env.dt
        energy += active * (env.drag_k*speed_n**3 + env.hotel_load) * env.dt
        smooth += active * np.abs(steer - prev_steer)
        path_len += active * np.hypot(x_n - x, y_n - y); steps += active
        speed = np.where(active, speed_n, speed); h = np.where(active, h_n, h)
        x = np.where(active, x_n, x); y = np.where(active, y_n, y)
        prev_steer = np.where(active, steer, prev_steer)
        state = np.where(active[..., None], new_state, state)
        xmax = np.maximum(xmax, x)
        dco = np.hypot(x[..., None] - o[None, :, :, 0], y[..., None] - o[None, :, :, 1])
        clr = (dco - o[None, :, :, 2] - env.sub_radius).min(axis=-1)
        hit = (clr < 0) | (x < env.sub_radius) | (x > env.arena - env.sub_radius) | (y < env.sub_radius) | (y > env.arena - env.sub_radius)
        arrived = np.hypot(gx - x, gy - y) < env.goal_radius
        crashed |= active & hit & ~arrived
        reached |= active & arrived & ~hit
        alive &= ~crashed
        if record: traj.append(np.stack([x, y], -1))
    d_end = np.hypot(gx - x, gy - y); g_end = geo_at(geo, x, y)
    e_ref = (env.drag_k*env.v_max**3 + env.hotel_load) * env.dt * env.max_steps
    smooth_mean = smooth / np.maximum(steps, 1); tfrac = steps / env.max_steps
    prog_euc = np.clip(1 - d_end/d0, -1, 1); prog_geo = np.clip(1 - g_end/np.maximum(g0, 1e-9), -1, 1)
    progress = prog_geo if fit_mode == "geo" else prog_euc
    fit = (fc.w_progress*progress + reached*(fc.reach_bonus + fc.time_bonus*(1 - tfrac))
           - crashed*fc.crash_pen - fc.w_energy*(energy/e_ref) - fc.w_smooth*smooth_mean)
    # Phase-3 fitness (Euclidean progress) is always reported so arms stay comparable
    fit_euc = fit + fc.w_progress*(prog_euc - progress)
    details = dict(fitness=fit, fitness_euclid=fit_euc, reached=reached.astype(float), crashed=crashed.astype(float),
                   crossed=(xmax > scen["wall_x"][None, :]).astype(float), geo_progress=prog_geo,
                   x_end=x, y_end=y, time_s=steps*env.dt, path_len=path_len, energy=energy)
    if record: details["traj"] = np.stack(traj, 0)
    if mapper is not None: details["occ"] = mapper.occ        # what the submarine learned about the world (for plotting)
    return fit.mean(axis=1), details


ARCH = Arch(hidden=(16, 16), n_in=16, n_out=2)
NOISE = {"none": dict(rng=0.0, drop=0.00, false=0.000, pos=0.0, head=0.00, cur=0.00),
         "low":  dict(rng=0.3, drop=0.02, false=0.005, pos=0.5, head=0.01, cur=0.05),
         "high": dict(rng=1.5, drop=0.10, false=0.030, pos=1.5, head=0.05, cur=0.15)}


XY = np.arange(100) + 0.5
X, Y = np.meshgrid(XY, XY, indexing="ij")

def circles_mask(obs, grow=0.0):
    m = np.zeros((100, 100), bool)
    for ox, oy, r in obs:
        if r > 0.5: m |= (X - ox) ** 2 + (Y - oy) ** 2 < (r + grow) ** 2
    return m

_W = {}
def world(seed, n_hidden=N_HIDDEN):
    if (seed, n_hidden) in _W: return _W[(seed, n_hidden)]
    sc = make_scenarios([seed], HARD)
    start, goal, prior = sc["starts"][0], sc["goals"][0], sc["obs"][0]
    prior = prior[prior[:, 2] > 0.5]
    geo = geodesic_field(goal, prior, HARD)
    p, route = start.copy(), []                          # follow the charted route
    for _ in range(300):
        i, j = np.clip(p.astype(int), 1, 98)
        a, b = np.unravel_index(geo[i-1:i+2, j-1:j+2].argmin(), (3, 3))
        p = np.array([i + a - 0.5, j + b - 0.5]); route.append(p)
        if np.linalg.norm(p - goal) < 4: break
    rng, hidden = np.random.default_rng([seed, 55]), []
    for _ in range(300):
        if len(hidden) >= n_hidden: break
        c = route[rng.integers(len(route))] + rng.normal(0, 3, 2); r = rng.uniform(2.0, 4.0)
        if min(np.linalg.norm(c - start), np.linalg.norm(c - goal)) < r + 8: continue
        cand = hidden + [(c[0], c[1], r)]
        if plan_check(start, goal, list(prior) + cand, HARD)[0]: hidden = cand
    w = dict(seed=seed, start=start, goal=goal, h0=sc["heading0"][0], cur=sc["cur"][0],
             prior=prior, hidden=np.array(hidden).reshape(-1, 3))
    _W[(seed, n_hidden)] = w
    return w


L_CROP, C_CROP = 24, 1.5
CU, CV = np.meshgrid(-9 + (np.arange(L_CROP) + .5) * C_CROP, -18 + (np.arange(L_CROP) + .5) * C_CROP, indexing="ij")

def field(blocked, goal):
    """Same geodesic field as Phase 9, but from a blocked-cell mask."""
    free = ~blocked; ids = np.arange(10000).reshape(100, 100); rows, cols, val = [], [], []
    gi = tuple(np.minimum(goal.astype(int), 99))
    if blocked[gi]:
        ii = distance_transform_edt(blocked, return_indices=True)[1]; gi = (ii[0][gi], ii[1][gi])
    for di, dj, c in [(1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.4142), (1, -1, 1.4142)]:
        j0, j1 = (0, 100 - dj) if dj >= 0 else (-dj, 100)
        a = (slice(0, 100 - di), slice(j0, j1)); b = (slice(di, 100), slice(j0 + dj, j1 + dj))
        ok = free[a] & free[b]; rows.append(ids[a][ok]); cols.append(ids[b][ok]); val.append(np.full(ok.sum(), c))
    g = csr_matrix((np.concatenate(val), (np.concatenate(rows), np.concatenate(cols))), shape=(10000, 10000))
    d = dijkstra(g, directed=False, indices=int(ids[gi])).reshape(100, 100)
    fin = np.isfinite(d)
    dt, (ii, jj) = distance_transform_edt(~fin, return_indices=True)
    return d[ii, jj] + dt, fin

def crop(pos, h):
    c, s = np.cos(h)[:, None, None], np.sin(h)[:, None, None]
    x = pos[:, 0, None, None] + CU * c - CV * s; y = pos[:, 1, None, None] + CU * s + CV * c
    inside = (x >= 0) & (x < 100) & (y >= 0) & (y < 100)
    return np.clip(x.astype(int), 0, 99), np.clip(y.astype(int), 0, 99), inside

def run(genome, seeds, source="net", noise="low", model=None, record=False, memory=True, n_hidden=N_HIDDEN, trace=None):
    W = [world(s, n_hidden) for s in seeds]; B = len(W); nz = NOISE[noise]; bi = np.arange(B)[:, None, None]
    rng = np.random.default_rng([int(seeds[0]), 9])
    pad = lambda lst: np.stack([np.vstack([a, np.tile([-1000, -1000, .1], (40 - len(a), 1))]) for a in lst])
    truth = dict(obs=pad([np.vstack([w["prior"], w["hidden"]]) for w in W]))
    cur = np.stack([w["cur"] for w in W]); goal = np.stack([w["goal"] for w in W])
    pos = np.stack([w["start"] for w in W]); h = np.array([w["h0"] for w in W])
    prior_raw = np.stack([circles_mask(w["prior"]) for w in W])
    prior_blk = np.stack([circles_mask(w["prior"], 2.0) for w in W])
    border = (X < 1.5) | (X > 98.5) | (Y < 1.5) | (Y > 98.5)
    true_occ = np.stack([circles_mask(np.vstack([w["prior"], w["hidden"]])) for w in W])
    geo = np.stack([field(circles_mask(np.vstack([w["prior"], w["hidden"]]) if source == "true" else w["prior"], 2.0) | border, w["goal"])[0] for w in W])
    L = np.zeros((B, 100, 100), np.float32); pred = np.zeros((B, 100, 100), np.float32)
    speed = np.full(B, .5); prev = np.zeros(B); drift = rng.normal(0, nz["pos"], (B, 2))
    alive, reached = np.ones(B, bool), np.zeros(B, bool); state, rec, conf = None, [], np.zeros(3)
    rel7 = np.deg2rad(np.linspace(-100, 100, 7)); rel_map = np.deg2rad(np.linspace(-100, 100, MAP_RAYS))

    def sonar(rel):
        r = cast_rays(pos[None, :, 0], pos[None, :, 1], h[None], truth, HARD, rel)[0] * HARD.ray_range
        r = r + rng.normal(0, nz["rng"], r.shape)
        r = np.where(rng.random(r.shape) < nz["drop"], 30.0, r)
        r = np.where(rng.random(r.shape) < nz["false"], rng.uniform(3, 27, r.shape), r)
        return np.clip(r, 0, 30)

    for t in range(HARD.max_steps):
        act = alive & ~reached
        if not act.any(): break
        if trace is not None: trace.setdefault("pos", []).append(pos.copy())
        drift = .99 * drift + math.sqrt(1 - .99 ** 2) * rng.normal(0, nz["pos"], (B, 2))
        pe = np.clip(pos + drift, 0, 99.9); he = h + rng.normal(0, nz["head"], B)
        rays = sonar(rel7); rm = sonar(rel_map)
        # --- online sonar map (log-odds) ---
        ang = he[:, None] + rel_map; d = np.stack([np.cos(ang), np.sin(ang)], -1)
        steps = np.arange(1.0, 29.0)
        pts = np.floor(pe[:, None, None] + d[:, :, None] * steps[None, None, :, None]).astype(int)
        free = (steps < rm[..., None] - 1.5) & act[:, None, None] & ((pts >= 0) & (pts < 100)).all(-1)
        mf = np.zeros((B, 100, 100), bool); b3 = np.broadcast_to(bi, free.shape)
        mf[b3[free], pts[..., 0][free], pts[..., 1][free]] = True
        hp = np.floor(pe[:, None] + d * (rm + .3)[..., None]).astype(int)
        ok = (rm < 29.5) & act[:, None] & ((hp > 0) & (hp < 99)).all(-1)
        mh = np.zeros((B, 100, 100), bool); b2 = np.broadcast_to(np.arange(B)[:, None], ok.shape)
        mh[b2[ok], hp[..., 0][ok], hp[..., 1][ok]] = True
        L = np.clip(L + np.where(mh, .9, np.where(mf, -.3, 0)), -2, 3).astype(np.float32)
        # --- prediction network ---
        if model is not None or record:
            i, j, ins = crop(pe, he)
            ev = L[bi, i, j] * ins
            grid = np.stack([np.where(ins, prior_raw[bi, i, j], 1), np.clip(ev, 0, 3) / 3,
                             np.clip(-ev, 0, 2) / 2, mh[bi, i, j] * ins], 1).astype(np.float32)
            vec = np.column_stack([rays / 30, speed / 2, prev]).astype(np.float32)
            ti, tj, tin = crop(pos, h)
            label = np.where(tin, true_occ[bi, ti, tj], True)
            if record: rec.append(((grid * 255).astype(np.uint8), vec, label, act.copy()))
        if model is not None:
            with torch.no_grad():
                logit, state = model(torch.from_numpy(grid)[:, None].to(DEVICE), torch.from_numpy(vec)[:, None].to(DEVICE),
                                     state if memory else None)
            prob = torch.sigmoid(logit[:, 0]).cpu().numpy()
            unseen = (grid[:, 0] < .5) & (ev <= .5) & ins & act[:, None, None]
            g, tru = (prob > .7) & unseen, label & unseen
            conf += [(g & tru).sum(), (g & ~tru).sum(), (~g & tru).sum()]
            for k in np.flatnonzero(act):
                pred[k][i[k][ins[k]], j[k][ins[k]]] = prob[k][ins[k]]
        # --- replan on the estimated map ---
        if t % 5 == 0 and source in ("sensed", "net"):
            for k in np.flatnonzero(act):
                seen = (L[k] > .7) & ~prior_blk[k]                       # only what the chart does not already explain
                extra = [seen]
                if source == "net": extra.insert(0, seen | ((pred[k] > .7) & ~prior_blk[k]))
                me = tuple(np.clip(pe[k].astype(int), 0, 99))
                for e in extra + [np.zeros_like(seen)]:                  # fall back if the estimate closes every route
                    grown = distance_transform_edt(~e) <= 2.0 if e.any() else e
                    f, fin = field(prior_blk[k] | grown | border, goal[k])
                    if fin[max(me[0]-3, 0):me[0]+4, max(me[1]-3, 0):me[1]+4].any(): break
                geo[k] = f
        if trace is not None and t % 5 == 0:
            trace.setdefault("snap", []).append(dict(t=t, geo=geo.copy(), L=L.copy(), pred=pred.copy(), pos=pos.copy()))
        # --- the frozen P9_oracle driver ---
        cs, cc = route_cue(geo, pe[None, :, 0], pe[None, :, 1], he[None])
        g = goal - pe; ga = np.arctan2(g[:, 1], g[:, 0]) - he
        cx, cy = current_at(pos[None, :, 0], pos[None, :, 1], cur); cx, cy = cx[0], cy[0]
        ex, ey = cx + rng.normal(0, nz["cur"], B), cy + rng.normal(0, nz["cur"], B)
        inp = np.column_stack([rays / 30, np.sin(ga), np.cos(ga), np.linalg.norm(g, axis=1) / (100 * math.sqrt(2)),
                               (ex * np.cos(he) + ey * np.sin(he)) / 2, (-ex * np.sin(he) + ey * np.cos(he)) / 2,
                               speed / 2, prev, cs[0], cc[0]])
        steer, thr, _ = forward(genome[None], ARCH, inp[None], np.zeros((1, B, 1)))
        steer, thr = steer[0], thr[0]
        sp = speed + HARD.inertia * (thr * 2 - speed)
        hn = wrap(h + steer * HARD.turn_rate * (.3 + .7 * speed / 2))
        new = pos + np.column_stack([sp * np.cos(hn) + cx, sp * np.sin(hn) + cy]) * HARD.dt
        speed = np.where(act, sp, speed); h = np.where(act, hn, h); prev = np.where(act, steer, prev)
        pos = np.where(act[:, None], new, pos)
        o = truth["obs"]
        hit = ((np.hypot(pos[:, None, 0] - o[..., 0], pos[:, None, 1] - o[..., 1]) - o[..., 2]) < 1.5).any(1)
        hit |= ((pos < 1.5) | (pos > 98.5)).any(1)
        arrived = np.linalg.norm(goal - pos, axis=1) < 4
        reached |= act & arrived & ~hit; alive &= ~(act & hit & ~arrived)
    if trace is not None:
        trace["pos"].append(pos.copy()); trace["W"] = W
    eps = []
    if record:
        g, v, y, a = [np.stack(z, 1) for z in zip(*rec)]
        eps = [(g[k, :a[k].sum()], v[k, :a[k].sum()], y[k, :a[k].sum()]) for k in range(B)]
    return dict(success=reached, crash=~alive, end=pos.copy(), conf=conf, episodes=eps)

def evaluate(genome, seeds, **kw):
    parts = [run(genome, seeds[i:i + BATCH], **kw) for i in range(0, len(seeds), BATCH)]
    return {k: (sum(p[k] for p in parts) if k == "conf" else np.concatenate([p[k] for p in parts])) for k in ("success", "crash", "conf", "end")}


files = sorted(P9_DIR.glob("P9_oracle_s*.npy"))
if not files:
    raise FileNotFoundError(f"No P9_oracle weights in {P9_DIR.resolve()}. Set P9_DIR to the folder with P9_oracle_s0.npy, ...")
VAL = list(range(50_000, 50_000 + N_VAL)); TEST = list(range(300_000, 300_000 + N_TEST))
scores = {f.stem: evaluate(np.load(f), VAL, source="true", noise="none", n_hidden=0)["success"].mean() for f in files}
best_name = max(scores, key=scores.get); DRIVER = np.load(P9_DIR / f"{best_name}.npy")
assert DRIVER.size == ARCH.genome_size(), "weights do not match the 16-16-16-2 network"
print(scores, "-> using", best_name)
print("Sanity check: these should be close to the Phase 9 oracle results (about 0.9 or higher).")


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class SE(nn.Module):
    def __init__(self, c):
        super().__init__(); self.a, self.b = nn.Conv2d(c, max(8, c // 4), 1), nn.Conv2d(max(8, c // 4), c, 1)
    def forward(self, x):
        return x * F.hardsigmoid(self.b(F.relu(self.a(x.mean((2, 3), keepdim=True)))))

def bneck(cin, exp, cout, stride, se):
    layers = [nn.Conv2d(cin, exp, 1, bias=False), nn.GroupNorm(4, exp), nn.ReLU(),
              nn.Conv2d(exp, exp, 3, stride, 1, groups=exp, bias=False), nn.GroupNorm(4, exp), nn.ReLU()]
    if se: layers.append(SE(exp))
    return nn.Sequential(*layers, nn.Conv2d(exp, cout, 1, bias=False), nn.GroupNorm(4, cout))

class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(4, 16, 3, 2, 1, bias=False), nn.GroupNorm(4, 16), nn.Hardswish(),
                                 bneck(16, 16, 16, 2, True), bneck(16, 72, 24, 1, False))
        self.squeeze = nn.Conv2d(24, 8, 1)
        self.gru = nn.GRU(8 * 36 + 9, 96, batch_first=True)
        self.ctx = nn.Linear(96, 16)
        self.dec = nn.Sequential(nn.Conv2d(40, 24, 3, padding=1), nn.Hardswish(),
                                 nn.Upsample(scale_factor=2), nn.Conv2d(24, 12, 3, padding=1), nn.Hardswish(),
                                 nn.Upsample(scale_factor=2), nn.Conv2d(12, 1, 3, padding=1))
    def forward(self, grid, vec, state=None):
        B, T = vec.shape[:2]
        f = self.enc(grid.flatten(0, 1))
        z = torch.cat([F.hardswish(self.squeeze(f)).flatten(1).view(B, T, -1), vec], -1)
        m, state = self.gru(z, state)
        c = self.ctx(m).flatten(0, 1)[:, :, None, None].expand(-1, -1, 6, 6)
        known = torch.maximum(grid[:, :, 0], grid[:, :, 1]).flatten(0, 1)[:, None]
        out = self.dec(torch.cat([f, c], 1)) + 6 * known - 3
        return out.view(B, T, L_CROP, L_CROP), state


MODEL = Predictor().to(DEVICE)
MODEL.load_state_dict(torch.load(WEIGHTS / "predictor.pt", map_location=DEVICE)); MODEL.eval()
FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
CUES = {"prior map only": dict(source="prior"), "prior + sonar": dict(source="sensed"),
        "net (prediction)": dict(source="net", model=MODEL), "true map": dict(source="true")}
COL = {"prior map only": "tab:gray", "prior + sonar": "tab:orange", "net (prediction)": "tab:blue", "true map": "tab:green"}
NOISES = ["none", "low", "high"]
SHOW_NOISE = "low"                      # noise level used in the map figures
DEMO = TEST[:BATCH]                     # same batch as in the evaluation, so routes match the reported numbers

traces, outcome = {}, {}
for name, kw in CUES.items():
    traces[name] = {}
    outcome[name] = run(DRIVER, DEMO, noise=SHOW_NOISE, trace=traces[name], **kw)

def draw_world(ax, w):
    for o in w["prior"]:  ax.add_patch(Circle(o[:2], o[2], color="0.6"))
    for o in w["hidden"]: ax.add_patch(Circle(o[:2], o[2], color="tab:red", alpha=.8))
    ax.plot(*w["start"], "ko", ms=7); ax.plot(*w["goal"], "*", color="gold", mec="k", ms=15)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal")

def path_of(name, k):
    p = np.stack(traces[name]["pos"])[:, k]
    moved = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9]
    return p[moved]

def planned_route(geo, p):
    route = [p.copy()]
    for _ in range(300):
        i, j = np.clip(p.astype(int), 1, 98)
        a, b = np.unravel_index(geo[i-1:i+2, j-1:j+2].argmin(), (3, 3))
        q = np.array([i + a - .5, j + b - .5])
        if np.allclose(q, p): break
        p = q; route.append(p)
    return np.array(route)

def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight"); plt.close("all")


fig, axes = plt.subplots(2, 3, figsize=(16, 11))
for k, ax in enumerate(axes.ravel()):
    draw_world(ax, traces["true map"]["W"][k])
    for name in CUES:
        p = path_of(name, k); ax.plot(*p.T, color=COL[name], lw=1.8, label=name)
        if outcome[name]["crash"][k]: ax.plot(*p[-1], "x", color=COL[name], ms=11, mew=3)
    ax.set_title(f"world {DEMO[k]} | " + ("net reached the goal" if outcome["net (prediction)"]["success"][k] else "net failed"))
axes[0, 0].legend(fontsize=8, loc="upper left")
fig.suptitle(f"Routes, noise = {SHOW_NOISE}")
save(fig, "1_routes")


gain = np.flatnonzero(outcome["net (prediction)"]["success"] & ~outcome["prior map only"]["success"])
K = int(gain[0]) if len(gain) else 0          # an illustrative case: net succeeds where the map alone fails
tr = traces["net (prediction)"]; w = tr["W"][K]; full = np.stack(tr["pos"])[:, K]
last = len(path_of("net (prediction)", K)) - 1
fig, axes = plt.subplots(2, 3, figsize=(16, 11))
for ax, idx in zip(axes.ravel(), np.linspace(1, max(1, last // 5), 6).astype(int)):
    sn = tr["snap"][min(idx, len(tr["snap"]) - 1)]
    draw_world(ax, w)
    seen = sn["L"][K] > .7
    guess = (sn["pred"][K] > .7) & ~seen & ~circles_mask(w["prior"], 1.0)
    ax.plot(X[seen], Y[seen], "s", color="tab:orange", ms=2.5)
    ax.plot(X[guess], Y[guess], "s", color="tab:blue", ms=2.5, alpha=.6)
    ax.plot(*planned_route(sn["geo"][K], sn["pos"][K]).T, "k--", lw=1.2)
    ax.plot(*full[:sn["t"] + 1].T, color="tab:blue", lw=2)
    ax.plot(*sn["pos"][K], "o", color="tab:blue", mec="k", ms=9)
    ax.set_title(f"step {sn['t']}")
fig.suptitle(f"World {DEMO[K]}: sonar map, prediction and planned route")
save(fig, "2_step_by_step")


sn = tr["snap"][-1]
truth = circles_mask(np.vstack([w["prior"], w["hidden"]]))
panels = [("known map", circles_mask(w["prior"])), ("sonar evidence", 1 / (1 + np.exp(-2 * sn["L"][K]))),
          ("predicted probability", sn["pred"][K]), ("true map", truth)]
fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
for ax, (title, img) in zip(axes, panels):
    im = ax.imshow(np.asarray(img, float).T, origin="lower", cmap="magma", vmin=0, vmax=1, extent=(0, 100, 0, 100))
    ax.plot(*path_of("net (prediction)", K).T, color="cyan", lw=1.5); ax.set_title(title)
fig.colorbar(im, ax=axes, fraction=.012)
fig.savefig(FIG / "3_predicted_map.png", dpi=150, bbox_inches="tight"); plt.close("all")


ALL = dict(CUES, **{"net, no memory": dict(source="net", model=MODEL, memory=False)})
COL["net, no memory"] = "tab:purple"
R = {(n, name): evaluate(DRIVER, TEST, noise=n, **kw) for n in NOISES for name, kw in ALL.items()}
boot = np.random.default_rng(0).integers(0, len(TEST), (4000, len(TEST)))
def ci(x):
    x = np.asarray(x, float); b = x[boot].mean(1)
    return x.mean(), np.quantile(b, .025), np.quantile(b, .975)

# success rate with 95% confidence intervals
fig, ax = plt.subplots(figsize=(11, 4.5))
for i, name in enumerate(ALL):
    v = np.array([ci(R[n, name]["success"]) for n in NOISES])
    ax.bar(np.arange(3) + (i - 2) * .16, v[:, 0], .16, yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], capsize=3, color=COL[name], label=name)
ax.set_xticks(range(3), NOISES); ax.set_xlabel("noise"); ax.set_ylabel("success rate"); ax.set_ylim(0, 1)
ax.legend(ncol=3, fontsize=8); ax.grid(axis="y", alpha=.3); save(fig, "4_success")


# paired gain: the same worlds for both methods
pairs = [("prediction gain: net - sonar", "net (prediction)", "prior + sonar"),
         ("memory gain: net - no memory", "net (prediction)", "net, no memory")]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, (title, a_, b_) in zip(axes, pairs):
    for i, n in enumerate(NOISES):
        m, lo, hi = ci(R[n, a_]["success"].astype(float) - R[n, b_]["success"])
        ax.errorbar(i, 100 * m, yerr=[[100 * (m - lo)], [100 * (hi - m)]], fmt="o", capsize=5, color="k")
        print(f"{title:30s} {n:5s} {100*m:+5.1f} points  [{100*lo:+.1f}, {100*hi:+.1f}]")
    ax.axhline(0, color="red", lw=1); ax.set_xticks(range(3), NOISES); ax.set_title(title)
axes[0].set_ylabel("success difference (points)"); save(fig, "5_paired_gain")


# how episodes end
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for ax, n in zip(axes, NOISES):
    ok = np.array([R[n, m]["success"].mean() for m in ALL]); hit = np.array([R[n, m]["crash"].mean() for m in ALL])
    for vals, bottom, lab, c in [(ok, 0, "goal", "tab:green"), (hit, ok, "collision", "tab:red"), (1 - ok - hit, ok + hit, "timeout", "0.6")]:
        ax.bar(range(len(ALL)), vals, bottom=bottom, color=c, label=lab)
    ax.set_xticks(range(len(ALL)), list(ALL), rotation=35, ha="right"); ax.set_title(f"noise = {n}")
axes[0].legend(); save(fig, "6_outcomes")


# what does it collide with, and where?
def kind(seed, p):
    w = world(seed)
    if (p < 1.6).any() or (p > 98.4).any(): return "border"
    near = lambda obs: min((np.linalg.norm(p - o[:2]) - o[2] for o in obs), default=1e9)
    return "random obstacle" if near(w["hidden"]) < near(w["prior"]) else "known obstacle"

kinds = ["known obstacle", "random obstacle", "border"]
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for i, k_ in enumerate(kinds):
    for j, name in enumerate(ALL):
        r = R[SHOW_NOISE, name]
        v = sum(kind(s, p) == k_ for s, p, c in zip(TEST, r["end"], r["crash"]) if c) / len(TEST)
        axes[0].bar(i + (j - 2) * .16, v, .16, color=COL[name], label=name if i == 0 else None)
axes[0].set_xticks(range(3), kinds); axes[0].set_ylabel("share of all episodes"); axes[0].legend(fontsize=8)
axes[0].set_title(f"collision type, noise = {SHOW_NOISE}")
r = R[SHOW_NOISE, "net (prediction)"]; p = r["end"][r["crash"]]
if len(p):
    h = axes[1].hist2d(p[:, 0], p[:, 1], bins=20, range=[[0, 100], [0, 100]], cmap="Reds"); fig.colorbar(h[3], ax=axes[1])
axes[1].set_aspect("equal"); axes[1].set_title("where net collides"); save(fig, "7_collisions")


# prediction quality on cells neither on the map nor seen
q = {}
for n in NOISES:
    tp, fp, fn = R[n, "net (prediction)"]["conf"]
    q[n] = dict(recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1))
ax = pd.DataFrame(q).T.plot.bar(figsize=(8, 4), rot=0); ax.set_ylim(0, 1); ax.set_title("prediction of unseen obstacle cells")
save(ax.figure, "8_prediction_quality")


# original driver against the fine-tuned copy (from the saved results of the main notebook)
if (_ROOT / "docs" / "evolved_driver" / "results.csv").exists():
    res = pd.read_csv(_ROOT / "docs" / "evolved_driver" / "results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, n in zip(axes, NOISES):
        if not (res.noise == n).any(): continue
        res[res.noise == n].pivot_table(index="cue", columns="driver", values="success").plot.bar(ax=ax, rot=35)
        ax.set_title(f"noise = {n}"); ax.set_ylim(0, 1); ax.set_xlabel("")
    save(fig, "9_original_vs_finetuned")
