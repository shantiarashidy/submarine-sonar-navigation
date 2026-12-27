"""Seeded world generation: a charted map plus hidden obstacles placed along the charted route."""
import heapq
import json
from dataclasses import asdict

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .config import HARD

N_HIDDEN = 3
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


_W = {}


def make_world(seed, n_hidden=N_HIDDEN):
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
