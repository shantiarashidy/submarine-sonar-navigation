"""Closed-loop simulation: sense, estimate, map, plan, control, move."""
import math

import numpy as np

from .config import HARD, NOISE, ControllerConfig
from .controller import StuckDetector, candidates, choose_action
from .grid import bilinear, chart_sdf, circles_mask
from .localization import localise
from .mapping import clearance, crop, update_map
from .planning import route_field
from .sensors import cast_rays, current_at, median_beams, wrap
from .worlds import N_HIDDEN, make_world

MAP_RAYS = 61
BATCH = 32
SOURCES = ("prior", "sensed", "net", "true")


def simulate(seeds, source="sensed", noise="low", cfg=None, predict=None, n_hidden=N_HIDDEN, trace=None):
    """Run one batch of episodes.

    source: 'prior' (chart only), 'sensed' (chart + sonar), 'net' (chart + sonar + predictor)
            or 'true' (every obstacle known). 'net' requires predict(grid, vec, state).
    trace:  pass a dict to receive positions, position errors and worlds.
    """
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    if source == "net" and predict is None:
        raise ValueError("source='net' needs a predict function")
    cfg = cfg or ControllerConfig()
    W = [make_world(s, n_hidden) for s in seeds]
    B = len(W)
    nz = NOISE[noise]
    bi = np.arange(B)[:, None, None]
    rng = np.random.default_rng([int(seeds[0]), 9])     # noise depends on the first seed of the batch

    pad = lambda lst: np.stack([np.vstack([a, np.tile([-1000, -1000, .1], (40 - len(a), 1))]) for a in lst])
    all_obs = [np.vstack([w["prior"], w["hidden"]]) for w in W]
    truth = dict(obs=pad(all_obs))
    cur = np.stack([w["cur"] for w in W])
    goal = np.stack([w["goal"] for w in W])
    pos = np.stack([w["start"] for w in W])
    h = np.array([w["h0"] for w in W])
    prior_raw = np.stack([circles_mask(w["prior"]) for w in W])
    near_chart = np.stack([circles_mask(w["prior"], 1.2) for w in W])
    sdf = np.stack([chart_sdf(w["prior"]) for w in W])
    clear = np.stack([chart_sdf(o) for o in all_obs]) if source == "true" else sdf.copy()
    geo = np.stack([route_field(clear[k], goal[k], cfg)[0] for k in range(B)])

    S, T = candidates(cfg.horizon)
    L = np.zeros((B, 100, 100), np.float32)
    pred = np.zeros((B, 100, 100), np.float32)
    speed, prev = np.full(B, .5), np.zeros(B)
    drift = rng.normal(0, nz["pos"], (B, 2))
    bias = np.zeros((B, 2))
    Pk = np.tile(np.eye(2) * max(nz["pos"], .05) ** 2, (B, 1, 1))
    alive, reached = np.ones(B, bool), np.zeros(B, bool)
    state = h_est = cur_est = None
    stuck = StuckDetector(B, cfg.patience)
    rel7 = np.deg2rad(np.linspace(-100, 100, 7))
    rel_map = np.deg2rad(np.linspace(-100, 100, MAP_RAYS))

    def sonar(rel):
        r = cast_rays(pos[None, :, 0], pos[None, :, 1], h[None], truth, HARD, rel)[0] * HARD.ray_range
        r = r + rng.normal(0, nz["rng"], r.shape)
        r = np.where(rng.random(r.shape) < nz["drop"], 30.0, r)
        r = np.where(rng.random(r.shape) < nz["false"], rng.uniform(3, 27, r.shape), r)
        return np.clip(r, 0, 30)

    for t in range(HARD.max_steps):
        act = alive & ~reached
        if not act.any():
            break
        if trace is not None:
            trace.setdefault("pos", []).append(pos.copy())

        # noisy sensors (the order of the random draws matters for reproducibility)
        drift = .99 * drift + math.sqrt(1 - .99 ** 2) * rng.normal(0, nz["pos"], (B, 2))
        pm = pos + drift
        hm = h + rng.normal(0, nz["head"], B)
        rays = sonar(rel7)                              # used only as predictor input
        rm = sonar(rel_map)
        cx, cy = current_at(pos[None, :, 0], pos[None, :, 1], cur)
        meas = np.column_stack([cx[0], cy[0]]) + rng.normal(0, nz["cur"], (B, 2))

        # state estimation
        cur_est = meas if cur_est is None else .7 * cur_est + .3 * meas
        h_est = hm if h_est is None else wrap(h_est + .4 * wrap(hm - h_est))
        ang = h_est[:, None] + rel_map
        d = np.stack([np.cos(ang), np.sin(ang)], -1)
        rf = median_beams(rm, cfg.median) if cfg.median > 1 else rm
        sig_r = nz["rng"] / math.sqrt(2) if cfg.median > 1 else nz["rng"]
        if cfg.localize and nz["pos"] > 0:
            bias *= .99
            Pk = .99 ** 2 * Pk + np.eye(2) * (1 - .99 ** 2) * nz["pos"] ** 2
            hits = pm[:, None] + d * rf[..., None]
            bias, Pk = localise(sdf, pm, hits, (rf < 29.5) & act[:, None], bias, Pk, sig_r, cfg.temp)
        pe = np.clip(pm - bias, 0, 99.9)
        if trace is not None:
            trace.setdefault("err", []).append(np.where(act, np.linalg.norm(pe - pos, axis=1), np.nan))

        L, mh = update_map(L, pe, d, rf, sig_r, act)

        if source == "net":
            i, j, ins = crop(pe, h_est)
            ev = L[bi, i, j] * ins
            grid = np.stack([np.where(ins, prior_raw[bi, i, j], 1), np.clip(ev, 0, 3) / 3,
                             np.clip(-ev, 0, 2) / 2, mh[bi, i, j] * ins], 1).astype(np.float32)
            vec = np.column_stack([rays / 30, speed / 2, prev]).astype(np.float32)
            prob, state = predict(grid, vec, state)
            for k in np.flatnonzero(act):
                pred[k][i[k][ins[k]], j[k][ins[k]]] = prob[k][ins[k]]

        # clearance map every 3 steps, route every 6
        if source in ("sensed", "net") and t % 3 == 0:
            for k in np.flatnonzero(act):
                seen = (L[k] > cfg.seen_thr) & ~near_chart[k]
                guess = ((pred[k] > .85) & ~near_chart[k] & (L[k] > -.5)
                         if source == "net" else np.zeros_like(seen))
                clear[k] = clearance(sdf[k], seen | guess)
                if t % 6 == 0:
                    me = tuple(np.clip(pe[k].astype(int), 0, 99))
                    for cm in (clear[k], clear[k] + .8, sdf[k]):    # relax if every route is closed
                        f, fin = route_field(cm, goal[k], cfg)
                        if fin[max(me[0]-3, 0):me[0]+4, max(me[1]-3, 0):me[1]+4].any():
                            break
                    geo[k] = f

        here = bilinear(geo, np.arange(B)[:, None], np.clip(pe[:, 0, None], 0, 99.9),
                        np.clip(pe[:, 1, None], 0, 99.9), 1.0)[:, 0]
        tight = stuck.update(here)
        steer, thr = choose_action(cfg, S, T, clear, geo, goal, pe, h_est, speed, prev, cur_est, d, rf, tight)

        # true dynamics
        sp = speed + HARD.inertia * (thr * 2 - speed)
        turn = steer * HARD.turn_rate * (.3 + .7 * speed / 2)
        hn = wrap(h + turn)
        new = pos + np.column_stack([sp * np.cos(hn) + cx[0], sp * np.sin(hn) + cy[0]]) * HARD.dt
        speed = np.where(act, sp, speed)
        h = np.where(act, hn, h)
        prev = np.where(act, steer, prev)
        h_est = wrap(h_est + turn)
        pos = np.where(act[:, None], new, pos)

        o = truth["obs"]
        hit = ((np.hypot(pos[:, None, 0] - o[..., 0], pos[:, None, 1] - o[..., 1]) - o[..., 2]) < 1.5).any(1)
        hit |= ((pos < 1.5) | (pos > 98.5)).any(1)
        arrived = np.linalg.norm(goal - pos, axis=1) < 4
        reached |= act & arrived & ~hit
        alive &= ~(act & hit & ~arrived)

    if trace is not None:
        trace["pos"].append(pos.copy())
        trace["W"] = W
    return dict(success=reached, crash=~alive, end=pos.copy())


def evaluate(seeds, batch=BATCH, **kw):
    """Run many episodes in batches. Keep batch=32 to reproduce the reported numbers."""
    parts = [simulate(seeds[i:i + batch], **kw) for i in range(0, len(seeds), batch)]
    return {k: np.concatenate([p[k] for p in parts]) for k in ("success", "crash", "end")}
