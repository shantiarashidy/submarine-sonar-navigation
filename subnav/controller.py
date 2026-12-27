"""Predictive controller: simulate candidate manoeuvres, then apply the first action of the cheapest."""
import numpy as np

from .config import HARD
from .grid import RES, bilinear


def candidates(H):
    """Steering sequences (two segments) x throttle levels."""
    st = np.array([-1, -.6, -.3, 0, .3, .6, 1.0]); out = []
    for thr in (0.15, 0.45, 0.7, 1.0):
        for a in st:
            for b in (-1, 0, 1.0):
                for sw in (4, 9):
                    s = np.full(H, b); s[:sw] = a; out.append((s, thr))
    return np.stack([o[0] for o in out]), np.array([o[1] for o in out])


class StuckDetector:
    """Relaxes the safety margins for a while when the distance to the goal stops falling."""

    def __init__(self, batch, patience):
        self.patience = patience
        self.best = np.full(batch, 1e9)
        self.stall = np.zeros(batch, int)
        self.tight = np.zeros(batch, int)

    def update(self, here):
        better = here < self.best - 2.0
        self.best = np.where(better, here, self.best)
        self.stall = np.where(better, 0, self.stall + 1)
        start = (self.stall > self.patience) & (self.tight == 0)
        self.tight = np.where(start, 50, np.maximum(self.tight - 1, 0))
        self.stall[start] = 0
        self.best[start] = here[start]
        return self.tight


def choose_action(cfg, S, T, clear, geo, goal, pe, h_est, speed, prev, cur_est, d, rf, tight):
    """Return (steer, throttle) for every episode in the batch."""
    B, (K, H) = len(pe), S.shape
    hard = np.where(tight > 0, 1.6, cfg.hard)[:, None]
    safe = np.where(tight > 0, 2.0, cfg.safe)[:, None]
    w_scan = np.where(tight > 0, cfg.w_scan * .25, cfg.w_scan)[:, None]
    scan_safe = np.where(tight > 0, 1.8, cfg.scan_safe)[:, None]
    kk = np.arange(B)[:, None]
    v = np.repeat(speed[:, None], K, 1); th = np.repeat(h_est[:, None], K, 1)
    x = np.repeat(pe[:, 0, None], K, 1); y = np.repeat(pe[:, 1, None], K, 1)
    rel = d * rf[..., None]; seen_now = (rf < 29.5)          # current echoes, relative to the vehicle
    rel = np.where(seen_now[..., None], rel, 1e4)
    cost = np.zeros((B, K)); dead = np.zeros((B, K), bool); done = np.zeros((B, K), bool); best_geo = np.full((B, K), 1e9)
    for s in range(H):
        v_new = v + HARD.inertia * (T[None] * 2 - v)
        th = th + S[None, :, s] * HARD.turn_rate * (.3 + .7 * v / 2); v = v_new
        x = x + (v * np.cos(th) + cur_est[:, 0, None]) * HARD.dt
        y = y + (v * np.sin(th) + cur_est[:, 1, None]) * HARD.dt
        c = bilinear(clear, kk, x, y, RES)
        g = bilinear(geo, kk, x, y, 1.0)
        live = ~dead & ~done
        if cfg.w_scan > 0 and s < 12 and s % 2 == 1:
            dx = (x - pe[:, 0, None])[:, :, None] - rel[:, None, :, 0]
            dy = (y - pe[:, 1, None])[:, :, None] - rel[:, None, :, 1]
            cs_ = np.sqrt((dx * dx + dy * dy).min(-1))
            cost += np.where(live, w_scan * 2 * np.maximum(scan_safe - cs_, 0) ** 2 * (1 - .5 * s / H), 0)
        hit = live & (c < hard)
        cost += np.where(hit, cfg.w_hit * (1.5 - s / H) + 40 * (hard - c), 0)
        cost += np.where(live, cfg.w_clear * np.maximum(safe - c, 0) ** 2 * (1 - .5 * s / H), 0)
        dead |= hit
        best_geo = np.where(~dead & ~done, np.minimum(best_geo, g), best_geo)
        arrive = live & ~hit & (np.hypot(x - goal[:, 0, None], y - goal[:, 1, None]) < 3.5)
        cost -= np.where(arrive, 100 - s, 0); done |= arrive
    g_end = bilinear(geo, kk, x, y, 1.0)
    best_geo = np.where(best_geo > 1e8, g_end + 20, best_geo)
    cost += np.where(dead, best_geo, .7 * g_end + .3 * best_geo)
    cost += .4 * np.abs(S[None, :, 0] - prev[:, None])
    cost += cfg.w_idle * (1 - T[None])
    if cfg.no_idle: cost += np.where((tight > 0)[:, None] & (T[None] < .2), 1000.0, 0.0)
    best = cost.argmin(1)
    return S[best, 0], T[best]
