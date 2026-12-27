"""Simulated sonar, water current and beam filtering."""
import numpy as np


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


def median_beams(r, width=5):
    """Median over neighbouring beams: removes isolated false returns and drop-outs, reduces range noise."""
    pad = np.pad(r, ((0, 0), (width // 2, width // 2)), mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, width, axis=1), axis=-1)
