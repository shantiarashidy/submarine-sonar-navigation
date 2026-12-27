"""Grid definitions shared by the other modules. The arena is 100 m x 100 m."""
import numpy as np

XY = np.arange(100) + 0.5
X, Y = np.meshgrid(XY, XY, indexing="ij")          # 1 m grid: mapping and route planning

RES = 0.5
NG = int(100 / RES)
GXY = (np.arange(NG) + .5) * RES
GX, GY = np.meshgrid(GXY, GXY, indexing="ij")      # 0.5 m grid: clearance


def circles_mask(obs, grow=0.0):
    m = np.zeros((100, 100), bool)
    for ox, oy, r in obs:
        if r > 0.5: m |= (X - ox) ** 2 + (Y - oy) ** 2 < (r + grow) ** 2
    return m


def chart_sdf(prior):
    """Signed distance to the charted obstacles and the arena border."""
    d = np.minimum(np.minimum(GX, 100 - GX), np.minimum(GY, 100 - GY))
    for ox, oy, r in prior:
        d = np.minimum(d, np.hypot(GX - ox, GY - oy) - r)
    return d

def bilinear(F, k, x, y, res):
    n = F.shape[1]
    u = np.clip(x / res - .5, 0, n - 1.001); v = np.clip(y / res - .5, 0, n - 1.001)
    i, j = u.astype(int), v.astype(int); a, b = u - i, v - j
    return ((F[k, i, j] * (1 - a) + F[k, i + 1, j] * a) * (1 - b) +
            (F[k, i, j + 1] * (1 - a) + F[k, i + 1, j + 1] * a) * b)
