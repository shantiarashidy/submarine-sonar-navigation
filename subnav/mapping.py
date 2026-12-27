"""Online sonar occupancy map (log-odds), clearance map and predictor inputs."""
import numpy as np
from scipy.ndimage import distance_transform_edt

from .grid import RES

L_CROP, C_CROP = 24, 1.5       # predictor window: cells per side, cell size (m)
CU, CV = np.meshgrid(-9 + (np.arange(L_CROP) + .5) * C_CROP,
                     -18 + (np.arange(L_CROP) + .5) * C_CROP, indexing="ij")


def update_map(L, pe, d, rf, sig_r, act):
    """Add one sonar sweep. Returns the new log-odds map and the cells hit in this sweep."""
    B = len(pe)
    bi = np.arange(B)[:, None, None]
    steps = np.arange(1.0, 29.0)
    pts = np.floor(pe[:, None, None] + d[:, :, None] * steps[None, None, :, None]).astype(int)
    free = (steps < rf[..., None] - 1.5 - sig_r) & act[:, None, None] & ((pts >= 0) & (pts < 100)).all(-1)
    mf = np.zeros((B, 100, 100), bool)
    b3 = np.broadcast_to(bi, free.shape)
    mf[b3[free], pts[..., 0][free], pts[..., 1][free]] = True
    hp = np.floor(pe[:, None] + d * (rf + .3)[..., None]).astype(int)
    ok = (rf < 29.5) & act[:, None] & ((hp > 0) & (hp < 99)).all(-1)
    mh = np.zeros((B, 100, 100), bool)
    b2 = np.broadcast_to(np.arange(B)[:, None], ok.shape)
    mh[b2[ok], hp[..., 0][ok], hp[..., 1][ok]] = True
    L = np.clip(L + np.where(mh, .9, np.where(mf, -.3, 0)), -2, 3).astype(np.float32)
    return L, mh


def clearance(sdf, occ):
    """Combine the charted signed distance with the distance to newly mapped cells."""
    if not occ.any():
        return sdf
    dist = distance_transform_edt(~np.kron(occ, np.ones((2, 2), bool))) * RES
    return np.minimum(sdf, dist - .25)


def crop(pos, h):
    """Grid indices of the vehicle-aligned window in front of each vehicle."""
    c, s = np.cos(h)[:, None, None], np.sin(h)[:, None, None]
    x = pos[:, 0, None, None] + CU * c - CV * s
    y = pos[:, 1, None, None] + CU * s + CV * c
    inside = (x >= 0) & (x < 100) & (y >= 0) & (y < 100)
    return np.clip(x.astype(int), 0, 99), np.clip(y.astype(int), 0, 99), inside
