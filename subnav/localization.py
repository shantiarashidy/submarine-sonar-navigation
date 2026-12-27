"""Position-drift correction by matching sonar returns to the charted map."""
import math

import numpy as np

from .grid import NG, RES

_OFF = np.arange(-6, 6.01, 0.5)
OFFS = np.stack(np.meshgrid(_OFF, _OFF, indexing="ij"), -1).reshape(-1, 2)

def localise(sdf, pm, hits, valid, bias, P, sig_r, temp):
    """Grid-based Bayes filter for the position drift: try many shifts, score how well the sonar returns fit the chart."""
    sig = math.sqrt(0.5 ** 2 + sig_r ** 2)
    for k in range(len(pm)):
        p = hits[k][valid[k]] - bias[k]
        if len(p) < 4: continue
        q = p[None] - OFFS[:, None]                                  # (offsets, returns, 2)
        i = np.clip((q / RES).astype(int), 0, NG - 1)
        r = sdf[k][i[..., 0], i[..., 1]]
        fit = np.log(0.15 + np.exp(-0.5 * (r / sig) ** 2)).sum(1) / temp
        fit -= 0.5 * np.einsum("oi,ij,oj->o", OFFS, np.linalg.inv(P[k]), OFFS)
        w = np.exp(fit - fit.max()); w /= w.sum()
        mean = w @ OFFS; dev = OFFS - mean
        bias[k] += mean
        P[k] = (dev * w[:, None]).T @ dev + np.eye(2) * 0.02
    return bias, P
