"""Global route: cost-weighted shortest path to the goal."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

_IDS = np.arange(10000).reshape(100, 100)
_EDGES = []
for di, dj, c in [(1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.4142), (1, -1, 1.4142)]:
    j0, j1 = (0, 100 - dj) if dj >= 0 else (-dj, 100)
    _EDGES.append(((slice(0, 100 - di), slice(j0, j1)), (slice(di, 100), slice(j0 + dj, j1 + dj)), c))

def route_field(clear, goal, cfg):
    """Distance-to-goal that prefers wide water but never closes a passage the hull fits through."""
    c1 = (clear[0::2, 0::2] + clear[1::2, 0::2] + clear[0::2, 1::2] + clear[1::2, 1::2]) / 4
    free = c1 > cfg.block
    price = 1.0 + cfg.w_route * np.maximum(cfg.prefer - c1, 0) ** 2
    gi = tuple(np.minimum(goal.astype(int), 99))
    if not free[gi]:
        ii = distance_transform_edt(~free, return_indices=True)[1]; gi = (ii[0][gi], ii[1][gi])
    rows, cols, val = [], [], []
    for a, b, c in _EDGES:
        ok = free[a] & free[b]
        rows.append(_IDS[a][ok]); cols.append(_IDS[b][ok]); val.append(c * (price[a][ok] + price[b][ok]) / 2)
    g = csr_matrix((np.concatenate(val), (np.concatenate(rows), np.concatenate(cols))), shape=(10000, 10000))
    d = dijkstra(g, directed=False, indices=int(_IDS[gi])).reshape(100, 100)
    fin = np.isfinite(d)
    dt, (ii, jj) = distance_transform_edt(~fin, return_indices=True)
    return d[ii, jj] + 3 * dt, fin
