"""Manuscript-matched four-connected occupancy-constrained risk-aware A*."""
import heapq
import math
import numpy as np
from scipy.ndimage import convolve, distance_transform_edt, label


def binary_density(blocked, kernel_size=5):
    """D(q) = number of blocked cells / number of in-grid cells in W(q)."""
    if kernel_size < 1 or kernel_size % 2 != 1:
        raise ValueError('kernel_size must be positive and odd')
    kernel = np.ones((kernel_size,kernel_size), dtype=np.float32)
    numerator = convolve(np.asarray(blocked, dtype=np.float32), kernel,
                         mode='constant', cval=0)
    denominator = convolve(np.ones_like(blocked, dtype=np.float32), kernel,
                           mode='constant', cval=0)
    return numerator / denominator


def risk_field(p_occ, blocked, *, alpha=1.0, beta=1.0,
               speed_mps=10.0, v0=10.0, mode='density', window=5):
    """Eq. (13): R = alpha*p_occ + beta*Gamma(v)*D; no clipping."""
    p_occ = np.asarray(p_occ, dtype=np.float32)
    if mode == 'pointwise':
        return alpha * p_occ
    if mode not in ('density', 'speed'):
        raise ValueError(mode)
    if speed_mps < 0 or v0 <= 0:
        raise ValueError('Speed must be nonnegative and v0 positive')
    gamma = 1.0 if mode == 'density' else speed_mps / v0
    return alpha * p_occ + beta * gamma * binary_density(blocked, window)


def connectivity(blocked):
    return label(~np.asarray(blocked, dtype=bool),
                 structure=np.array([[0,1,0],[1,1,1],[0,1,0]], dtype=np.uint8))[0]


def nearest_free_cell(point, free_mask):
    """Nearest free cell in Euclidean grid distance; returns (cell, distance cells)."""
    free_mask = np.asarray(free_mask, dtype=bool)
    if not free_mask.any():
        return None, math.inf
    if free_mask[point]:
        return point, 0.0
    dist, inds = distance_transform_edt(~free_mask, return_indices=True)
    r, c = point
    found = (int(inds[0,r,c]), int(inds[1,r,c]))
    return found, float(dist[point])


def astar_4(blocked, risk, start, goal, resolution, lambda_risk=1.0, labels=None, return_info=False):
    """Manuscript Eq. (14), four-connected, admissible Manhattan heuristic.

    Return list[(row,col)] or None. Blocked endpoints are hard failures.
    Deterministic tie-break order: up, down, left, right.
    """
    blocked = np.asarray(blocked, dtype=bool)
    risk = np.asarray(risk, dtype=np.float32)
    if blocked.shape != risk.shape or risk.ndim != 2:
        raise ValueError('blocked/risk must be same 2-D shape')
    if lambda_risk < 0 or (risk < 0).any() or not np.isfinite(risk).all():
        raise ValueError('Nonnegative finite risk and lambda required')
    h, w = blocked.shape
    expanded=0; popped=0
    def result(path):
        return (path, {"expanded":expanded,"popped":popped}) if return_info else path
    if not (0 <= start[0] < h and 0 <= start[1] < w and
            0 <= goal[0] < h and 0 <= goal[1] < w):
        return result(None)
    if blocked[start] or blocked[goal]:
        return result(None)
    if labels is not None and labels[start] != labels[goal]:
        return result(None)
    if start == goal:
        return result([start])
    g = np.full((h,w), np.inf, dtype=np.float64)
    parent = np.full((h,w), -1, dtype=np.int32)
    closed = np.zeros((h,w), dtype=bool)
    g[start] = 0.0
    heuristic = lambda row,col: (abs(row-goal[0])+abs(col-goal[1]))*resolution
    counter = 0
    heap = [(heuristic(*start), counter, 0.0, start[0], start[1])]
    while heap:
        popped+=1
        _, _, cost, row, col = heapq.heappop(heap)
        if closed[row,col]:
            continue
        if cost > g[row,col] + 1.e-12:
            continue
        closed[row,col] = True
        expanded+=1
        if (row,col) == goal:
            path = [goal]
            j = row*w+col
            while j != start[0]*w+start[1]:
                j = int(parent[j//w, j%w])
                if j < 0:
                    raise RuntimeError('Broken A* parent chain')
                path.append((j//w, j%w))
            return result(path[::-1])
        for dr,dc in ((-1,0),(1,0),(0,-1),(0,1)):
            nr,nc = row+dr,col+dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            if blocked[nr,nc] or closed[nr,nc]:
                continue
            updated = cost + resolution * (1.0 + lambda_risk*float(risk[nr,nc]))
            if updated < g[nr,nc] - 1.e-12:
                g[nr,nc] = updated
                parent[nr,nc] = row*w+col
                counter += 1
                heapq.heappush(heap,(updated+heuristic(nr,nc),counter,updated,nr,nc))
    return result(None)


def evaluate_path(path, gt_blocked, resolution):
    """Path collision is per ground-truth occupied CELL, not vehicle swept area."""
    if path is None:
        return {'failed':1, 'collision':0, 'path_length_m':None, 'safe_success':0}
    coll = int(any(gt_blocked[r,c] for r,c in path))
    return {'failed':0,'collision':coll,
            'path_length_m':float((len(path)-1)*resolution),
            'safe_success':int(not coll)}


def inflated_occupancy(blocked, radius_m, resolution):
    """Hard costmap inflation by the Euclidean distance to an occupied cell.

    This baseline expands occupied cell *centres* by the specified distance.
    It is not equivalent to the oriented vehicle rectangular footprint.
    """
    if radius_m < 0 or resolution <= 0:
        raise ValueError('Invalid inflation radius or resolution')
    blocked=np.asarray(blocked,dtype=bool)
    if not blocked.any():return blocked.copy()
    distances=distance_transform_edt(~blocked)*resolution
    return distances<=radius_m+1.e-10


def clearance_risk(blocked, resolution, decay_m=.8, mode='exponential'):
    """Classical distance-to-obstacle cost; no model probabilities used."""
    if resolution<=0 or decay_m<=0:raise ValueError('Invalid clearance parameters')
    blocked=np.asarray(blocked,dtype=bool)
    if not blocked.any():return np.zeros(blocked.shape,dtype=np.float32)
    dist=distance_transform_edt(~blocked)*resolution
    if mode=='exponential':return np.exp(-dist/decay_m).astype(np.float32)
    if mode=='linear':return np.clip(1.-dist/decay_m,0,1).astype(np.float32)
    raise ValueError(mode)
