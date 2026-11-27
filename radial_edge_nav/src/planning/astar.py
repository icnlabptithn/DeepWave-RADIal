from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple

import numpy as np


def astar_grid(
    occ: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    cost_extra: Optional[np.ndarray] = None,
    connectivity: int = 4,
) -> Optional[List[Tuple[int, int]]]:
    '''
    A* on a 2D occupancy grid.

    occ: (H,W) bool/0-1 where True/1 means occupied (blocked)
    start, goal: (y,x)
    cost_extra: (H,W) non-negative float extra step cost per cell (e.g., lambda * risk)
    connectivity: 4 or 8
    '''
    H, W = occ.shape
    sy, sx = start
    gy, gx = goal
    if not (0 <= sy < H and 0 <= sx < W and 0 <= gy < H and 0 <= gx < W):
        return None
    if bool(occ[sy, sx]) or bool(occ[gy, gx]):
        return None

    if cost_extra is None:
        cost_extra = np.zeros((H, W), dtype=np.float32)

    if connectivity == 4:
        nbrs = [(-1,0),(1,0),(0,-1),(0,1)]
    elif connectivity == 8:
        nbrs = [(-1,0),(1,0),(0,-1),(0,1), (-1,-1),(-1,1),(1,-1),(1,1)]
    else:
        raise ValueError("connectivity must be 4 or 8")

    def h(y, x):
        return ((y - gy) ** 2 + (x - gx) ** 2) ** 0.5

    open_heap = []
    heapq.heappush(open_heap, (h(sy, sx), 0.0, (sy, sx)))
    came_from: Dict[Tuple[int,int], Tuple[int,int]] = {}
    g_score = { (sy, sx): 0.0 }

    while open_heap:
        _, gcur, (y, x) = heapq.heappop(open_heap)
        if (y, x) == (gy, gx):
            path = [(y, x)]
            while (y, x) in came_from:
                (y, x) = came_from[(y, x)]
                path.append((y, x))
            path.reverse()
            return path

        if gcur > g_score.get((y, x), float("inf")) + 1e-9:
            continue

        for dy, dx in nbrs:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < H and 0 <= nx < W):
                continue
            if bool(occ[ny, nx]):
                continue

            step = (dy * dy + dx * dx) ** 0.5
            step_cost = step * (1.0 + float(cost_extra[ny, nx]))
            ng = gcur + step_cost

            if ng < g_score.get((ny, nx), float("inf")):
                g_score[(ny, nx)] = ng
                came_from[(ny, nx)] = (y, x)
                heapq.heappush(open_heap, (ng + h(ny, nx), ng, (ny, nx)))

    return None
