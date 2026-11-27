import numpy as np


def box_density(binary_occ: np.ndarray, radius: int = 2) -> np.ndarray:
    occ = binary_occ.astype(np.float32)
    H, W = occ.shape

    ii = np.pad(occ, ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)

    y0 = np.clip(np.arange(H) - radius, 0, H)
    y1 = np.clip(np.arange(H) + radius + 1, 0, H)
    x0 = np.clip(np.arange(W) - radius, 0, W)
    x1 = np.clip(np.arange(W) + radius + 1, 0, W)

    Y0, X0 = np.meshgrid(y0, x0, indexing="ij")
    Y1, X1 = np.meshgrid(y1, x1, indexing="ij")

    s = ii[Y1, X1] - ii[Y0, X1] - ii[Y1, X0] + ii[Y0, X0]
    area = (Y1 - Y0) * (X1 - X0)
    return (s / (area + 1e-9)).astype(np.float32)


def risk_map(
    p_occ: np.ndarray,
    speed_mps: float,
    u_occ: np.ndarray = None,
    thr_occ: float = 0.5,
    density_radius: int = 2,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 0.0,
    v0: float = 10.0,
) -> np.ndarray:
    bin_occ = (p_occ >= thr_occ).astype(np.uint8)
    dens = box_density(bin_occ, radius=density_radius)
    v_scale = float(speed_mps) / float(v0 + 1e-9)
    R = alpha * p_occ + beta * dens * v_scale
    if u_occ is not None and gamma > 0.0:
        R = R + gamma * np.asarray(u_occ, dtype=np.float32)
    return R.astype(np.float32)
