import numpy as np


def cs_predict(
    known_grid: np.ndarray,
    target_indices: np.ndarray,
    rank: int = 5,
    reg: float = 0.1,
    n_iters: int = 25,
    seed: int = 42,
) -> np.ndarray:
    """
    Compressive Sensing baseline (Zhu et al., 2013 / Marchang & Tripathi, 2021):
    Low-rank matrix completion on the station-by-time matrix via Alternating Least Squares.
    """
    n_stations, n_hours = known_grid.shape
    rank = min(rank, max(1, n_stations - 1))
    obs_mask = ~np.isnan(known_grid)

    if np.sum(obs_mask) == 0:
        return np.zeros(target_indices.shape[0], dtype=np.float64)

    mean_val = float(np.nanmean(known_grid))
    centered = np.where(obs_mask, known_grid - mean_val, 0.0)

    rng = np.random.default_rng(seed)
    U = rng.normal(0.0, 0.1, size=(n_stations, rank))
    V = rng.normal(0.0, 0.1, size=(n_hours, rank))
    eye_r = reg * np.eye(rank)

    obs_f = obs_mask.astype(np.float64)
    has_obs_s = np.any(obs_mask, axis=1)
    has_obs_t = np.any(obs_mask, axis=0)

    for _ in range(n_iters):
        # Update U (stations) in one batched solve
        if np.any(has_obs_s):
            VV = V[:, :, None] * V[:, None, :]
            A_u = np.tensordot(obs_f[has_obs_s], VV, axes=([1], [0])) + eye_r
            b_u = centered[has_obs_s] @ V
            U[has_obs_s] = np.linalg.solve(A_u, b_u[:, :, None])[:, :, 0]

        # Update V (time steps) in one batched solve
        if np.any(has_obs_t):
            UU = U[:, :, None] * U[:, None, :]
            A_v = np.tensordot(obs_f[:, has_obs_t], UU, axes=([0], [0])) + eye_r
            b_v = centered[:, has_obs_t].T @ U
            V[has_obs_t] = np.linalg.solve(A_v, b_v[:, :, None])[:, :, 0]

    reconstructed = (U @ V.T) + mean_val
    return reconstructed[target_indices[:, 0], target_indices[:, 1]]