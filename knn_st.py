import numpy as np


def knn_st_predict(
    known_grid: np.ndarray,
    coords_norm: np.ndarray,
    target_indices: np.ndarray,
    k: int = 4,
    alpha: float = 0.5,
    chunk_size: int = 2048,
) -> np.ndarray:
    """
    Exact implementation of weighted KNN-ST from Marchang & Tripathi (IEEE Sensors J., 2021):
      d_ST(x, y) = alpha * d_S(x, y) + (1 - alpha) * d_T(x, y)
    with coordinates normalized to [0, 1] and inverse-distance weighted averaging.
    """
    n_stations, n_hours = known_grid.shape
    known_cells = np.argwhere(~np.isnan(known_grid))
    m_targets = target_indices.shape[0]

    if known_cells.shape[0] == 0 or m_targets == 0:
        return np.zeros(m_targets, dtype=np.float64)

    known_s = known_cells[:, 0]
    known_t = known_cells[:, 1].astype(np.float64)
    known_vals = known_grid[known_s, known_cells[:, 1]]

    k_eff = min(k, known_vals.shape[0])
    t_span = max(1.0, float(n_hours - 1))

    # Pairwise 2D spatial Euclidean distance matrix d_S between all stations
    dist_s_mat = np.linalg.norm(
        coords_norm[:, None, :] - coords_norm[None, :, :], axis=-1
    )

    preds = np.empty(m_targets, dtype=np.float64)

    # Exact per-station time-window pruning when 0 <= alpha < 1.0:
    # Since d_ST = alpha * d_S + (1 - alpha) * |q_t - t| / t_span is strictly
    # increasing with |q_t - t| within each station, only the k_eff nearest-in-time
    # known readings on each side of q_t per station can enter the global top-k.
    if 0.0 <= alpha < 1.0:
        station_times = []
        station_vals = []
        station_ids = []
        for s in range(n_stations):
            t_k = np.where(~np.isnan(known_grid[s]))[0]
            if t_k.size > 0:
                station_ids.append(s)
                station_times.append(t_k)
                station_vals.append(known_grid[s, t_k])

        n_active = len(station_ids)
        width = 2 * k_eff
        offs = np.arange(-k_eff, k_eff, dtype=np.intp)
        inv_t_span = (1.0 - alpha) / t_span

        for start in range(0, m_targets, chunk_size):
            end = min(start + chunk_size, m_targets)
            c_len = end - start
            q_s = target_indices[start:end, 0]
            q_t = target_indices[start:end, 1]

            cand_d = np.empty((c_len, n_active * width), dtype=np.float64)
            cand_v = np.empty((c_len, n_active * width), dtype=np.float64)

            for i, (s, t_k, v_k_arr) in enumerate(zip(station_ids, station_times, station_vals)):
                pos = np.searchsorted(t_k, q_t)
                idx = pos[:, None] + offs[None, :]
                valid = (idx >= 0) & (idx < t_k.size)
                idx_c = np.clip(idx, 0, t_k.size - 1)

                d_s = (alpha * dist_s_mat[q_s, s])[:, None]
                d_st = d_s + np.abs(q_t[:, None] - t_k[idx_c]) * inv_t_span

                col0 = i * width
                col1 = col0 + width
                cand_d[:, col0:col1] = np.where(valid, d_st, np.inf)
                cand_v[:, col0:col1] = v_k_arr[idx_c]

            nn_idx = np.argpartition(cand_d, kth=k_eff - 1, axis=1)[:, :k_eff]
            d_k = np.take_along_axis(cand_d, nn_idx, axis=1)
            v_k = np.take_along_axis(cand_v, nn_idx, axis=1)

            weights = 1.0 / np.maximum(d_k, 1e-9)
            preds[start:end] = np.sum(weights * v_k, axis=1) / np.sum(weights, axis=1)

        return preds

    for start in range(0, m_targets, chunk_size):
        end = min(start + chunk_size, m_targets)
        q_s = target_indices[start:end, 0]
        q_t = target_indices[start:end, 1].astype(np.float64)

        # Eq. (1): d_ST = alpha * d_S + (1 - alpha) * d_T
        d_s = dist_s_mat[q_s[:, None], known_s[None, :]]
        d_t = np.abs(q_t[:, None] - known_t[None, :]) / t_span
        d_st = alpha * d_s + (1.0 - alpha) * d_t

        # Select k nearest neighbors in O(N_known) time
        nn_idx = np.argpartition(d_st, kth=k_eff - 1, axis=1)[:, :k_eff]
        d_k = np.take_along_axis(d_st, nn_idx, axis=1)
        v_k = known_vals[nn_idx]

        # Inverse-distance weighted prediction (type = 'weighted')
        weights = 1.0 / np.maximum(d_k, 1e-9)
        preds[start:end] = np.sum(weights * v_k, axis=1) / np.sum(weights, axis=1)

    return preds