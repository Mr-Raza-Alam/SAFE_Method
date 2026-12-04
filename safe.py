import numpy as np
import matplotlib.pyplot as plt


def compute_normalized_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def _estimate_tau(known_grid: np.ndarray, max_lag: int = 168) -> int:
    """Compute autocorrelation half-life tau strictly from known readings."""
    _, n_hours = known_grid.shape
    max_lag = min(max_lag, n_hours - 1)
    valid_all = known_grid[~np.isnan(known_grid)]
    if valid_all.size == 0:
        return 16
    global_mean = np.mean(valid_all)

    for h in range(1, max_lag + 1):
        x1 = known_grid[:, :-h]
        x2 = known_grid[:, h:]
        both_valid = (~np.isnan(x1)) & (~np.isnan(x2))
        if np.sum(both_valid) < 10:
            continue
        d1 = x1[both_valid] - global_mean
        d2 = x2[both_valid] - global_mean
        denom = np.sqrt(np.sum(d1 ** 2) * np.sum(d2 ** 2))
        if denom > 0:
            r_h = np.sum(d1 * d2) / denom
            if r_h <= 0.5:
                return h
    return 16


def _compute_components(
    target_indices: np.ndarray,
    known_grid: np.ndarray,
    station_means: np.ndarray,
    peer_order: np.ndarray,
    peer_dists: np.ndarray,
    tau: int,
    k: int = 4,
    eps: float = 1e-4,
    max_time_window: int = 24,
):
    """
    Computes temporal interpolation (v_t, gap, has_temp) and cross-station
    residual estimates (v_s_cross) once using vectorized NumPy operations.
    """
    n_stations, n_hours = known_grid.shape
    m_targets = target_indices.shape[0]
    s_all = target_indices[:, 0].astype(np.int32)
    t_all = target_indices[:, 1].astype(np.int32)

    # 1. Vectorized Cross-Station Spatial Estimate (v_s_cross) at dt = 0
    anom_grid = known_grid - station_means[:, None]
    peers_all = peer_order[s_all]            # (M, n_stations - 1)
    dists_all = peer_dists[s_all]            # (M, n_stations - 1)
    anom_dt0 = anom_grid[peers_all, t_all[:, None]]
    valid_dt0 = ~np.isnan(anom_dt0)

    rank_valid = np.cumsum(valid_dt0, axis=1)
    keep_k = valid_dt0 & (rank_valid <= k)
    counts_dt0 = np.sum(valid_dt0, axis=1)

    w_space = 1.0 / (dists_all + eps)
    w_mat = np.where(keep_k, w_space, 0.0)
    a_mat = np.where(keep_k, anom_dt0, 0.0)

    w_sum = np.sum(w_mat, axis=1)
    v_s_cross = np.where(
        w_sum > 0,
        station_means[s_all] + np.sum(w_mat * a_mat, axis=1) / np.maximum(w_sum, 1e-12),
        station_means[s_all],
    )

    # Fallback window search (dt >= 1) only for extreme-loss rows with < k active peers at t
    need_window = np.where(counts_dt0 < k)[0]
    for idx in need_window:
        s = s_all[idx]
        t = t_all[idx]
        peers = peer_order[s]
        dists = peer_dists[s]
        collected_w = []
        collected_a = []

        for dt in range(0, max_time_window + 1):
            cand_times = [t] if dt == 0 else [t - dt, t + dt]
            for tc in cand_times:
                if tc < 0 or tc >= n_hours:
                    continue
                vals_tc = anom_grid[peers, tc]
                vmask = ~np.isnan(vals_tc)
                if not np.any(vmask):
                    continue
                for p_anom, p_dist in zip(vals_tc[vmask], dists[vmask]):
                    w_j = 1.0 / ((p_dist + eps) * (1.0 + abs(t - tc) / tau))
                    collected_w.append(w_j)
                    collected_a.append(p_anom)
                    if len(collected_w) == k:
                        break
                if len(collected_w) == k:
                    break
            if len(collected_w) == k:
                break

        if len(collected_w) > 0:
            w_arr = np.array(collected_w)
            a_arr = np.array(collected_a)
            v_s_cross[idx] = station_means[s] + np.sum(w_arr * a_arr) / np.sum(w_arr)

    # 2. Vectorized Within-Station Temporal Interpolation (v_t, gap) per station
    v_t = np.zeros(m_targets, dtype=np.float64)
    gap = np.full(m_targets, np.inf, dtype=np.float64)
    has_temp = np.zeros(m_targets, dtype=bool)

    for s in range(n_stations):
        q_pos = np.where(s_all == s)[0]
        if q_pos.size == 0:
            continue
        t_known = np.where(~np.isnan(known_grid[s]))[0]
        if t_known.size < 2:
            continue
        v_known = known_grid[s, t_known]
        t_q = t_all[q_pos]

        ins = np.searchsorted(t_known, t_q)
        valid = (ins > 0) & (ins < t_known.size)
        if not np.any(valid):
            continue

        v_idx = q_pos[valid]
        ins_v = ins[valid]
        t_b = t_known[ins_v - 1]
        t_a = t_known[ins_v]
        v_b = v_known[ins_v - 1]
        v_a = v_known[ins_v]

        g_val = (t_a - t_b).astype(np.float64)
        w_t = (t_q[valid] - t_b) / g_val
        v_t[v_idx] = (1.0 - w_t) * v_b + w_t * v_a
        gap[v_idx] = g_val
        has_temp[v_idx] = True

    return v_t, gap, has_temp, v_s_cross


def _fuse_predictions(
    v_t: np.ndarray,
    gap: np.ndarray,
    has_temp: np.ndarray,
    v_s_cross: np.ndarray,
    tau: int,
    gamma: float,
    rho: float = 0.15,
) -> np.ndarray:
    """Fast vectorized gap-adaptive fusion and fallback guard."""
    lam = np.where(has_temp, np.exp(-gamma * (gap / tau)), 0.0)
    use_blend = has_temp & (lam >= rho)
    return np.where(use_blend, lam * v_t + (1.0 - lam) * v_s_cross, v_s_cross)


def safe_predict(
    known_grid: np.ndarray,
    coords_norm: np.ndarray,
    target_indices: np.ndarray,
    k: int = 4,
    rho: float = 0.15,
    gamma_grid: tuple = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0),
    val_fraction: float = 0.10,
    seed: int = 42,
) -> np.ndarray:
    """
    SAFE v2: Station-Aware Fusion with Cross-Station Residual Estimation
    and Validated Gap-Adaptive Decay (vectorized, zero test leakage).
    """
    n_stations, _ = known_grid.shape
    valid_all = known_grid[~np.isnan(known_grid)]
    global_mean = float(np.mean(valid_all)) if valid_all.size > 0 else 0.0

    station_means = np.full(n_stations, global_mean, dtype=np.float64)
    for s in range(n_stations):
        s_vals = known_grid[s, ~np.isnan(known_grid[s])]
        if s_vals.size > 0:
            shrink = s_vals.size / (s_vals.size + 10.0)
            station_means[s] = shrink * np.mean(s_vals) + (1.0 - shrink) * global_mean

    peer_order = np.zeros((n_stations, n_stations - 1), dtype=np.int32)
    peer_dists = np.zeros((n_stations, n_stations - 1), dtype=np.float64)
    for s in range(n_stations):
        others = np.array([j for j in range(n_stations) if j != s], dtype=np.int32)
        d = np.linalg.norm(coords_norm[others] - coords_norm[s], axis=1)
        order = np.argsort(d)
        peer_order[s] = others[order]
        peer_dists[s] = d[order]

    tau = _estimate_tau(known_grid)

    rng = np.random.default_rng(seed)
    known_coords = np.argwhere(~np.isnan(known_grid))
    best_gamma = 1.0

    if len(known_coords) > 50 and len(gamma_grid) > 1:
        n_val = max(10, int(len(known_coords) * val_fraction))
        val_pick = rng.choice(len(known_coords), size=n_val, replace=False)
        val_targets = known_coords[val_pick]
        val_true = known_grid[val_targets[:, 0], val_targets[:, 1]].copy()

        train_grid = known_grid.copy()
        train_grid[val_targets[:, 0], val_targets[:, 1]] = np.nan

        val_vt, val_gap, val_has_temp, val_vs_cross = _compute_components(
            val_targets, train_grid, station_means, peer_order, peer_dists, tau, k=k
        )

        best_err = float("inf")
        for g_cand in gamma_grid:
            val_pred = _fuse_predictions(
                val_vt, val_gap, val_has_temp, val_vs_cross, tau, gamma=g_cand, rho=rho
            )
            err = compute_normalized_error(val_true, val_pred)
            if err < best_err:
                best_err = err
                best_gamma = g_cand

    v_t, gap, has_temp, v_s_cross = _compute_components(
        target_indices, known_grid, station_means, peer_order, peer_dists, tau, k=k
    )
    return _fuse_predictions(v_t, gap, has_temp, v_s_cross, tau, gamma=best_gamma, rho=rho)


def plot_reconstructed_series(
    full_ground_truth: np.ndarray,
    known_grid: np.ndarray,
    target_indices: np.ndarray,
    safe_preds: np.ndarray,
    station_idx: int = 0,
    window_hours: int = 120,
    pollutant_name: str = "PM2.5 (ug/m3)",
    save_path: str = "fig1_safe_reconstruction.pdf",
):
    """Visualize SAFE inferred missing points against the original time series."""
    plt.rcParams.update({"font.family": "serif", "font.size": 9})

    reconstructed = known_grid[station_idx].copy()
    mask_s = target_indices[:, 0] == station_idx
    missing_times_s = target_indices[mask_s, 1]
    reconstructed[missing_times_s] = safe_preds[mask_s]

    end_t = min(window_hours, full_ground_truth.shape[1])
    hours = np.arange(end_t)
    gt_slice = full_ground_truth[station_idx, :end_t]
    obs_slice = known_grid[station_idx, :end_t]
    in_win = missing_times_s[missing_times_s < end_t]

    fig, ax = plt.subplots(figsize=(7.16, 2.8))
    ax.plot(hours, gt_slice, color="#4A4A4A", linewidth=1.2, label="Original Ground Truth")
    ax.scatter(
        hours[~np.isnan(obs_slice)],
        obs_slice[~np.isnan(obs_slice)],
        color="#1f77b4",
        s=18,
        zorder=3,
        label="Observed Readings",
    )
    ax.scatter(
        in_win,
        reconstructed[in_win],
        color="#d62728",
        marker="x",
        s=32,
        linewidths=1.3,
        zorder=4,
        label="SAFE Inferred Points",
    )

    ax.set_xlabel("Time Step (Hours)")
    ax.set_ylabel(pollutant_name)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper right", fontsize=8)
    plt.tight_layout()
    # plt.savefig(save_path, dpi=600)
    plt.show()
    plt.close(fig)
