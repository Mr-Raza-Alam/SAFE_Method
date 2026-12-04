import numpy as np
from knn_st import knn_st_predict


def knn_t_predict(
    known_grid: np.ndarray,
    coords_norm: np.ndarray,
    target_indices: np.ndarray,
    k: int = 4,
    alpha: float = 0.001,
) -> np.ndarray:
    """
    KNN-T baseline (Marchang & Tripathi, 2021): time-first neighbor search
    with alpha = 0.001 so contemporary readings across stations are prioritized
    and spatial distance breaks ties.
    """
    return knn_st_predict(
        known_grid=known_grid,
        coords_norm=coords_norm,
        target_indices=target_indices,
        k=k,
        alpha=alpha,
    )