"""SVD-based low-rank surrogate analysis for the exposure matrix."""

from typing import Callable, List

import numpy as np


def compute_svd_approximation(E: np.ndarray, rank: int) -> np.ndarray:
    """Compute best rank-r SVD approximation of an exposure matrix.

    E_r = U_r @ diag(sigma_r) @ V_r^T, the best rank-*rank* approximation
    in the Frobenius norm (Eckart–Young theorem).

    Parameters
    ----------
    E : np.ndarray
        Square exposure matrix, shape (N, N).
    rank : int
        Desired approximation rank.  Clamped to min(N, rank).

    Returns
    -------
    np.ndarray
        Low-rank approximation, shape (N, N).
    """
    rank = min(rank, min(E.shape))
    U, s, Vt = np.linalg.svd(E, full_matrices=False)
    U_r = U[:, :rank]
    s_r = s[:rank]
    Vt_r = Vt[:rank, :]
    return (U_r * s_r) @ Vt_r


def compute_frobenius_relative_error(
    E_approx: np.ndarray,
    E_exact: np.ndarray,
) -> float:
    """Relative Frobenius error ||E_approx - E_exact||_F / ||E_exact||_F.

    Parameters
    ----------
    E_approx : np.ndarray
        Approximation of the exposure matrix.
    E_exact : np.ndarray
        Exact exposure matrix.

    Returns
    -------
    float
        Relative Frobenius error (0 if E_exact is the zero matrix).
    """
    norm_exact = float(np.linalg.norm(E_exact, "fro"))
    if norm_exact == 0.0:
        return 0.0
    return float(np.linalg.norm(E_approx - E_exact, "fro")) / norm_exact


def compare_svd_surrogates(
    E_exact: np.ndarray,
    ranks: List[int],
    x: np.ndarray,
    mu: float,
    r: float,
    T: float,
    dt: float,
    loss_fn: Callable[[np.ndarray], float],
    simulate_fn: Callable[[np.ndarray, np.ndarray, float, float, float, float], np.ndarray],
) -> List[dict]:
    """Run the contagion simulation for each SVD rank and collect metrics.

    For each rank in *ranks*, build a low-rank surrogate exposure matrix,
    simulate the N-bank system, and record:
    - Frobenius relative error of the surrogate vs. E_exact
    - Terminal loss (via loss_fn applied to X(T))
    - Maximum path deviation max_i sup_t |X_exact_i(t) - X_approx_i(t)|

    Parameters
    ----------
    E_exact : np.ndarray
        Exact exposure matrix, shape (N, N).
    ranks : list of int
        SVD ranks to evaluate.
    x : np.ndarray
        Initial buffer vector, shape (N,).
    mu, r : float
        Drift and risk-free rate parameters.
    T : float
        Terminal time.
    dt : float
        Euler step size.
    loss_fn : callable
        loss_fn(X_T) -> float.
    simulate_fn : callable
        simulate_fn(X0, E, mu, r, T, dt) -> trajectory of shape (steps+1, N).

    Returns
    -------
    list of dict
        One dict per rank with keys: rank, frob_error, loss, max_path_gap.
    """
    traj_exact = simulate_fn(x, E_exact, mu, r, T, dt)
    results = []
    for rk in ranks:
        E_r = compute_svd_approximation(E_exact, rk)
        frob_err = compute_frobenius_relative_error(E_r, E_exact)
        traj_r = simulate_fn(x, E_r, mu, r, T, dt)
        X_T = traj_r[-1]
        loss = loss_fn(X_T)
        max_gap = float(np.max(np.abs(traj_r - traj_exact)))
        results.append(
            {
                "rank": rk,
                "frob_error": frob_err,
                "loss": loss,
                "max_path_gap": max_gap,
            }
        )
    return results
