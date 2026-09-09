"""
Graphon contagion dynamics solver using explicit Euler integration.

Implements the integral equation
    X_t(u) = x_0(u) + mu*t - ∫_0^t ∫_0^1 W(u,v) ell(X_s(v)) dv ds

via midpoint-rule spatial quadrature and explicit Euler time-stepping.
"""

import numpy as np
from typing import Callable, Optional


# ──────────────────────────────────────────────────────────────────────────────
# Kernel construction
# ──────────────────────────────────────────────────────────────────────────────

def build_kernel_from_modes(
    grid: np.ndarray,
    sigma_m: np.ndarray,
    mode_type: str = "cosine",
) -> np.ndarray:
    """
    Build graphon kernel W on grid × grid from spectral modes.

    For each mode index m = 1, …, len(sigma_m) the kernel gets the contribution

        sigma_m * cos(2π m (u - v))
        = sigma_m * [cos(2π m u) cos(2π m v) + sin(2π m u) sin(2π m v)]

    which is the standard Fourier (cosine + sine) decomposition, giving a
    translation-invariant (Toeplitz-structured) kernel.

    Parameters
    ----------
    grid : np.ndarray
        Evaluation points in [0, 1], shape (M,).
    sigma_m : np.ndarray
        Mode amplitudes, shape (K,).  Mode index m = 1 … K.
    mode_type : str
        Reserved for future use; currently only 'cosine' is supported.

    Returns
    -------
    np.ndarray
        Kernel matrix W, shape (M, M).
    """
    if mode_type != "cosine":
        raise ValueError(f"Unsupported mode_type '{mode_type}'; use 'cosine'.")

    M = len(grid)
    # Pairwise differences: diff[i,j] = grid[i] - grid[j], shape (M, M)
    diff = grid[:, None] - grid[None, :]

    W = np.zeros((M, M))
    for m_idx, s in enumerate(sigma_m):
        m = m_idx + 1  # mode number starts at 1
        W += s * np.cos(2.0 * np.pi * m * diff)
    return W


# ──────────────────────────────────────────────────────────────────────────────
# Graphon dynamics simulator
# ──────────────────────────────────────────────────────────────────────────────

def simulate_graphon(
    W: np.ndarray,
    x0: np.ndarray,
    mu: float,
    r: float,
    dt: float,
    T: float,
    loss_fn: Callable[[np.ndarray], np.ndarray],
    weights: Optional[np.ndarray] = None,
) -> dict:
    """
    Simulate graphon contagion dynamics with explicit Euler.

    Integral equation:
        X_t(u) = x_0(u) + mu*t - ∫_0^t ∫_0^1 W(u,v) ell(X_s(v)) dv ds

    Euler scheme (r = 0, imbalance term absent):
        H^{n+1}_j = H^n_j + dt * ell(X^n_j)
        X^{n+1}_i = x0_i + mu * t_{n+1} - Σ_j W_{ij} * H^{n+1}_j * w_j

    where w_j are midpoint-quadrature weights (default 1/M uniform).

    Parameters
    ----------
    W : np.ndarray
        Graphon kernel matrix, shape (M, M).
    x0 : np.ndarray
        Initial state profile, shape (M,).
    mu : float
        Common drift coefficient.
    r : float
        Imbalance coefficient (must be 0 for experiments 4–6).
    dt : float
        Explicit Euler time step.
    T : float
        Time horizon.
    loss_fn : callable
        Distress indicator ell: np.ndarray -> np.ndarray.
    weights : np.ndarray, optional
        Spatial quadrature weights, shape (M,).  Default: uniform 1/M.

    Returns
    -------
    dict with keys
        'X_path'  : np.ndarray, shape (n_steps + 1, M) — state path
        'H_path'  : np.ndarray, shape (n_steps + 1, M) — cumulative loss path
        'h_path'  : np.ndarray, shape (n_steps + 1,)  — threshold fraction path
        't_grid'  : np.ndarray, shape (n_steps + 1,)  — time grid
    """
    if r != 0.0:
        raise NotImplementedError("Imbalance term r ≠ 0 is not implemented.")

    M = len(x0)
    n_steps = int(round(T / dt))
    t_grid = np.linspace(0.0, T, n_steps + 1)

    if weights is None:
        weights = np.ones(M) / M

    X_path = np.empty((n_steps + 1, M))
    H_path = np.empty((n_steps + 1, M))

    X_path[0] = x0.copy()
    H_path[0] = np.zeros(M)

    H = np.zeros(M)
    X_cur = x0.copy()

    for n in range(n_steps):
        H = H + dt * loss_fn(X_cur)
        t_next = t_grid[n + 1]
        X_cur = x0 + mu * t_next - W @ (weights * H)
        H_path[n + 1] = H
        X_path[n + 1] = X_cur

    h_path = compute_threshold_fraction_path(X_path)
    return {"X_path": X_path, "H_path": H_path, "h_path": h_path, "t_grid": t_grid}


# ──────────────────────────────────────────────────────────────────────────────
# Diagnostics
# ──────────────────────────────────────────────────────────────────────────────

def compute_threshold_fraction_path(X_path: np.ndarray) -> np.ndarray:
    """
    Compute h_n = (1/M) * Σ_i 1{X_i^n ≤ 0} at each time step.

    Parameters
    ----------
    X_path : np.ndarray
        State path, shape (n_steps + 1, M).

    Returns
    -------
    np.ndarray
        Threshold fraction path, shape (n_steps + 1,).
    """
    return np.mean(X_path <= 0.0, axis=1)
