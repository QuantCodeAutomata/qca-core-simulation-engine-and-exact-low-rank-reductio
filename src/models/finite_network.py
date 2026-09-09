"""
Direct N-dimensional finite-network contagion simulator using explicit Euler.
"""

import numpy as np


def simulate_direct(
    x: np.ndarray,
    e: np.ndarray,
    mu: float,
    r: float,
    T: float,
    dt: float,
    loss_fn,
) -> dict:
    """
    Direct finite-network contagion simulator using explicit Euler.

    Dynamics (explicit Euler, starting from H^0 = 0):
        H_j^{n+1} = H_j^n + dt * ell(X_j^n)
        X_i^{n+1} = x_i + mu*t_{n+1} + t_{n+1}*Lambda_i
                    - (1/N) * sum_j e_{ij} * H_j^{n+1}

    where Lambda_i = (r/N) * sum_j (e_{ij} - e_{ji}) is the imbalance
    coefficient precomputed once from the exposure matrix.

    Parameters
    ----------
    x : np.ndarray
        Initial states, shape (N,).
    e : np.ndarray
        Exposure matrix, shape (N, N).  e[i, j] = e_{ij}.
    mu : float
        Common drift coefficient.
    r : float
        Imbalance (directionality) coefficient.
    T : float
        Time horizon.
    dt : float
        Explicit Euler time step.
    loss_fn : callable
        Distress indicator ell(x), maps np.ndarray -> np.ndarray.

    Returns
    -------
    dict with keys:
        'X_path' : np.ndarray, shape (n_steps + 1, N)
        'H_path' : np.ndarray, shape (n_steps + 1, N)
        't_grid' : np.ndarray, shape (n_steps + 1,)
    """
    N = len(x)
    n_steps = int(round(T / dt))
    t_grid = np.linspace(0.0, T, n_steps + 1)

    # Imbalance: row-sum minus col-sum of e; diagonals cancel.
    Lambda = (r / N) * (e.sum(axis=1) - e.sum(axis=0))  # shape (N,)

    X_path = np.empty((n_steps + 1, N))
    H_path = np.empty((n_steps + 1, N))

    # Initial conditions
    X_path[0] = x.copy()
    H_path[0] = np.zeros(N)

    H = np.zeros(N)
    X_cur = x.copy()

    for n in range(n_steps):
        # 1. Advance cumulative distress using current state
        H = H + dt * loss_fn(X_cur)

        # 2. Compute new state at t_{n+1}
        t_next = t_grid[n + 1]
        X_cur = x + mu * t_next + t_next * Lambda - (1.0 / N) * (e @ H)

        H_path[n + 1] = H
        X_path[n + 1] = X_cur

    return {"X_path": X_path, "H_path": H_path, "t_grid": t_grid}
