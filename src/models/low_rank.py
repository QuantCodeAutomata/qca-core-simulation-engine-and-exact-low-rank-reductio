"""
Reduced K-dimensional low-rank contagion solver.

The exposure matrix is factored as e_{ij} = (1/K) * sum_k a_{i,k} * b_{j,k},
which allows a K-dimensional sufficient statistic beta to replace the full
N-dimensional cumulative distress vector H.
"""

import numpy as np


def build_exposure_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Build the N x N exposure matrix from low-rank factor loadings.

    e_{ij} = (1/K) * sum_k a_{i,k} * b_{j,k} = (1/K) * a @ b^T

    Parameters
    ----------
    a : np.ndarray
        Receiver (row) loadings, shape (N, K).
    b : np.ndarray
        Sender (column) loadings, shape (N, K).

    Returns
    -------
    np.ndarray
        Exposure matrix, shape (N, N).
    """
    K = a.shape[1]
    return (a @ b.T) / K


def simulate_reduced(
    x: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    mu: float,
    r: float,
    T: float,
    dt: float,
    loss_fn,
) -> dict:
    """
    Reduced K-dimensional low-rank contagion solver using explicit Euler.

    Sufficient statistic beta_k replaces the full H vector:
        beta_k^n = (1/N) * sum_i b_{i,k} * H_i^n

    Update order per step n -> n+1:
        1. Compute X^n from beta^n:
               X_i^n = x_i + mu*t_n + t_n*Lambda_i - (1/K)*sum_k a_{i,k}*beta_k^n
        2. Compute empirical moments:
               m_k^n = (1/N) * sum_i b_{i,k} * ell(X_i^n)
        3. Advance beta:
               beta_k^{n+1} = beta_k^n + dt * m_k^n

    Imbalance coefficients (precomputed):
        abar_k  = (1/N) * sum_i a_{i,k}
        bbar_k  = (1/N) * sum_i b_{i,k}
        Lambda_i = (r/K) * sum_k (a_{i,k}*bbar_k - b_{i,k}*abar_k)

    Parameters
    ----------
    x : np.ndarray
        Initial states, shape (N,).
    a : np.ndarray
        Receiver loadings, shape (N, K).
    b : np.ndarray
        Sender loadings, shape (N, K).
    mu : float
        Common drift coefficient.
    r : float
        Imbalance coefficient.
    T : float
        Time horizon.
    dt : float
        Explicit Euler time step.
    loss_fn : callable
        Distress indicator ell(x), maps np.ndarray -> np.ndarray.

    Returns
    -------
    dict with keys:
        'X_path'    : np.ndarray, shape (n_steps + 1, N)
        'beta_path' : np.ndarray, shape (n_steps + 1, K)
        't_grid'    : np.ndarray, shape (n_steps + 1,)
    """
    N, K = a.shape
    n_steps = int(round(T / dt))
    t_grid = np.linspace(0.0, T, n_steps + 1)

    abar = a.mean(axis=0)  # (K,)
    bbar = b.mean(axis=0)  # (K,)

    # Lambda_i = (r/K) * sum_k (a_{i,k}*bbar_k - b_{i,k}*abar_k)
    Lambda = (r / K) * (a @ bbar - b @ abar)  # (N,)

    X_path = np.empty((n_steps + 1, N))
    beta_path = np.empty((n_steps + 1, K))

    beta = np.zeros(K)

    for n in range(n_steps + 1):
        t_n = t_grid[n]
        # X^n from beta^n
        X = x + mu * t_n + t_n * Lambda - (1.0 / K) * (a @ beta)
        X_path[n] = X
        beta_path[n] = beta.copy()

        if n < n_steps:
            # m_k^n = (1/N) * b^T @ ell(X)
            m = (b.T @ loss_fn(X)) / N  # (K,)
            beta = beta + dt * m

    return {"X_path": X_path, "beta_path": beta_path, "t_grid": t_grid}


def infer_beta_from_direct(
    X_path: np.ndarray,
    b: np.ndarray,
    loss_fn,
    dt: float,
) -> np.ndarray:
    """
    Infer the beta path from a direct simulation by cumulative integration.

    Given the state path X_path from simulate_direct, reconstruct the
    K-dimensional sufficient statistic beta:
        m_k^n  = (1/N) * sum_i b_{i,k} * ell(X_i^n)
        beta^{n+1} = beta^n + dt * m^n,   beta^0 = 0

    Parameters
    ----------
    X_path : np.ndarray
        State path from simulate_direct, shape (n_steps + 1, N).
    b : np.ndarray
        Sender loadings, shape (N, K).
    loss_fn : callable
        Distress indicator ell(x), maps np.ndarray -> np.ndarray.
    dt : float
        Time step.

    Returns
    -------
    np.ndarray
        Inferred beta path, shape (n_steps + 1, K).
    """
    n_steps_plus1, N = X_path.shape
    K = b.shape[1]
    n_steps = n_steps_plus1 - 1

    beta_path = np.empty((n_steps_plus1, K))
    beta = np.zeros(K)

    for n in range(n_steps + 1):
        beta_path[n] = beta
        if n < n_steps:
            m = (b.T @ loss_fn(X_path[n])) / N
            beta = beta + dt * m

    return beta_path
