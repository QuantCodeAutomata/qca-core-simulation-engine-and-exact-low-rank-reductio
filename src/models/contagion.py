"""N-bank contagion ODE system with Euler integration.

The capital-buffer dynamics are:
    dot X_i(t) = (mu - r) * X_i(t) - sum_j e_{ij} * ell_eps(X_j(t))

where ell_eps is the negative-side ramp:
    ell_eps^-(x) = max(0, min(1, -x / eps)).

Integration is performed with a fixed-step Euler scheme.  Two equivalent
implementations are provided:
  - simulate_euler: uses the pre-computed N×N matrix E directly.
  - simulate_euler_reduced: exploits the factored structure E = lambda_E * A @ B^T
    for computational efficiency when K << N (gives machine-precision identical
    results to the direct method).
"""

from typing import Tuple

import numpy as np


def _negative_ramp(X: np.ndarray, eps: float) -> np.ndarray:
    """Negative-side ramp: ell_eps^-(x) = max(0, min(1, -x / eps))."""
    return np.clip(-X / eps, 0.0, 1.0)


def simulate_euler(
    X0: np.ndarray,
    E: np.ndarray,
    mu: float,
    r: float,
    T: float,
    dt: float,
    eps: float = 0.05,
) -> np.ndarray:
    """Simulate the N-bank contagion ODE using a fixed-step Euler scheme.

    Parameters
    ----------
    X0 : np.ndarray
        Initial capital buffers, shape (N,).
    E : np.ndarray
        Exposure matrix, shape (N, N).
    mu : float
        Drift parameter.
    r : float
        Risk-free rate.
    T : float
        Terminal time.
    dt : float
        Euler step size.
    eps : float
        Ramp width for the negative-side ramp.

    Returns
    -------
    np.ndarray
        Trajectory of shape (steps+1, N) where steps = round(T / dt).
    """
    steps = round(T / dt)
    N = len(X0)
    trajectory = np.empty((steps + 1, N))
    X = X0.copy()
    trajectory[0] = X
    drift = mu - r
    for step in range(steps):
        ell = _negative_ramp(X, eps)
        X = X + dt * (drift * X - E @ ell)
        trajectory[step + 1] = X
    return trajectory


def simulate_euler_reduced(
    X0: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    lambda_E: float,
    mu: float,
    r: float,
    T: float,
    dt: float,
    eps: float = 0.05,
) -> np.ndarray:
    """Simulate using the factored exposure structure E = lambda_E * A @ B^T.

    Numerically equivalent to simulate_euler with E = lambda_E * a @ b.T,
    but exploits the factored form for efficiency when K << N.

    Parameters
    ----------
    X0 : np.ndarray
        Initial capital buffers, shape (N,).
    a : np.ndarray
        Receiver loadings, shape (N, K).
    b : np.ndarray
        Sender loadings, shape (N, K).
    lambda_E : float
        Exposure intensity.
    mu, r : float
        Drift and risk-free rate.
    T : float
        Terminal time.
    dt : float
        Euler step size.
    eps : float
        Ramp width.

    Returns
    -------
    np.ndarray
        Trajectory of shape (steps+1, N).
    """
    steps = round(T / dt)
    N = len(X0)
    trajectory = np.empty((steps + 1, N))
    X = X0.copy()
    trajectory[0] = X
    drift = mu - r
    for step in range(steps):
        ell = _negative_ramp(X, eps)
        factor_agg = b.T @ ell          # (K,)
        X = X + dt * (drift * X - lambda_E * (a @ factor_agg))
        trajectory[step + 1] = X
    return trajectory


def mean_smoothed_distress(X_T: np.ndarray) -> float:
    """Terminal mean smoothed distress: N^{-1} sum_i max(0, -X_i(T))."""
    return float(np.mean(np.maximum(0.0, -X_T)))


def threshold_fraction(X_T: np.ndarray) -> float:
    """Fraction of banks with X_i(T) <= 0."""
    return float(np.mean(X_T <= 0.0))
