"""
Metrics for evaluating contagion simulation results.
"""

import numpy as np


def threshold_fraction(X: np.ndarray) -> float:
    """
    Fraction of institutions in distress (state <= 0) at a single time step.

    Parameters
    ----------
    X : np.ndarray
        State vector, shape (N,).

    Returns
    -------
    float
        N^{-1} * sum_i 1{X_i <= 0}.
    """
    return float(np.mean(X <= 0.0))


def threshold_fraction_path(X_path: np.ndarray) -> np.ndarray:
    """
    Threshold fraction at every time step along a simulated path.

    Parameters
    ----------
    X_path : np.ndarray
        State path, shape (n_steps + 1, N).

    Returns
    -------
    np.ndarray
        Threshold fractions, shape (n_steps + 1,).
    """
    return np.mean(X_path <= 0.0, axis=1)


def groupwise_threshold_fraction(
    X: np.ndarray, group_idx: np.ndarray
) -> dict:
    """
    Threshold fraction per group at a single time step.

    Parameters
    ----------
    X : np.ndarray
        State vector, shape (N,).
    group_idx : np.ndarray
        Integer group labels for each institution, shape (N,).

    Returns
    -------
    dict
        Mapping {group_label: threshold_fraction}.
    """
    result = {}
    for g in np.unique(group_idx):
        mask = group_idx == g
        result[int(g)] = float(np.mean(X[mask] <= 0.0))
    return result


def sup_state_error(X1_path: np.ndarray, X2_path: np.ndarray) -> float:
    """
    Supremum over time of the maximum absolute difference in state paths.

    sup_n  max_i |X1_path[n, i] - X2_path[n, i]|

    Parameters
    ----------
    X1_path : np.ndarray
        First state path, shape (n_steps + 1, N).
    X2_path : np.ndarray
        Second state path, shape (n_steps + 1, N).

    Returns
    -------
    float
        Sup-max error.
    """
    return float(np.max(np.abs(X1_path - X2_path)))


def sup_threshold_error(h1: np.ndarray, h2: np.ndarray) -> float:
    """
    Supremum over time of the absolute difference in threshold-fraction paths.

    sup_n |h1[n] - h2[n]|

    Parameters
    ----------
    h1 : np.ndarray
        First threshold-fraction path, shape (n_steps + 1,).
    h2 : np.ndarray
        Second threshold-fraction path, shape (n_steps + 1,).

    Returns
    -------
    float
        Sup absolute error.
    """
    return float(np.max(np.abs(h1 - h2)))


def sup_beta_error(beta1: np.ndarray, beta2: np.ndarray) -> float:
    """
    Supremum over time of the infinity-norm difference in beta paths.

    sup_n  ||beta1[n, :] - beta2[n, :]||_inf

    Parameters
    ----------
    beta1 : np.ndarray
        First beta path, shape (n_steps + 1, K).
    beta2 : np.ndarray
        Second beta path, shape (n_steps + 1, K).

    Returns
    -------
    float
        Sup infinity-norm error.
    """
    return float(np.max(np.abs(beta1 - beta2)))
