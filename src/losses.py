"""
Loss (distress indicator) functions for the contagion simulation engine.

Each function maps a state array X to a distress value in [0, 1].
"""

import numpy as np


def hard_indicator(x: np.ndarray) -> np.ndarray:
    """
    Hard indicator loss: 1 if institution is in distress (X <= 0), 0 otherwise.

    Parameters
    ----------
    x : np.ndarray
        State values.

    Returns
    -------
    np.ndarray
        1.0 where x <= 0, 0.0 where x > 0.
    """
    return np.where(x <= 0.0, 1.0, 0.0)


def positive_ramp(x: np.ndarray, eps: float) -> np.ndarray:
    """
    Positive (upper) ramp loss: smooth interpolation from 1 to 0 over (0, eps).

    Values:
        ell(x) = 1          if x <= 0
        ell(x) = 1 - x/eps  if 0 < x < eps
        ell(x) = 0          if x >= eps

    Parameters
    ----------
    x : np.ndarray
        State values.
    eps : float
        Smoothing width (eps > 0).

    Returns
    -------
    np.ndarray
        Ramp values in [0, 1].
    """
    return np.where(x <= 0.0, 1.0, np.where(x >= eps, 0.0, 1.0 - x / eps))


def negative_ramp(x: np.ndarray, eps: float) -> np.ndarray:
    """
    Negative (lower) ramp loss: smooth interpolation from 0 at x=0 to 1 at x=-eps.

    Values:
        ell(x) = max(0, min(1, -x/eps))
        ell(0)    = 0
        ell(-eps) = 1

    Parameters
    ----------
    x : np.ndarray
        State values.
    eps : float
        Smoothing width (eps > 0).

    Returns
    -------
    np.ndarray
        Ramp values in [0, 1].
    """
    return np.clip(-x / eps, 0.0, 1.0)
