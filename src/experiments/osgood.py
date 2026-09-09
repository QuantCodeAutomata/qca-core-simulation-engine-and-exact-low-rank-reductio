"""Osgood boundary scalar ODE study.

Analyses uniqueness of the zero solution of dot beta = F(beta), beta(0) = 0,
and the limit of positive- and negative-side ramp regularizations.
"""

import numpy as np
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
# Hard right-hand sides F : [0, 1] -> R
# ---------------------------------------------------------------------------

def F_linear(a: float) -> float:
    """F(a) = a on [0, 1]."""
    return float(a)


def F_log(a: float) -> float:
    """F(a) = a * log(e/a) on [0, 1]; F(0) = 0 by continuity."""
    if a <= 0.0:
        return 0.0
    return float(a * np.log(np.e / a))


def F_sqrt(a: float) -> float:
    """F(a) = sqrt(a) on [0, 1]."""
    if a <= 0.0:
        return 0.0
    return float(np.sqrt(a))


# ---------------------------------------------------------------------------
# Positive-side ramp regularized right-hand sides
# G_eps(beta) = (1/eps) * int_0^eps F(beta + s) ds
# ---------------------------------------------------------------------------

def G_eps_positive_linear(beta: float, eps: float) -> float:
    """G_eps(beta) = (1/eps) * int_0^eps (beta + s) ds = beta + eps/2."""
    return float(beta + eps / 2.0)


def _antideriv_log(u: float) -> float:
    """Antiderivative of u*log(e/u): A(u) = u^2/2 * (log(e/u) + 1/2).

    Limit as u -> 0+ is 0 (u^2 * log(u) -> 0).
    """
    if u <= 0.0:
        return 0.0
    return float((u ** 2 / 2.0) * (np.log(np.e / u) + 0.5))


def G_eps_positive_log(beta: float, eps: float) -> float:
    """G_eps(beta) = (1/eps) * int_0^eps F_log(beta + s) ds.

    Closed form: [A(beta+s)]_0^eps / eps where A(u) = u^2/2 * (log(e/u) + 1/2).
    """
    return (_antideriv_log(beta + eps) - _antideriv_log(max(beta, 0.0))) / eps


def G_eps_positive_sqrt(beta: float, eps: float) -> float:
    """G_eps(beta) = (1/eps) * int_0^eps sqrt(beta + s) ds.

    = (2 / (3*eps)) * ((beta+eps)^1.5 - max(beta, 0)^1.5).
    """
    upper = max(beta + eps, 0.0)
    lower = max(beta, 0.0)
    return float((2.0 / (3.0 * eps)) * (upper ** 1.5 - lower ** 1.5))


# ---------------------------------------------------------------------------
# Negative-side ramp regularization for sqrt
# ell_eps^-(x) = max(0, min(1, -x/eps))
# G_eps^-(beta) = (1/eps) * int_{-eps}^0 F_sqrt(beta + s) ds
# ---------------------------------------------------------------------------

def G_eps_negative_sqrt(beta: float, eps: float) -> float:
    """Negative-side ramp regularization for F_sqrt.

    G_eps^-(beta) = (1/eps) * int_{-eps}^0 sqrt(beta + s) ds (for beta + s >= 0)
    = (2 / (3*eps)) * [beta^1.5 - max(0, beta - eps)^1.5]
    """
    if beta <= 0.0:
        return 0.0
    upper = beta ** 1.5
    lower = max(beta - eps, 0.0) ** 1.5
    return float((2.0 / (3.0 * eps)) * (upper - lower))


# ---------------------------------------------------------------------------
# ODE solvers
# ---------------------------------------------------------------------------

def solve_hard_ode(
    F,
    t_eval: np.ndarray,
    beta0: float = 0.0,
    rtol: float = 2e-12,
    atol: float = 2e-14,
) -> np.ndarray:
    """Solve hard ODE dot beta = F(beta), beta(0) = beta0 using DOP853.

    Parameters
    ----------
    F : callable
        Right-hand side F(beta).
    t_eval : np.ndarray
        Time points at which to record the solution.
    beta0 : float
        Initial condition.
    rtol, atol : float
        Relative and absolute tolerances for the integrator.

    Returns
    -------
    np.ndarray
        Solution array of shape (len(t_eval),).
    """
    def rhs(t, y):
        return [F(y[0])]

    sol = solve_ivp(
        rhs,
        [t_eval[0], t_eval[-1]],
        [beta0],
        method="DOP853",
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        dense_output=False,
    )
    return sol.y[0]


def solve_regularized_ode(
    G_eps,
    eps: float,
    t_eval: np.ndarray,
    beta0: float = 0.0,
    rtol: float = 2e-12,
    atol: float = 2e-14,
) -> np.ndarray:
    """Solve regularized ODE dot beta_eps = G_eps(beta_eps) using DOP853.

    Parameters
    ----------
    G_eps : callable
        Right-hand side G_eps(beta, eps).
    eps : float
        Regularization parameter.
    t_eval : np.ndarray
        Time points at which to record the solution.
    beta0 : float
        Initial condition.
    rtol, atol : float
        Relative and absolute tolerances for the integrator.

    Returns
    -------
    np.ndarray
        Solution array of shape (len(t_eval),).
    """
    def rhs(t, y):
        return [G_eps(y[0], eps)]

    sol = solve_ivp(
        rhs,
        [t_eval[0], t_eval[-1]],
        [beta0],
        method="DOP853",
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        dense_output=False,
    )
    return sol.y[0]
