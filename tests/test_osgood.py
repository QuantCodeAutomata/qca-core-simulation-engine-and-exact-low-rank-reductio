"""Tests for the Osgood boundary scalar ODE module."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments.osgood import (
    F_linear,
    F_log,
    F_sqrt,
    G_eps_positive_linear,
    G_eps_positive_log,
    G_eps_positive_sqrt,
    G_eps_negative_sqrt,
    solve_regularized_ode,
)


# ---------------------------------------------------------------------------
# F values at zero
# ---------------------------------------------------------------------------

def test_F_linear_at_zero():
    assert F_linear(0) == 0.0


def test_F_log_at_zero():
    """F_log(0) = 0 by continuity of a*log(e/a) as a -> 0+."""
    assert F_log(0) == 0.0


def test_F_sqrt_at_zero():
    assert F_sqrt(0) == 0.0


# ---------------------------------------------------------------------------
# G_eps closed-form formulas
# ---------------------------------------------------------------------------

def test_G_eps_linear_formula():
    """G_eps_positive_linear(beta, eps) = beta + eps/2."""
    beta, eps = 0.5, 0.1
    result = G_eps_positive_linear(beta, eps)
    expected = beta + eps / 2.0
    assert abs(result - expected) < 1e-15


def test_G_eps_sqrt_formula():
    """G_eps_positive_sqrt(0, eps) = (2/(3*eps)) * eps^1.5 = (2/3)*sqrt(eps)."""
    eps = 0.04
    result = G_eps_positive_sqrt(0.0, eps)
    expected = (2.0 / (3.0 * eps)) * (eps ** 1.5)
    assert abs(result - expected) < 1e-15


def test_G_eps_log_nonneg():
    """G_eps_positive_log should be non-negative for beta=0 and small eps."""
    for eps in [0.1, 0.01, 0.001]:
        assert G_eps_positive_log(0.0, eps) >= 0.0


def test_G_eps_negative_sqrt_at_zero():
    """Negative ramp at beta=0 gives zero (no distress to the left)."""
    for eps in [0.05, 0.1, 0.001]:
        assert G_eps_negative_sqrt(0.0, eps) == 0.0


# ---------------------------------------------------------------------------
# Exact solution for linear case
# ---------------------------------------------------------------------------

def test_beta_linear_exact():
    """beta_eps(t) = (eps/2)*(e^t - 1) for G_eps_positive_linear."""
    eps = 0.01
    t_check = 0.5
    t_eval = np.array([0.0, t_check])
    beta_eps = solve_regularized_ode(G_eps_positive_linear, eps, t_eval)
    expected = (eps / 2.0) * (np.exp(t_check) - 1.0)
    assert abs(beta_eps[-1] - expected) < 1e-13


# ---------------------------------------------------------------------------
# Monotonicity: beta_{eps/2} <= beta_eps (positive-side ramp)
# ---------------------------------------------------------------------------

def test_monotonicity_positive_ramp_linear():
    """Halving eps decreases the regularized solution for linear F."""
    t_eval = np.linspace(0.0, 1.0, 201)
    eps = 0.1
    beta_eps = solve_regularized_ode(G_eps_positive_linear, eps, t_eval)
    beta_half = solve_regularized_ode(G_eps_positive_linear, eps / 2.0, t_eval)
    # beta_{eps/2} <= beta_eps pointwise (tolerance for numerical error)
    assert np.all(beta_half - beta_eps <= 1e-14), (
        "Monotonicity violated: beta_{eps/2} > beta_eps somewhere"
    )


def test_monotonicity_positive_ramp_sqrt():
    """Halving eps decreases the regularized solution for sqrt F."""
    t_eval = np.linspace(0.0, 1.0, 201)
    eps = 0.1
    beta_eps = solve_regularized_ode(G_eps_positive_sqrt, eps, t_eval)
    beta_half = solve_regularized_ode(G_eps_positive_sqrt, eps / 2.0, t_eval)
    # Allow tiny numerical tolerance
    assert np.all(beta_half - beta_eps <= 1e-12), (
        "Monotonicity violated for sqrt positive ramp"
    )


# ---------------------------------------------------------------------------
# Negative-side ramp selects smaller solution for sqrt
# ---------------------------------------------------------------------------

def test_negative_ramp_sqrt_converges_lower():
    """Negative-side ramp trajectory is below positive-side for sqrt F."""
    t_eval = np.linspace(0.0, 1.0, 201)
    eps = 0.05
    beta_pos = solve_regularized_ode(G_eps_positive_sqrt, eps, t_eval)
    beta_neg = solve_regularized_ode(G_eps_negative_sqrt, eps, t_eval)
    # Negative ramp selects beta=0; positive ramp selects (t/2)^2 >= 0.
    assert np.all(beta_neg - beta_pos <= 1e-10), (
        "Negative ramp should select a solution <= positive ramp"
    )


# ---------------------------------------------------------------------------
# Convergence slopes
# ---------------------------------------------------------------------------

def _compute_errors_and_slope(G_eps_fn, beta_limit_fn, n_fit=4):
    t_eval = np.linspace(0.0, 1.0, 501)
    eps_grid = np.array([2.0 ** (-k) for k in range(4, 13)])
    errors = []
    for eps in eps_grid:
        beta = solve_regularized_ode(G_eps_fn, eps, t_eval)
        limit = beta_limit_fn(t_eval)
        errors.append(float(np.max(np.abs(beta - limit))))
    log_eps = np.log(eps_grid[-n_fit:])
    log_err = np.log(np.array(errors[-n_fit:]))
    slope, _ = np.polyfit(log_eps, log_err, 1)
    return float(slope)


def test_slope_linear_near_1():
    """Log-log slope for linear case should be close to 1."""
    slope = _compute_errors_and_slope(
        G_eps_positive_linear,
        lambda t: np.zeros_like(t),   # beta_limit = 0
    )
    assert 0.95 <= slope <= 1.05, f"Linear slope = {slope:.4f}, expected in [0.95, 1.05]"


def test_slope_sqrt_near_half():
    """Log-log slope for sqrt positive ramp should be close to 0.5."""
    slope = _compute_errors_and_slope(
        G_eps_positive_sqrt,
        lambda t: (t / 2.0) ** 2,     # beta_limit = (t/2)^2
    )
    assert 0.45 <= slope <= 0.55, f"Sqrt slope = {slope:.4f}, expected in [0.45, 0.55]"
