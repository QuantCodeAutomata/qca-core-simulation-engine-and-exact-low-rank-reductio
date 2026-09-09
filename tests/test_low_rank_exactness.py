"""
Pytest test suite for the low-rank contagion engine.

Tests cover:
  - Loss-function values at key points
  - Exact algebraic equivalence between direct and reduced solvers
  - Metric utilities
  - Diagonal cancellation in imbalance sums
  - Beta inference from direct path
"""

import numpy as np
import pytest

from src.losses import hard_indicator, negative_ramp, positive_ramp
from src.metrics import (
    sup_beta_error,
    sup_state_error,
    sup_threshold_error,
    threshold_fraction,
    threshold_fraction_path,
)
from src.models.finite_network import simulate_direct
from src.models.low_rank import (
    build_exposure_matrix,
    infer_beta_from_direct,
    simulate_reduced,
)


# ---------------------------------------------------------------------------
# Loss function tests
# ---------------------------------------------------------------------------


def test_hard_indicator_values():
    vals = hard_indicator(np.array([0.0, -1.0, 0.1]))
    assert vals[0] == 1.0, "hard_indicator(0) should be 1"
    assert vals[1] == 1.0, "hard_indicator(-1) should be 1"
    assert vals[2] == 0.0, "hard_indicator(0.1) should be 0"


def test_positive_ramp_values():
    eps = 0.2
    ell = lambda x: positive_ramp(np.atleast_1d(np.float64(x)), eps)[0]
    assert ell(0.0) == pytest.approx(1.0), "positive_ramp(0) = 1"
    assert ell(-1.0) == pytest.approx(1.0), "positive_ramp(-1) = 1"
    assert ell(eps / 2) == pytest.approx(0.5), "positive_ramp(eps/2) = 0.5"
    assert ell(eps) == pytest.approx(0.0), "positive_ramp(eps) = 0"
    assert ell(eps + 0.1) == pytest.approx(0.0), "positive_ramp(eps+0.1) = 0"


def test_negative_ramp_values():
    eps = 0.3
    ell = lambda x: negative_ramp(np.atleast_1d(np.float64(x)), eps)[0]
    assert ell(0.0) == pytest.approx(0.0), "negative_ramp(0) = 0"
    assert ell(-eps) == pytest.approx(1.0), "negative_ramp(-eps) = 1"
    assert ell(-eps / 2) == pytest.approx(0.5), "negative_ramp(-eps/2) = 0.5"


# ---------------------------------------------------------------------------
# Exposure matrix
# ---------------------------------------------------------------------------


def test_exposure_matrix_factorization():
    """e_ij = (1/K)*sum_k a_ik * b_jk, verified element-wise for K=1."""
    rng = np.random.default_rng(7)
    N = 6
    a = rng.random((N, 1))
    b = rng.random((N, 1))
    e = build_exposure_matrix(a, b)
    assert e.shape == (N, N)
    for i in range(N):
        for j in range(N):
            expected = float(a[i, 0] * b[j, 0])  # K=1, factor of 1/1=1
            assert e[i, j] == pytest.approx(expected, rel=1e-14)


def test_build_exposure_matrix_shape():
    rng = np.random.default_rng(99)
    N, K = 10, 3
    a = rng.random((N, K))
    b = rng.random((N, K))
    e = build_exposure_matrix(a, b)
    assert e.shape == (N, N)


# ---------------------------------------------------------------------------
# Diagonal cancellation
# ---------------------------------------------------------------------------


def test_diagonal_cancellation():
    """
    The imbalance sum (r/N)*sum_j(e_ij - e_ji) must give zero contribution
    from the diagonal terms (e_ii - e_ii = 0).
    """
    rng = np.random.default_rng(13)
    N = 8
    e = rng.random((N, N))
    # Row-sum minus col-sum
    row_sum = e.sum(axis=1)
    col_sum = e.sum(axis=0)
    diff = row_sum - col_sum  # Lambda * N / r

    # If we add a diagonal-only matrix (same diagonal, zeros off-diag):
    diag_mat = np.diag(np.diag(e))
    row_sum_d = diag_mat.sum(axis=1)
    col_sum_d = diag_mat.sum(axis=0)
    diff_d = row_sum_d - col_sum_d

    # Diagonal contributes e_ii - e_ii = 0 to each position
    np.testing.assert_allclose(
        diff_d, np.zeros(N), atol=1e-15,
        err_msg="Diagonal elements should cancel in imbalance sum"
    )


# ---------------------------------------------------------------------------
# Direct vs reduced exact agreement
# ---------------------------------------------------------------------------


def _run_comparison(N, K, seed, loss_fn, mu=0.1, r=0.02, T=0.5, dt=1e-3):
    """Helper: build random K-rank system, run both solvers, return errors."""
    rng = np.random.default_rng(seed)
    a = rng.random((N, K)) + 0.1
    b = rng.random((N, K)) + 0.1
    x = rng.standard_normal(N) * 0.3 + 0.5

    e = build_exposure_matrix(a, b)

    res_d = simulate_direct(x, e, mu, r, T, dt, loss_fn)
    res_r = simulate_reduced(x, a, b, mu, r, T, dt, loss_fn)

    state_err = sup_state_error(res_d["X_path"], res_r["X_path"])
    return state_err


def test_direct_reduced_exact_agreement_k1():
    err = _run_comparison(N=5, K=1, seed=0, loss_fn=hard_indicator)
    assert err < 1e-10, f"K=1 state error {err:.3e} exceeds 1e-10"


def test_direct_reduced_exact_agreement_k2():
    err = _run_comparison(N=8, K=2, seed=1, loss_fn=hard_indicator)
    assert err < 1e-10, f"K=2 state error {err:.3e} exceeds 1e-10"


# ---------------------------------------------------------------------------
# Metric utilities
# ---------------------------------------------------------------------------


def test_threshold_fraction_range():
    """h_t^N must always lie in [0, 1]."""
    rng = np.random.default_rng(42)
    N, T_steps = 50, 200
    X_path = rng.standard_normal((T_steps, N))
    h = threshold_fraction_path(X_path)
    assert np.all(h >= 0.0) and np.all(h <= 1.0)


def test_beta_monotone_with_positive_loss():
    """
    With hard_indicator (non-negative loss) and any initial state,
    beta_k must be non-decreasing because
        beta^{n+1} = beta^n + dt * m^n  and  m^n >= 0.
    """
    rng = np.random.default_rng(5)
    N, K = 10, 2
    a = rng.random((N, K)) + 0.1
    b = rng.random((N, K)) + 0.1
    x = -rng.random(N) * 0.5  # negative initial states → always in distress

    res = simulate_reduced(x, a, b, mu=-0.1, r=0.0, T=1.0, dt=1e-3,
                           loss_fn=hard_indicator)
    beta_path = res["beta_path"]
    diffs = np.diff(beta_path, axis=0)
    assert np.all(diffs >= -1e-15), "beta should be non-decreasing with positive loss"


# ---------------------------------------------------------------------------
# Infer beta from direct path
# ---------------------------------------------------------------------------


def test_infer_beta_agrees_with_reduced():
    """
    Beta inferred from a direct path must match the beta produced by the
    reduced solver to within floating-point tolerance.
    """
    rng = np.random.default_rng(99)
    N, K = 6, 2
    a = rng.random((N, K)) + 0.1
    b = rng.random((N, K)) + 0.1
    x = rng.standard_normal(N) * 0.4 + 0.3

    e = build_exposure_matrix(a, b)
    dt = 5e-4
    T = 0.3

    res_d = simulate_direct(x, e, mu=0.05, r=0.01, T=T, dt=dt,
                            loss_fn=hard_indicator)
    res_r = simulate_reduced(x, a, b, mu=0.05, r=0.01, T=T, dt=dt,
                             loss_fn=hard_indicator)

    beta_inferred = infer_beta_from_direct(res_d["X_path"], b, hard_indicator, dt)

    err = sup_beta_error(beta_inferred, res_r["beta_path"])
    assert err < 1e-10, f"inferred beta error {err:.3e} exceeds 1e-10"
