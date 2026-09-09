"""Tests for the EBA data modules and factor construction."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eba.cleaning import (
    clean_tiny_negatives,
    remove_aggregate_placeholders,
    remove_zero_institutions,
)
from src.eba.factor_construction import (
    compute_receiver_loadings,
    compute_sender_loadings,
    compute_exposure_matrix,
    compute_initial_buffers,
    compute_full_book_receiver_loadings,
)
from src.analysis.svd_surrogates import (
    compute_svd_approximation,
    compute_frobenius_relative_error,
)
from src.models.contagion import simulate_euler


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def small_holdings():
    """A small (4, 3) non-negative holdings matrix for basic tests."""
    return np.array([
        [100.0,  50.0,  20.0],
        [  5.0, 200.0,  30.0],
        [ 10.0,  10.0, 150.0],
        [ 80.0,  80.0,  80.0],
    ])


@pytest.fixture()
def small_df():
    """Small DataFrame for cleaning tests."""
    return pd.DataFrame({
        "institution_name": ["Alpha", "Alpha", "Beta", "Beta", "Total"],
        "sovereign": ["FR", "DE", "FR", "DE", "FR"],
        "holdings_meur": [-0.0005, 50.0, -1.5, 30.0, 0.0],
    })


# ---------------------------------------------------------------------------
# Cleaning tests
# ---------------------------------------------------------------------------

def test_clean_tiny_negatives(small_df):
    """Values in [-0.001, 0) become 0; values < -0.001 stay as-is."""
    df_clean = clean_tiny_negatives(small_df, col="holdings_meur", threshold=-0.001)
    # -0.0005 >= -0.001 => becomes 0
    alpha_fr = df_clean.loc[
        (df_clean["institution_name"] == "Alpha") & (df_clean["sovereign"] == "FR"),
        "holdings_meur",
    ].iloc[0]
    assert alpha_fr == 0.0, f"Expected 0.0, got {alpha_fr}"
    # -1.5 < -0.001 => stays -1.5
    beta_fr = df_clean.loc[
        (df_clean["institution_name"] == "Beta") & (df_clean["sovereign"] == "FR"),
        "holdings_meur",
    ].iloc[0]
    assert beta_fr == -1.5, f"Expected -1.5, got {beta_fr}"


def test_clean_tiny_negatives_no_mutation(small_df):
    """clean_tiny_negatives should return a copy, not mutate the input."""
    original = small_df["holdings_meur"].copy()
    _ = clean_tiny_negatives(small_df, col="holdings_meur")
    assert (small_df["holdings_meur"] == original).all()


# ---------------------------------------------------------------------------
# Receiver and sender loadings
# ---------------------------------------------------------------------------

def test_receiver_loadings_sum_to_one(small_holdings):
    """Each row of receiver loadings should sum to 1."""
    a = compute_receiver_loadings(small_holdings)
    row_sums = a.sum(axis=1)
    np.testing.assert_allclose(row_sums, np.ones(small_holdings.shape[0]), atol=1e-14)


def test_sender_loadings_column_mean_one(small_holdings):
    """Column mean of sender loadings should be 1 for each factor."""
    b = compute_sender_loadings(small_holdings)
    col_means = b.mean(axis=0)
    np.testing.assert_allclose(col_means, np.ones(small_holdings.shape[1]), atol=1e-12)


# ---------------------------------------------------------------------------
# Exposure matrix
# ---------------------------------------------------------------------------

def test_exposure_matrix_shape(small_holdings):
    """Exposure matrix should be (N, N)."""
    a = compute_receiver_loadings(small_holdings)
    b = compute_sender_loadings(small_holdings)
    E = compute_exposure_matrix(a, b, lambda_E=0.075)
    N = small_holdings.shape[0]
    assert E.shape == (N, N)


def test_row_mean_identity(small_holdings):
    """N^{-1} * sum_j e_{ij} = lambda_E for all i."""
    lambda_E = 0.075
    a = compute_receiver_loadings(small_holdings)
    b = compute_sender_loadings(small_holdings)
    E = compute_exposure_matrix(a, b, lambda_E)
    row_means = E.mean(axis=1)
    np.testing.assert_allclose(row_means, lambda_E * np.ones(E.shape[0]), atol=1e-13)


# ---------------------------------------------------------------------------
# Initial buffers
# ---------------------------------------------------------------------------

def test_initial_buffers_finite(small_holdings):
    """All initial buffers should be finite (no NaN or Inf)."""
    a = compute_receiver_loadings(small_holdings)
    K = small_holdings.shape[1]
    eta = np.ones(K) * 0.1
    x0 = compute_initial_buffers(a, eta, x_star=0.40)
    assert np.all(np.isfinite(x0)), "Some initial buffers are not finite"


# ---------------------------------------------------------------------------
# Negative-side ramp at zero
# ---------------------------------------------------------------------------

def test_negative_ramp_at_zero():
    """Negative-side ramp ell_eps^-(0) = 0 for any eps > 0."""
    from src.models.contagion import _negative_ramp
    for eps in [0.01, 0.05, 0.10]:
        val = _negative_ramp(np.array([0.0]), eps)[0]
        assert val == 0.0, f"ell_eps^-(0) = {val} != 0 for eps={eps}"


# ---------------------------------------------------------------------------
# SVD surrogate tests
# ---------------------------------------------------------------------------

def test_svd_frobenius_decreasing(small_holdings):
    """Relative Frobenius error should decrease (or stay equal) with rank."""
    a = compute_receiver_loadings(small_holdings)
    b = compute_sender_loadings(small_holdings)
    E = compute_exposure_matrix(a, b, lambda_E=0.075)
    prev_err = float("inf")
    for rank in range(1, small_holdings.shape[0] + 1):
        E_r = compute_svd_approximation(E, rank)
        err = compute_frobenius_relative_error(E_r, E)
        assert err <= prev_err + 1e-14, (
            f"Frobenius error increased from {prev_err:.4e} to {err:.4e} at rank={rank}"
        )
        prev_err = err


def test_svd_rank_full_is_exact(small_holdings):
    """SVD at full rank should recover E exactly."""
    a = compute_receiver_loadings(small_holdings)
    b = compute_sender_loadings(small_holdings)
    E = compute_exposure_matrix(a, b, lambda_E=0.075)
    full_rank = min(E.shape)
    E_full = compute_svd_approximation(E, full_rank)
    err = compute_frobenius_relative_error(E_full, E)
    assert err < 1e-12, f"Full-rank SVD not exact: relative Frobenius error = {err:.2e}"


# ---------------------------------------------------------------------------
# Simulation sanity checks
# ---------------------------------------------------------------------------

def test_simulation_no_contagion():
    """With all-positive X0 and eps=0.05, and mu=r=0, nothing should change."""
    N = 4
    X0 = np.ones(N) * 0.5       # all well above threshold
    E = np.full((N, N), 0.075)  # arbitrary exposures
    traj = simulate_euler(X0, E, mu=0.0, r=0.0, T=3.0, dt=1e-3, eps=0.05)
    # With X > 0 always, ell_eps^- = 0, so X should be constant.
    np.testing.assert_allclose(traj[-1], X0, atol=1e-14)


def test_simulation_contagion_reduces_X():
    """Banks below threshold should push down others via contagion."""
    N = 2
    X0 = np.array([-0.1, 0.5])   # bank 0 is distressed
    E = np.array([[0.0, 0.0], [0.1, 0.0]])  # bank 1 exposed to bank 0
    traj = simulate_euler(X0, E, mu=0.0, r=0.0, T=1.0, dt=1e-3, eps=0.05)
    # Bank 1 should have decreased due to contagion from bank 0.
    assert traj[-1, 1] < X0[1], "Contagion should reduce X_1"
