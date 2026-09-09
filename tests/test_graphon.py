"""
Pytest test suite for graphon dynamics modules.

Tests cover:
  - Loss functions (positive ramp, hard indicator)
  - Graphon kernel construction (block, Bessel truncation)
  - Simulator correctness (shapes, threshold range)
  - Bessel coefficient properties and approximation quality
"""

import numpy as np
import pytest
from scipy.special import iv

from src.losses import positive_ramp, hard_indicator
from src.models.graphon import (
    simulate_graphon,
    compute_threshold_fraction_path,
    build_kernel_from_modes,
)
from src.kernels.trig_family import (
    build_block_kernel,
    build_smooth_kernel_exact,
    build_smooth_kernel_bessel_truncation,
)


# ── Shared fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def exp5_grid():
    """Standard M=100 midpoint grid (small, for speed)."""
    M = 100
    return (np.arange(M) + 0.5) / M


@pytest.fixture
def exp5_B():
    return np.array([[0.38, 0.24], [0.31, 0.36]])


@pytest.fixture
def exp5_partition():
    return [0.0, 0.5, 1.0]


# ── Test 1: initial profile ─────────────────────────────────────────────────────

def test_graphon_x0_profile():
    """Exp 5 piecewise-linear x_0 evaluated at u=0.25 and u=0.75."""
    def x0(u):
        if u < 0.5:
            return -0.18 + 1.95 * u
        return 0.82 + 1.75 * (u - 0.5)

    expected_025 = -0.18 + 1.95 * 0.25    # = 0.3075
    expected_075 = 0.82 + 1.75 * 0.25     # = 1.2575

    assert abs(x0(0.25) - expected_025) < 1e-14
    assert abs(x0(0.75) - expected_075) < 1e-14

    # Verify exact numerical values
    assert abs(expected_025 - 0.3075) < 1e-14
    assert abs(expected_075 - 1.2575) < 1e-14


# ── Test 2: positive ramp continuity ───────────────────────────────────────────

def test_positive_ramp_continuity():
    """positive_ramp is continuous at x=0 and x=eps."""
    eps = 0.02
    delta = 1e-10

    # At x = 0: value should be 1.0 from both sides
    val_at_zero      = positive_ramp(np.array([0.0]), eps)[0]
    val_just_left    = positive_ramp(np.array([-delta]), eps)[0]
    val_just_right   = positive_ramp(np.array([delta]), eps)[0]

    assert abs(val_at_zero - 1.0) < 1e-14,   "ramp(0) must equal 1"
    assert abs(val_just_left - 1.0) < 1e-10,  "ramp continuous from left at 0"
    assert abs(val_just_right - (1.0 - delta / eps)) < 1e-10, "ramp continuous from right at 0"

    # At x = eps: value should be 0.0 from both sides
    val_at_eps     = positive_ramp(np.array([eps]), eps)[0]
    val_left_eps   = positive_ramp(np.array([eps - delta]), eps)[0]
    val_right_eps  = positive_ramp(np.array([eps + delta]), eps)[0]

    assert abs(val_at_eps - 0.0) < 1e-14,   "ramp(eps) must equal 0"
    assert val_left_eps  < 1e-8,             "ramp continuous from left at eps"
    assert abs(val_right_eps - 0.0) < 1e-14, "ramp continuous from right at eps"


# ── Test 3: kernel symmetry check ──────────────────────────────────────────────

def test_kernel_symmetry_check(exp5_B, exp5_partition):
    """Full exp_5 kernel is NOT symmetric because B[0,1] ≠ B[1,0]."""
    # Two-point grid: one point in each block
    grid = np.array([0.25, 0.75])

    W_block  = build_block_kernel(grid, exp5_B, exp5_partition)
    W_smooth = build_smooth_kernel_exact(grid, amplitude=0.16, decay=10.0)
    W_full   = W_block + W_smooth

    # Smooth part is symmetric so difference = B[0,1] - B[1,0]
    asymmetry = W_full[0, 1] - W_full[1, 0]
    expected_asymmetry = exp5_B[0, 1] - exp5_B[1, 0]   # 0.24 - 0.31 = -0.07

    assert abs(asymmetry - expected_asymmetry) < 1e-12, (
        f"Expected asymmetry {expected_asymmetry:.4f}, got {asymmetry:.4f}"
    )
    # Crucially: W is not symmetric
    assert abs(asymmetry) > 0.05, "Kernel must be non-symmetric for exp 5"


# ── Test 4: Bessel truncation convergence ──────────────────────────────────────

def test_bessel_truncation_convergence():
    """M=16 Bessel truncation is extremely close to the exact smooth kernel."""
    N = 80
    grid = (np.arange(N) + 0.5) / N

    W_exact = build_smooth_kernel_exact(grid, amplitude=0.16, decay=10.0)
    W_16    = build_smooth_kernel_bessel_truncation(grid, M=16,
                                                    amplitude=0.16, decay=10.0)
    max_err = float(np.max(np.abs(W_exact - W_16)))

    assert max_err < 1e-8, (
        f"M=16 Bessel truncation error {max_err:.3e} should be < 1e-8"
    )


# ── Test 5: threshold fraction range ───────────────────────────────────────────

def test_graphon_threshold_fraction_range():
    """h_n = (1/M) Σ 1{X_i^n ≤ 0} lies in [0, 1] for all time steps."""
    rng = np.random.default_rng(seed=42)
    X_path = rng.standard_normal((200, 50))  # 200 steps, 50 agents
    h_path = compute_threshold_fraction_path(X_path)

    assert h_path.shape == (200,)
    assert np.all(h_path >= 0.0), "h_n must be >= 0"
    assert np.all(h_path <= 1.0), "h_n must be <= 1"


# ── Test 6: simulate_graphon output shapes ─────────────────────────────────────

def test_simulate_graphon_shape():
    """simulate_graphon returns arrays with the correct shapes."""
    M = 10
    W  = np.eye(M) * 0.5
    x0 = np.random.default_rng(7).standard_normal(M)
    dt = 0.1
    T  = 1.0
    n_steps = int(round(T / dt))   # = 10

    result = simulate_graphon(W, x0, mu=-0.01, r=0.0, dt=dt, T=T,
                              loss_fn=hard_indicator)

    assert result["X_path"].shape  == (n_steps + 1, M), "X_path shape mismatch"
    assert result["H_path"].shape  == (n_steps + 1, M), "H_path shape mismatch"
    assert result["h_path"].shape  == (n_steps + 1,),   "h_path shape mismatch"
    assert result["t_grid"].shape  == (n_steps + 1,),   "t_grid shape mismatch"

    # t_grid must start at 0 and end at T
    assert abs(result["t_grid"][0] - 0.0) < 1e-14
    assert abs(result["t_grid"][-1] - T)  < 1e-14

    # H_path[0] must be zero (no accumulated loss at t=0)
    assert np.allclose(result["H_path"][0], 0.0), "H_path[0] must be zero"


# ── Test 7: block kernel values ─────────────────────────────────────────────────

def test_block_kernel_values(exp5_B, exp5_partition):
    """build_block_kernel returns correct B values in each block."""
    grid = np.array([0.25, 0.75])   # one point per block
    W = build_block_kernel(grid, exp5_B, exp5_partition)

    assert W.shape == (2, 2)
    assert abs(W[0, 0] - exp5_B[0, 0]) < 1e-14, f"W[0,0] = {W[0,0]}, expected {exp5_B[0,0]}"
    assert abs(W[0, 1] - exp5_B[0, 1]) < 1e-14, f"W[0,1] = {W[0,1]}, expected {exp5_B[0,1]}"
    assert abs(W[1, 0] - exp5_B[1, 0]) < 1e-14, f"W[1,0] = {W[1,0]}, expected {exp5_B[1,0]}"
    assert abs(W[1, 1] - exp5_B[1, 1]) < 1e-14, f"W[1,1] = {W[1,1]}, expected {exp5_B[1,1]}"


# ── Test 8: Bessel coefficients are positive ────────────────────────────────────

def test_bessel_coefficients_positive():
    """Modified Bessel functions I_m(5) are strictly positive for all m."""
    alpha = 5.0
    for m in range(20):
        val = float(iv(m, alpha))
        assert val > 0.0, f"iv({m}, {alpha}) = {val} should be > 0"


# ── Test 9: kernel error decreases with M ──────────────────────────────────────

def test_kernel_error_decreasing_with_M():
    """Bessel truncation kernel error is strictly decreasing as M grows."""
    N = 60
    grid = (np.arange(N) + 0.5) / N

    W_exact = build_smooth_kernel_exact(grid, amplitude=0.16, decay=10.0)

    errors = []
    for M in [1, 2, 4, 8, 16]:
        W_M = build_smooth_kernel_bessel_truncation(grid, M=M,
                                                    amplitude=0.16, decay=10.0)
        errors.append(float(np.max(np.abs(W_exact - W_M))))

    # Errors must be strictly decreasing
    for i in range(len(errors) - 1):
        assert errors[i] > errors[i + 1], (
            f"Error did not decrease: errors[{i}]={errors[i]:.3e} "
            f"vs errors[{i+1}]={errors[i+1]:.3e}"
        )
