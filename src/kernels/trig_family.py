"""
Trigonometric / Bessel kernel family for graphon contagion experiments.

Provides:
  - Exact smooth component  0.16 * exp(-10 sin²(π(u-v)))
  - Its M-term Bessel–Fourier truncation
  - Block-structured background kernel

Mathematical foundation
-----------------------
Let φ(θ) = exp(-decay * sin²(θ/2)) where θ = 2π(u-v).

Using sin²(θ/2) = (1 - cos θ)/2:
    φ(θ) = e^{-decay/2} * exp((decay/2) * cos θ)

The modified Bessel expansion of exp(α cos θ) (α = decay/2) is:
    exp(α cos θ) = I₀(α) + 2 Σ_{m≥1} I_m(α) cos(mθ)

Hence the M-mode Bessel truncation of amplitude * φ(2π(u-v)) is:
    W_sm^{(M)}(u,v) = amplitude * e^{-α} * [I₀(α) + 2 Σ_{m=1}^M I_m(α) cos(2πm(u-v))]
"""

import numpy as np
from scipy.special import iv  # modified Bessel function of the first kind


# ──────────────────────────────────────────────────────────────────────────────
# Exact smooth kernel component
# ──────────────────────────────────────────────────────────────────────────────

def build_smooth_kernel_exact(
    grid: np.ndarray,
    amplitude: float = 0.16,
    decay: float = 10.0,
) -> np.ndarray:
    """
    Build exact smooth kernel component on grid × grid.

        W_sm(u, v) = amplitude * exp(-decay * sin²(π(u-v)))

    Parameters
    ----------
    grid : np.ndarray
        Evaluation points in [0, 1], shape (N,).
    amplitude : float
        Prefactor (default 0.16).
    decay : float
        Decay exponent (default 10.0).

    Returns
    -------
    np.ndarray
        Exact smooth kernel matrix, shape (N, N).
    """
    diff = grid[:, None] - grid[None, :]          # (N, N)
    return amplitude * np.exp(-decay * np.sin(np.pi * diff) ** 2)


# ──────────────────────────────────────────────────────────────────────────────
# Bessel–Fourier truncation of the smooth kernel
# ──────────────────────────────────────────────────────────────────────────────

def build_smooth_kernel_bessel_truncation(
    grid: np.ndarray,
    M: int,
    amplitude: float = 0.16,
    decay: float = 10.0,
) -> np.ndarray:
    """
    Build the M-mode Bessel–Fourier truncation of the smooth kernel.

        W_sm^{(M)}(u,v) = amplitude * e^{-α} * [I₀(α) + 2 Σ_{m=1}^M I_m(α) cos(2πm(u-v))]

    where α = decay / 2.

    The identity used is:
        amplitude * exp(-decay * sin²(π(u-v)))
        = amplitude * e^{-α} * exp(α cos(2π(u-v)))
        = amplitude * e^{-α} * [I₀(α) + 2 Σ_{m≥1} I_m(α) cos(2πm(u-v))]

    Parameters
    ----------
    grid : np.ndarray
        Evaluation points in [0, 1], shape (N,).
    M : int
        Number of Fourier modes to retain (beyond the constant term m=0).
    amplitude : float
        Prefactor (default 0.16).
    decay : float
        Decay exponent (default 10.0).

    Returns
    -------
    np.ndarray
        Truncated smooth kernel matrix, shape (N, N).
    """
    alpha = decay / 2.0                           # Bessel argument (= 5 for decay=10)
    factor = amplitude * np.exp(-alpha)

    diff = grid[:, None] - grid[None, :]          # (N, N)

    # m = 0 constant term
    W = factor * float(iv(0, alpha)) * np.ones_like(diff)

    for m in range(1, M + 1):
        c_m = factor * 2.0 * float(iv(m, alpha))
        W += c_m * np.cos(2.0 * np.pi * m * diff)

    return W


# ──────────────────────────────────────────────────────────────────────────────
# Block-structured background kernel
# ──────────────────────────────────────────────────────────────────────────────

def build_block_kernel(
    grid: np.ndarray,
    B: np.ndarray,
    partition: list,
) -> np.ndarray:
    """
    Build a block-constant kernel matrix from a block matrix B and partition.

    Block k is the half-open interval [partition[k], partition[k+1]) for
    k < n_blocks − 1, and [partition[-2], partition[-1]] for the last block.

    Parameters
    ----------
    grid : np.ndarray
        Evaluation points in [0, 1], shape (N,).
    B : np.ndarray
        Block interaction matrix, shape (n_blocks, n_blocks).
        B[i, j] is the kernel value for block i (row) × block j (column).
    partition : list of float
        Sorted boundary points [p_0, p_1, …, p_K] with p_0 ≤ grid.min()
        and p_K ≥ grid.max().  Produces K blocks.

    Returns
    -------
    np.ndarray
        Block kernel matrix, shape (N, N).
    """
    # Interior boundaries (exclude outer edges) used as bin edges for digitize.
    # np.digitize with right=False counts: bins[i-1] <= x < bins[i].
    interior = np.array(partition[1:-1])
    block_idx = np.digitize(grid, interior, right=False)   # shape (N,)
    # Fancy-index: W[i, j] = B[block_idx[i], block_idx[j]]
    return B[block_idx[:, None], block_idx[None, :]]
