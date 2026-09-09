"""Factor construction for the EBA sovereign contagion model.

Given a holdings matrix S (N x K) where S[i, k] is the sovereign holding of
bank i in bucket k, this module builds the exposure matrix and initial buffers
used in the N-bank contagion ODE.
"""

import numpy as np


def compute_receiver_loadings(holdings_matrix: np.ndarray) -> np.ndarray:
    """Compute selected-factor receiver loadings.

    a_{i,k} = s_{i,k} / sum_l s_{i,l}  (row-normalised).

    Each bank's sovereign portfolio is expressed as a fraction of its total
    disclosed sovereign holdings.

    Parameters
    ----------
    holdings_matrix : np.ndarray
        Shape (N, K).  Non-negative sovereign holdings.

    Returns
    -------
    np.ndarray
        Shape (N, K).  Rows sum to 1 (for banks with positive total holdings).
    """
    row_sums = holdings_matrix.sum(axis=1, keepdims=True)
    # Avoid division by zero for banks with zero total.
    row_sums = np.where(row_sums == 0.0, 1.0, row_sums)
    return holdings_matrix / row_sums


def compute_sender_loadings(holdings_matrix: np.ndarray) -> np.ndarray:
    """Compute sender loadings with selected-factor (column-mean) denominator.

    b_{i,k} = s_{i,k} / (N^{-1} * sum_m s_{m,k})
             = N * s_{i,k} / sum_m s_{m,k}.

    The column mean N^{-1} * sum_m b_{m,k} = 1 for all k.

    Parameters
    ----------
    holdings_matrix : np.ndarray
        Shape (N, K).

    Returns
    -------
    np.ndarray
        Shape (N, K).
    """
    N = holdings_matrix.shape[0]
    col_means = holdings_matrix.mean(axis=0, keepdims=True)
    col_means = np.where(col_means == 0.0, 1.0, col_means)
    return N * holdings_matrix / (N * col_means)


def compute_exposure_matrix(
    a: np.ndarray,
    b: np.ndarray,
    lambda_E: float,
) -> np.ndarray:
    """Compute exposure matrix e_{ij} = lambda_E * sum_k a_{i,k} * b_{j,k}.

    Equivalently, E = lambda_E * A @ B^T.

    The row-mean identity holds: N^{-1} * sum_j e_{ij} = lambda_E for all i,
    provided sum_k a_{i,k} = 1 and N^{-1} * sum_j b_{j,k} = 1 for all k.

    Parameters
    ----------
    a : np.ndarray
        Receiver loadings, shape (N, K).
    b : np.ndarray
        Sender loadings, shape (N, K).
    lambda_E : float
        Exposure intensity parameter.

    Returns
    -------
    np.ndarray
        Exposure matrix, shape (N, N).
    """
    return lambda_E * (a @ b.T)


def compute_initial_buffers(
    a: np.ndarray,
    eta: np.ndarray,
    x_star: float = 0.40,
) -> np.ndarray:
    """Compute initial capital buffers.

    x_i = x_star - sum_k eta_k * a_{i,k}  =  x_star - (A @ eta)_i.

    Parameters
    ----------
    a : np.ndarray
        Receiver loadings, shape (N, K).
    eta : np.ndarray
        Stress vector (sovereign haircuts), shape (K,).
    x_star : float
        Baseline capital ratio.

    Returns
    -------
    np.ndarray
        Initial buffer vector, shape (N,).
    """
    return x_star - (a @ eta)


def compute_full_book_receiver_loadings(
    holdings_matrix: np.ndarray,
    full_book_totals: np.ndarray,
) -> np.ndarray:
    """Compute receiver loadings using total balance-sheet denominator.

    a_{i,k} = s_{i,k} / full_book_total_i.

    This differs from the selected-factor denominator (sum of disclosed
    sovereign holdings) by using the bank's full balance-sheet total, making
    loadings much smaller and initial buffers closer to x_star.

    Parameters
    ----------
    holdings_matrix : np.ndarray
        Shape (N, K).
    full_book_totals : np.ndarray
        Total assets per bank, shape (N,).  Must be positive.

    Returns
    -------
    np.ndarray
        Shape (N, K).  Rows no longer sum to 1 in general.
    """
    totals = full_book_totals[:, np.newaxis]
    totals = np.where(totals == 0.0, 1.0, totals)
    return holdings_matrix / totals
