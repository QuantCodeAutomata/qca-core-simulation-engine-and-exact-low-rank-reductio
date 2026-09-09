"""Resampling convergence study for the empirical type-law approximation.

Draws sub-populations of size N from the full 116-bank universe, simulates
each, and measures convergence of statistics to the full-population limit.
"""

from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from src.eba.factor_construction import (
    compute_receiver_loadings,
    compute_sender_loadings,
    compute_exposure_matrix,
    compute_initial_buffers,
)


def compute_empirical_type_law_limit(
    types: List[dict],
    params: dict,
    T: float,
    dt: float,
    loss_fn: Callable[[np.ndarray], float],
    simulate_fn: Callable,
) -> dict:
    """Compute deterministic limit from the full empirical type distribution.

    Simulates the full N=116 population and records the terminal statistics
    that the resampled sub-populations should converge to.

    Parameters
    ----------
    types : list of dict
        Each element is a bank type with key 'holdings' (array of length K).
    params : dict
        Model parameters: lambda_E, eps, mu, r, eta, x_star.
    T : float
        Terminal time.
    dt : float
        Euler step size.
    loss_fn : callable
        loss_fn(X_T) -> float.
    simulate_fn : callable
        simulate_fn(X0, E, mu, r, T, dt) -> trajectory (steps+1, N).

    Returns
    -------
    dict
        Keys: loss, threshold_fraction, terminal_X.
    """
    S = np.array([t["holdings"] for t in types])  # (N, K)
    a = compute_receiver_loadings(S)
    b = compute_sender_loadings(S)
    E = compute_exposure_matrix(a, b, params["lambda_E"])
    x0 = compute_initial_buffers(a, params["eta"], params["x_star"])

    traj = simulate_fn(x0, E, params["mu"], params["r"], T, dt)
    X_T = traj[-1]
    N = len(x0)
    return {
        "loss": float(loss_fn(X_T)),
        "threshold_fraction": float(np.mean(X_T <= 0.0)),
        "terminal_X": X_T.copy(),
        "N": N,
    }


def run_resampling_experiment(
    types: List[dict],
    N_values: List[int],
    n_replications: int,
    params: dict,
    T: float,
    dt: float,
    loss_fn: Callable[[np.ndarray], float],
    simulate_fn: Callable,
    rng_seed: int = 42,
) -> pd.DataFrame:
    """Run resampling convergence study for a sequence of sub-population sizes.

    For each N in *N_values*, draw *n_replications* independent samples of
    size N (with replacement) from *types*, simulate each, compute the loss
    and threshold fraction, and record the absolute error relative to the
    full-population limit.

    Parameters
    ----------
    types : list of dict
        Full universe of bank types (length = full N).
    N_values : list of int
        Sub-population sizes to evaluate.
    n_replications : int
        Number of independent draws per N.
    params : dict
        Model parameters: lambda_E, eps, mu, r, eta, x_star.
    T : float
        Terminal time.
    dt : float
        Euler step size.
    loss_fn : callable
        loss_fn(X_T) -> float.
    simulate_fn : callable
        simulate_fn(X0, E, mu, r, T, dt) -> trajectory (steps+1, N).
    rng_seed : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: N, replication, loss, threshold_fraction, loss_error,
        threshold_error.
    """
    rng = np.random.default_rng(rng_seed)
    limit = compute_empirical_type_law_limit(types, params, T, dt, loss_fn, simulate_fn)
    limit_loss = limit["loss"]
    limit_thresh = limit["threshold_fraction"]

    # If params carries "c_E", use c_E/N_sub scaling for each sub-sample
    # (mean-field convention: total coupling stays fixed at c_E regardless of N).
    # Otherwise fall back to fixed params["lambda_E"].
    c_E = params.get("c_E", None)

    S_full = np.array([t["holdings"] for t in types])
    n_full = len(types)
    rows = []
    for N in N_values:
        lam = (c_E / N) if c_E is not None else params["lambda_E"]
        for rep in range(n_replications):
            idx = rng.choice(n_full, size=N, replace=True)
            S_sub = S_full[idx]
            a = compute_receiver_loadings(S_sub)
            b = compute_sender_loadings(S_sub)
            E = compute_exposure_matrix(a, b, lam)
            x0 = compute_initial_buffers(a, params["eta"], params["x_star"])
            traj = simulate_fn(x0, E, params["mu"], params["r"], T, dt)
            X_T = traj[-1]
            loss_val = float(loss_fn(X_T))
            thresh_val = float(np.mean(X_T <= 0.0))
            rows.append(
                {
                    "N": N,
                    "replication": rep,
                    "loss": loss_val,
                    "threshold_fraction": thresh_val,
                    "loss_error": abs(loss_val - limit_loss),
                    "threshold_error": abs(thresh_val - limit_thresh),
                }
            )
    return pd.DataFrame(rows)


def fit_log_log_slope(N_values: np.ndarray, errors: np.ndarray) -> float:
    """Fit the log-log slope of error vs. N by ordinary least squares.

    Fits the model log(error) = slope * log(N) + const.

    Parameters
    ----------
    N_values : np.ndarray
        Population sizes (positive integers).
    errors : np.ndarray
        Mean absolute errors at each N (positive floats).

    Returns
    -------
    float
        Estimated log-log slope.
    """
    log_N = np.log(N_values.astype(float))
    log_e = np.log(errors)
    slope, _ = np.polyfit(log_N, log_e, 1)
    return float(slope)
