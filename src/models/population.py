"""
Population-limit helpers for the group-Gaussian contagion model.

Under the group-Gaussian assumption each institution i in group g has
initial state x_i ~ N(m_g, sigma_g^2) and factor loadings a_{i,k} = a_{g,k},
b_{i,k} = b_{g,k}.  In the mean-field limit the K-dimensional sufficient
statistic satisfies the ODE

    d/dt beta_k(t) = sum_g p_g * b_{g,k} * Phi(z_g(t))

where Phi is the standard-normal CDF and

    z_g(t) = [-m_g - mu*t - t*Lambda_g + (1/K) sum_l a_{g,l} beta_l(t)] / sigma_g

is the standardised argument, and Lambda_g is the group imbalance.

The threshold fraction for the population limit is

    h(t) = sum_g p_g * Phi(z_g(t))
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import norm


def solve_population_limit_group_gaussian(params: dict, T: float, dt: float) -> dict:
    """
    Solve the deterministic population-limit ODE for the group-Gaussian model.

    Parameters
    ----------
    params : dict
        Model parameters with keys:
            'masses'  : list[float]  – group probability masses p_g (sum = 1)
            'means'   : list[float]  – group initial-state means m_g
            'stds'    : list[float]  – group initial-state std deviations sigma_g
            'a_g'     : array-like, shape (G, K) – receiver loadings per group
            'b_g'     : array-like, shape (G, K) – sender loadings per group
            'mu'      : float – common drift
            'r'       : float – imbalance coefficient
            'K'       : int   – number of factors
    T : float
        Time horizon.
    dt : float
        Output time-grid spacing (used for t_eval only; ODE solver uses
        adaptive step control internally).

    Returns
    -------
    dict with keys:
        't_grid'    : np.ndarray, shape (n_steps + 1,)
        'beta_path' : np.ndarray, shape (n_steps + 1, K)
        'h_path'    : np.ndarray, shape (n_steps + 1,)
        'Lambda_g'  : np.ndarray, shape (G,)
    """
    masses = np.asarray(params["masses"], dtype=float)
    means = np.asarray(params["means"], dtype=float)
    stds = np.asarray(params["stds"], dtype=float)
    a_g = np.asarray(params["a_g"], dtype=float)   # (G, K)
    b_g = np.asarray(params["b_g"], dtype=float)   # (G, K)
    mu = float(params["mu"])
    r = float(params["r"])
    K = int(params["K"])

    # Population-average loadings
    abar = masses @ a_g  # (K,)
    bbar = masses @ b_g  # (K,)

    # Group imbalance Lambda_g = (r/K) * sum_k (a_{g,k}*bbar_k - b_{g,k}*abar_k)
    Lambda_g = (r / K) * (a_g @ bbar - b_g @ abar)  # (G,)

    def _z(t: float, beta: np.ndarray) -> np.ndarray:
        """Standardised argument for each group."""
        contagion = (1.0 / K) * (a_g @ beta)              # (G,)
        return (-means - mu * t - t * Lambda_g + contagion) / stds

    def ode_rhs(t: float, beta: np.ndarray) -> np.ndarray:
        prob = norm.cdf(_z(t, beta))                       # (G,)
        return (masses[:, None] * b_g * prob[:, None]).sum(axis=0)

    n_steps = int(round(T / dt))
    t_grid = np.linspace(0.0, T, n_steps + 1)

    sol = solve_ivp(
        ode_rhs,
        (0.0, T),
        np.zeros(K),
        method="RK45",
        t_eval=t_grid,
        rtol=1e-9,
        atol=1e-11,
        dense_output=False,
    )

    beta_path = sol.y.T  # (n_steps + 1, K)

    # Compute h(t) = sum_g p_g * Phi(z_g(t))
    h_path = np.array(
        [(masses * norm.cdf(_z(t_grid[n], beta_path[n]))).sum()
         for n in range(n_steps + 1)]
    )

    return {
        "t_grid": t_grid,
        "beta_path": beta_path,
        "h_path": h_path,
        "Lambda_g": Lambda_g,
    }


def build_quantile_matched_population(params: dict, N: int) -> dict:
    """
    Build a deterministic quantile-matched finite-N sample from group-Gaussian
    parameters.

    For each group g with mass p_g, exactly round(p_g * N) institutions are
    created using the mid-point quantile rule
        x_{g,k} = m_g + sigma_g * Phi^{-1}((k - 0.5) / N_g)

    Parameters
    ----------
    params : dict
        Same keys as solve_population_limit_group_gaussian.
    N : int
        Total population size.

    Returns
    -------
    dict with keys:
        'x'         : np.ndarray, shape (N,)
        'a'         : np.ndarray, shape (N, K)
        'b'         : np.ndarray, shape (N, K)
        'group_idx' : np.ndarray, shape (N,)   – integer group labels
        'n_g'       : np.ndarray, shape (G,)   – counts per group
    """
    masses = np.asarray(params["masses"], dtype=float)
    means = np.asarray(params["means"], dtype=float)
    stds = np.asarray(params["stds"], dtype=float)
    a_g = np.asarray(params["a_g"], dtype=float)
    b_g = np.asarray(params["b_g"], dtype=float)
    G = len(masses)

    # Integer group sizes (adjust last group to hit exactly N)
    n_g = np.round(masses * N).astype(int)
    n_g[-1] = N - n_g[:-1].sum()

    x_parts, a_parts, b_parts, grp_parts = [], [], [], []
    for g in range(G):
        Ng = n_g[g]
        q = (np.arange(1, Ng + 1) - 0.5) / Ng
        x_g = means[g] + stds[g] * norm.ppf(q)
        x_parts.append(x_g)
        a_parts.append(np.tile(a_g[g], (Ng, 1)))
        b_parts.append(np.tile(b_g[g], (Ng, 1)))
        grp_parts.append(np.full(Ng, g, dtype=int))

    return {
        "x": np.concatenate(x_parts),
        "a": np.vstack(a_parts),
        "b": np.vstack(b_parts),
        "group_idx": np.concatenate(grp_parts),
        "n_g": n_g,
    }


def build_iid_population(
    params: dict, N: int, rng: np.random.Generator
) -> dict:
    """
    Build an i.i.d. sampled finite-N population from group-Gaussian parameters.

    Group membership is drawn multinomially with probabilities p_g; within
    each group the initial state is drawn from N(m_g, sigma_g^2).

    Parameters
    ----------
    params : dict
        Same keys as solve_population_limit_group_gaussian.
    N : int
        Population size.
    rng : np.random.Generator
        Random number generator (e.g. np.random.default_rng(seed)).

    Returns
    -------
    dict with keys:
        'x'         : np.ndarray, shape (N,)
        'a'         : np.ndarray, shape (N, K)
        'b'         : np.ndarray, shape (N, K)
        'group_idx' : np.ndarray, shape (N,)
    """
    masses = np.asarray(params["masses"], dtype=float)
    means = np.asarray(params["means"], dtype=float)
    stds = np.asarray(params["stds"], dtype=float)
    a_g = np.asarray(params["a_g"], dtype=float)
    b_g = np.asarray(params["b_g"], dtype=float)

    groups = rng.choice(len(masses), size=N, p=masses / masses.sum())
    x = means[groups] + stds[groups] * rng.standard_normal(N)

    return {
        "x": x,
        "a": a_g[groups],  # (N, K)
        "b": b_g[groups],  # (N, K)
        "group_idx": groups,
    }
