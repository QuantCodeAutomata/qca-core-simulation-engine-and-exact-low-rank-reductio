"""
Experiment 2 – Population convergence study.

Demonstrates that the finite-N threshold fraction h^N(t) converges to the
deterministic population limit h(t) as N -> infinity.

Two sampling schemes are compared:
  - Deterministic quantile matching  (single run per N, no randomness)
  - i.i.d. sampling                  (50 independent replications per N)

Convergence rates are estimated by fitting log-log regressions of the
supremum-in-time error against N.

Setup (partial reproduction – original stylized parameters not published)
-----
G = 2 groups, K = 1 factor, hard_indicator loss.
Group params designed to yield h(T) ≈ 0.222 (analogous to Table 3 example 1):
  masses  = [0.5, 0.5]
  means   = [0.35, 0.25]
  stds    = [0.12, 0.10]
  a_g     = [[0.25], [0.20]]   (receiver loadings)
  b_g     = [[0.15], [0.225]]  (sender loadings)
  mu      = -0.10,  r = 0,  T = 2.0,  dt = 5e-4

Outputs
-------
results/exp_2_convergence_table.json
results/exp_2_convergence_plot.png
"""

import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.losses import hard_indicator
from src.metrics import sup_threshold_error, threshold_fraction_path
from src.models.low_rank import simulate_reduced
from src.models.population import (
    build_iid_population,
    build_quantile_matched_population,
    solve_population_limit_group_gaussian,
)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
PARAMS = {
    "masses": [0.5, 0.5],
    "means":  [0.35, 0.25],    # yields h(T)≈0.222 (analogous to Table 3 ex. 1)
    "stds":   [0.12, 0.10],
    "a_g":    [[0.25], [0.20]],  # a_{g,1}: receiver strength per group
    "b_g":    [[0.15], [0.225]], # b_{g,1}: sender strength per group
    "mu":     -0.10,
    "r":      0.0,
    "K":      1,
}
T = 2.0
DT = 5e-4
N_VALUES = [100, 200, 400, 800, 1600, 3200]
N_IID_REPS = 50   # reduced from 200 for runtime; paper uses 200
IID_SEED = 0

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def simulate_population_h(pop: dict, mu: float, r: float) -> np.ndarray:
    """Run the reduced solver for a finite population and return h^N(t)."""
    x, a, b = pop["x"], pop["a"], pop["b"]
    N = len(x)
    K = a.shape[1]
    n_steps = int(round(T / DT))
    t_vals = np.arange(n_steps + 1) * DT

    # Precompute reduced solver quantities
    abar = a.mean(axis=0)  # (K,)
    bbar = b.mean(axis=0)  # (K,)
    Lambda = (mu / 1.0) * 0  # r=0
    beta = np.zeros(K)
    h_path = np.empty(n_steps + 1)

    for n in range(n_steps + 1):
        tn = t_vals[n]
        X_n = x + mu * tn - (a @ beta) / K   # r=0 so Lambda=0
        h_path[n] = np.mean(X_n <= 0.0)
        if n < n_steps:
            m_k = b.T @ hard_indicator(X_n) / N
            beta = beta + DT * m_k

    return h_path


def fit_log_log(N_vals, errors):
    """Fit slope in log-log space:  log(error) = slope * log(N) + intercept."""
    log_N = np.log(N_vals)
    log_e = np.log(errors)
    slope, intercept = np.polyfit(log_N, log_e, 1)
    return float(slope), float(intercept)


def main():
    print("Experiment 2 – Population convergence study")
    print(f"  N values : {N_VALUES}")
    print(f"  IID reps : {N_IID_REPS}")

    t0 = time.time()

    # ------------------------------------------------------------------
    # Population limit (ODE)
    # ------------------------------------------------------------------
    print("\nSolving population-limit ODE …", end=" ", flush=True)
    pop_limit = solve_population_limit_group_gaussian(PARAMS, T, DT)
    h_lim = pop_limit["h_path"]
    t_grid = pop_limit["t_grid"]
    print(f"done  (h(T) = {h_lim[-1]:.4f})")

    # ------------------------------------------------------------------
    # Quantile-matched (deterministic)
    # ------------------------------------------------------------------
    print("\nQuantile-matched errors:")
    qm_errors = []
    qm_h_paths = {}  # cached for plotting
    for N in N_VALUES:
        pop = build_quantile_matched_population(PARAMS, N)
        h_N = simulate_population_h(pop, PARAMS["mu"], PARAMS["r"])
        qm_h_paths[N] = h_N
        err = sup_threshold_error(h_N, h_lim)
        qm_errors.append(err)
        print(f"  N={N:5d}  sup|h^N - h| = {err:.6f}")

    slope_qm, intercept_qm = fit_log_log(N_VALUES, qm_errors)
    print(f"  Log-log slope (QM): {slope_qm:.3f}   (theory: ~ -1)")

    # ------------------------------------------------------------------
    # IID sampling
    # ------------------------------------------------------------------
    print("\nIID sampling errors (mean over replications):")
    iid_mean_errors = []
    iid_std_errors = []
    iid_all_errors = {}   # cached for plotting

    for N in N_VALUES:
        rng = np.random.default_rng(IID_SEED)
        rep_errors = []
        for _ in range(N_IID_REPS):
            pop = build_iid_population(PARAMS, N, rng)
            h_N = simulate_population_h(pop, PARAMS["mu"], PARAMS["r"])
            rep_errors.append(sup_threshold_error(h_N, h_lim))
        iid_all_errors[N] = rep_errors
        mean_err = float(np.mean(rep_errors))
        std_err = float(np.std(rep_errors))
        iid_mean_errors.append(mean_err)
        iid_std_errors.append(std_err)
        print(f"  N={N:5d}  mean={mean_err:.6f}  std={std_err:.6f}")

    slope_iid, intercept_iid = fit_log_log(N_VALUES, iid_mean_errors)
    print(f"  Log-log slope (IID mean): {slope_iid:.3f}   (theory: ~ -0.5)")

    elapsed = time.time() - t0
    print(f"\nElapsed: {elapsed:.1f} s")

    # ------------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Experiment 2 – Population Convergence", fontsize=13, fontweight="bold")

    # Panel 1: population-limit h(t) (use cached paths)
    ax = axes[0]
    ax.plot(t_grid, h_lim, "k-", lw=2, label="Population limit h(t)")
    for N in [N_VALUES[0], N_VALUES[-1]]:
        ax.plot(t_grid, qm_h_paths[N], "--", lw=1, label=f"QM N={N}")
    ax.set_xlabel("t")
    ax.set_ylabel("h(t)")
    ax.set_title("Threshold fraction paths")
    ax.legend(fontsize=8)

    # Panel 2: log-log convergence
    ax = axes[1]
    N_arr = np.array(N_VALUES)
    ax.loglog(N_arr, qm_errors, "o-", label=f"Quantile-matched  slope={slope_qm:.2f}",
              color="steelblue")
    ax.loglog(N_arr, iid_mean_errors, "s-",
              label=f"IID (mean)  slope={slope_iid:.2f}", color="darkorange")
    ax.fill_between(
        N_arr,
        np.array(iid_mean_errors) - np.array(iid_std_errors),
        np.array(iid_mean_errors) + np.array(iid_std_errors),
        alpha=0.25, color="darkorange",
    )
    # Reference lines
    ref_x = np.array([N_VALUES[0], N_VALUES[-1]], dtype=float)
    c_half = iid_mean_errors[0] * (N_VALUES[0] ** 0.5)
    ax.loglog(ref_x, c_half / ref_x ** 0.5, "k--", lw=1, label="N^{-1/2} ref")
    c_one = qm_errors[0] * N_VALUES[0]
    ax.loglog(ref_x, c_one / ref_x, "k:", lw=1, label="N^{-1} ref")
    ax.set_xlabel("N")
    ax.set_ylabel("sup |h^N - h|")
    ax.set_title("Convergence rate (log-log)")
    ax.legend(fontsize=7)

    # Panel 3: IID error distribution for selected N (use cached errors)
    ax = axes[2]
    for N in [N_VALUES[0], N_VALUES[2], N_VALUES[-1]]:
        ax.hist(iid_all_errors[N], bins=20, alpha=0.6, label=f"N={N}", density=True)
    ax.set_xlabel("sup |h^N - h|")
    ax.set_ylabel("Density")
    ax.set_title("Error distribution (IID)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp_2_convergence_plot.png")
    plt.savefig(fig_path, dpi=120)
    plt.close(fig)
    print(f"Figure saved: {fig_path}")

    # ------------------------------------------------------------------
    # JSON output
    # ------------------------------------------------------------------
    table = {
        "experiment": "exp_2_convergence",
        "parameters": {**PARAMS, "T": T, "dt": DT, "n_iid_reps": N_IID_REPS},
        "h_limit_terminal": float(h_lim[-1]),
        "log_log_slope_qm": slope_qm,
        "log_log_slope_iid_mean": slope_iid,
        "N_values": N_VALUES,
        "qm_errors": qm_errors,
        "iid_mean_errors": iid_mean_errors,
        "iid_std_errors": iid_std_errors,
    }
    json_path = os.path.join(RESULTS_DIR, "exp_2_convergence_table.json")
    with open(json_path, "w") as f:
        json.dump(table, f, indent=2)
    print(f"Results saved: {json_path}")


if __name__ == "__main__":
    main()
