"""Experiment 7 – Osgood boundary scalar ODE study.

Demonstrates the role of the Osgood uniqueness condition in selecting which
solution of the hard ODE dot beta = F(beta), beta(0)=0 is recovered in the
limit of positive- (and negative-) side ramp regularizations.

Three right-hand sides are studied:
  • F_linear(a) = a          – Osgood satisfied; unique solution beta = 0.
  • F_log(a) = a*log(e/a)   – Osgood satisfied; unique solution beta = 0.
  • F_sqrt(a) = sqrt(a)      – Osgood FAILS; positive ramp selects beta=(t/2)^2.

Results are saved to results/exp_7_results.json and results/exp_7_plot.png.
"""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments.osgood import (
    F_linear, F_log, F_sqrt,
    G_eps_positive_linear, G_eps_positive_log,
    G_eps_positive_sqrt, G_eps_negative_sqrt,
    solve_hard_ode, solve_regularized_ode,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
T_SPAN = (0.0, 1.0)
N_EVAL = 2001
t_eval = np.linspace(T_SPAN[0], T_SPAN[1], N_EVAL)

EPS_EXPONENTS = list(range(4, 13))          # k = 4 ..  12
eps_grid = np.array([2.0 ** (-k) for k in EPS_EXPONENTS])
N_SLOPE_FIT = 4                              # use smallest four eps for slope

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def log_log_slope(eps_vals: np.ndarray, errors: np.ndarray, n_fit: int = 4) -> float:
    """Fit log-log slope using *n_fit* smallest eps values.

    Returns np.nan if any error is zero (perfect convergence).
    """
    errs = np.array(errors[-n_fit:])
    if np.any(errs <= 0.0):
        return float("nan")
    x = np.log(eps_vals[-n_fit:])
    y = np.log(errs)
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


# ---------------------------------------------------------------------------
# Linear case
# ---------------------------------------------------------------------------

def run_linear():
    """F_linear: hard solution beta=0; positive ramp -> (eps/2)*(e^t - 1)."""
    beta_limit = np.zeros_like(t_eval)      # unique hard solution

    errors = []
    beta_eps_list = []
    for eps in eps_grid:
        beta_eps = solve_regularized_ode(G_eps_positive_linear, eps, t_eval)
        # Exact formula for linear case: (eps/2)*(e^t - 1)
        beta_exact = (eps / 2.0) * (np.exp(t_eval) - 1.0)
        exact_error = float(np.max(np.abs(beta_eps - beta_exact)))
        err = float(np.max(np.abs(beta_eps - beta_limit)))
        errors.append(err)
        beta_eps_list.append(beta_eps)

    slope = log_log_slope(eps_grid, np.array(errors), N_SLOPE_FIT)

    # Validation: at smallest eps, check against exact formula
    eps_small = eps_grid[-1]
    beta_eps_small = beta_eps_list[-1]
    beta_exact_small = (eps_small / 2.0) * (np.exp(t_eval) - 1.0)
    validation_error = float(np.max(np.abs(beta_eps_small - beta_exact_small)))

    # Monotonicity check: beta_{eps/2} <= beta_eps
    monotone = all(
        float(np.max(beta_eps_list[i + 1] - beta_eps_list[i])) <= 1e-14
        for i in range(len(beta_eps_list) - 1)
    )

    return {
        "errors": errors,
        "slope": slope,
        "validation_error": validation_error,
        "monotone": monotone,
        "beta_eps_list": beta_eps_list,
        "beta_limit": beta_limit,
    }


# ---------------------------------------------------------------------------
# Log case
# ---------------------------------------------------------------------------

def run_log():
    """F_log: Osgood condition satisfied; hard and regularized select beta=0."""
    beta_limit = np.zeros_like(t_eval)      # unique hard solution

    errors = []
    beta_eps_list = []
    for eps in eps_grid:
        beta_eps = solve_regularized_ode(G_eps_positive_log, eps, t_eval)
        err = float(np.max(np.abs(beta_eps - beta_limit)))
        errors.append(err)
        beta_eps_list.append(beta_eps)

    slope = log_log_slope(eps_grid, np.array(errors), N_SLOPE_FIT)

    # Monotonicity check
    monotone = all(
        float(np.max(beta_eps_list[i + 1] - beta_eps_list[i])) <= 1e-14
        for i in range(len(beta_eps_list) - 1)
    )

    return {
        "errors": errors,
        "slope": slope,
        "monotone": monotone,
        "beta_eps_list": beta_eps_list,
        "beta_limit": beta_limit,
    }


# ---------------------------------------------------------------------------
# Sqrt case – positive and negative ramp
# ---------------------------------------------------------------------------

def run_sqrt():
    """F_sqrt: Osgood condition fails; positive ramp selects (t/2)^2.

    Negative ramp selects the zero solution.
    """
    # Positive ramp selects the greatest solution beta = (t/2)^2.
    beta_limit_pos = (t_eval / 2.0) ** 2

    # Negative ramp selects the smallest (trivial) solution beta = 0.
    beta_limit_neg = np.zeros_like(t_eval)

    errors_pos = []
    errors_neg = []
    beta_pos_list = []
    beta_neg_list = []

    for eps in eps_grid:
        beta_pos = solve_regularized_ode(G_eps_positive_sqrt, eps, t_eval)
        beta_neg = solve_regularized_ode(G_eps_negative_sqrt, eps, t_eval)

        err_pos = float(np.max(np.abs(beta_pos - beta_limit_pos)))
        err_neg = float(np.max(np.abs(beta_neg - beta_limit_neg)))

        errors_pos.append(err_pos)
        errors_neg.append(err_neg)
        beta_pos_list.append(beta_pos)
        beta_neg_list.append(beta_neg)

    slope_pos = log_log_slope(eps_grid, np.array(errors_pos), N_SLOPE_FIT)
    slope_neg = log_log_slope(eps_grid, np.array(errors_neg), N_SLOPE_FIT)

    # Monotonicity of positive ramp (beta_{eps/2} <= beta_eps)
    monotone_pos = all(
        float(np.max(beta_pos_list[i + 1] - beta_pos_list[i])) <= 1e-12
        for i in range(len(beta_pos_list) - 1)
    )

    # Negative side always selects smaller solution than positive side.
    neg_lower = all(
        float(np.max(beta_neg_list[i] - beta_pos_list[i])) <= 1e-10
        for i in range(len(beta_pos_list))
    )

    return {
        "errors_pos": errors_pos,
        "errors_neg": errors_neg,
        "slope_pos": slope_pos,
        "slope_neg": slope_neg,
        "monotone_pos": monotone_pos,
        "neg_lower_than_pos": neg_lower,
        "beta_pos_list": beta_pos_list,
        "beta_neg_list": beta_neg_list,
        "beta_limit_pos": beta_limit_pos,
        "beta_limit_neg": beta_limit_neg,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Experiment 7 – Osgood boundary scalar ODE")
    print("=" * 60)

    lin = run_linear()
    log = run_log()
    sqt = run_sqrt()

    # ------------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------------
    print("\n--- Linear case ---")
    print(f"  Log-log slope:           {lin['slope']:.4f}  (expected ≈ 1.0000)")
    print(f"  ODE validation error:    {lin['validation_error']:.2e}  (expected ≈ 3.5e-17)")
    print(f"  Monotonicity satisfied:  {lin['monotone']}")

    print("\n--- Log case ---")
    print(f"  Log-log slope:           {log['slope']:.4f}  (expected ≈ 0.3650)")
    print(f"  Monotonicity satisfied:  {log['monotone']}")

    print("\n--- Sqrt case (positive ramp) ---")
    print(f"  Log-log slope:           {sqt['slope_pos']:.4f}  (expected ≈ 0.4997)")
    print(f"  Monotonicity satisfied:  {sqt['monotone_pos']}")
    print(f"  Negative ramp < pos ramp: {sqt['neg_lower_than_pos']}")
    neg_slope_str = "exact (errors = 0)" if np.isnan(sqt["slope_neg"]) else f"{sqt['slope_neg']:.4f}"
    print(f"  Negative ramp slope:     {neg_slope_str}")

    # ------------------------------------------------------------------
    # Save results JSON
    # ------------------------------------------------------------------
    output = {
        "eps_exponents": EPS_EXPONENTS,
        "eps_grid": eps_grid.tolist(),
        "linear": {
            "errors": lin["errors"],
            "slope": lin["slope"],
            "validation_error": lin["validation_error"],
            "monotone": lin["monotone"],
        },
        "log": {
            "errors": log["errors"],
            "slope": log["slope"],
            "monotone": log["monotone"],
        },
        "sqrt_positive_ramp": {
            "errors": sqt["errors_pos"],
            "slope": sqt["slope_pos"],
            "monotone": sqt["monotone_pos"],
        },
        "sqrt_negative_ramp": {
            "errors": sqt["errors_neg"],
            "slope": None if np.isnan(sqt["slope_neg"]) else sqt["slope_neg"],
            "slope_note": "errors are exactly zero (perfect convergence)" if np.isnan(sqt["slope_neg"]) else "",
            "neg_lower_than_pos": sqt["neg_lower_than_pos"],
        },
    }
    json_path = RESULTS_DIR / "exp_7_results.json"
    with open(json_path, "w") as fh:
        json.dump(output, fh, indent=2)
    print(f"\nResults saved to {json_path}")

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Experiment 7 – Osgood boundary ODE regularization", fontsize=13)

    # Panel (0,0): log-log error vs eps
    ax = axes[0, 0]
    ax.loglog(eps_grid, lin["errors"], "o-", label=f"Linear (slope {lin['slope']:.3f})")
    ax.loglog(eps_grid, log["errors"], "s-", label=f"Log (slope {log['slope']:.3f})")
    ax.loglog(eps_grid, sqt["errors_pos"], "^-", label=f"Sqrt pos (slope {sqt['slope_pos']:.3f})")
    ax.loglog(eps_grid, sqt["errors_neg"], "v--", label=f"Sqrt neg (slope {sqt['slope_neg']:.3f})")
    ax.set_xlabel("ε")
    ax.set_ylabel(r"$\sup_t|\beta_\varepsilon(t) - \beta_{\rm limit}(t)|$")
    ax.set_title("Log-log error vs. ε")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", ls=":", alpha=0.5)

    # Panel (0,1): beta_eps trajectories for linear (several eps)
    ax = axes[0, 1]
    show_idx = [0, 2, 4, 8]
    for idx in show_idx:
        eps = eps_grid[idx]
        ax.plot(t_eval, lin["beta_eps_list"][idx], label=f"ε=2^-{EPS_EXPONENTS[idx]}")
    ax.plot(t_eval, lin["beta_limit"], "k--", lw=2, label="limit β=0")
    ax.set_xlabel("t")
    ax.set_ylabel("β(t)")
    ax.set_title("Linear: regularized trajectories")
    ax.legend(fontsize=8)
    ax.grid(True, ls=":", alpha=0.5)

    # Panel (1,0): sqrt positive ramp trajectories
    ax = axes[1, 0]
    for idx in show_idx:
        eps = eps_grid[idx]
        ax.plot(t_eval, sqt["beta_pos_list"][idx], label=f"ε=2^-{EPS_EXPONENTS[idx]}")
    ax.plot(t_eval, sqt["beta_limit_pos"], "k--", lw=2, label="limit (t/2)²")
    ax.set_xlabel("t")
    ax.set_ylabel("β(t)")
    ax.set_title("Sqrt: positive-ramp trajectories")
    ax.legend(fontsize=8)
    ax.grid(True, ls=":", alpha=0.5)

    # Panel (1,1): sqrt negative ramp trajectories
    ax = axes[1, 1]
    for idx in show_idx:
        eps = eps_grid[idx]
        ax.plot(t_eval, sqt["beta_neg_list"][idx], label=f"ε=2^-{EPS_EXPONENTS[idx]}")
    ax.plot(t_eval, sqt["beta_limit_neg"], "k--", lw=2, label="limit β=0")
    ax.set_xlabel("t")
    ax.set_ylabel("β(t)")
    ax.set_title("Sqrt: negative-ramp trajectories")
    ax.legend(fontsize=8)
    ax.grid(True, ls=":", alpha=0.5)

    plt.tight_layout()
    plot_path = RESULTS_DIR / "exp_7_plot.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {plot_path}")
    print("Done.")


if __name__ == "__main__":
    main()
