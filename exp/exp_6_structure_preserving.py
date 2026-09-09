"""
Experiment 6 — Structure-preserving trigonometric approximation.

Same piecewise-smooth kernel as Exp 5.  The smooth component is approximated
by its Bessel–Fourier truncation:

    W_sm^{(M)}(u,v) = 0.16 e^{-5} [I₀(5) + 2 Σ_{m=1}^M I_m(5) cos(2πm(u-v))]

Full approximating kernel:
    W^{(M)}(u,v) = B[block(u), block(v)]  +  W_sm^{(M)}(u,v)

Hard-indicator dynamics are simulated with both the exact kernel W and each
W^{(M)}, and errors are measured in kernel ∞-norm and dynamic L¹/h-fraction.

Reproduces Table 5 of the paper with M ∈ {1, 2, 4, 8, 16}.
"""

import sys
import json
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tabulate import tabulate
from scipy.special import iv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.graphon import simulate_graphon
from src.kernels.trig_family import (
    build_block_kernel,
    build_smooth_kernel_exact,
    build_smooth_kernel_bessel_truncation,
)
from src.losses import hard_indicator

# ── Constants ──────────────────────────────────────────────────────────────────
MU = -0.06
R = 0.0
T = 2.0
DT = 2e-3
GRID_M = 2000                       # spatial discretisation nodes
B = np.array([[0.38, 0.24], [0.31, 0.36]])
PARTITION = [0.0, 0.5, 1.0]
AMPLITUDE = 0.16
DECAY = 10.0

N_MODES_LIST = [1, 2, 4, 8, 16]    # Bessel truncation orders to test

# Table 5 reference targets
TABLE5_TARGETS = {
    1:  {"kernel": 7.82e-2, "state": 6.26e-3, "threshold": 3.50e-3},
    2:  {"kernel": 4.04e-2, "state": 2.74e-3, "threshold": 3.00e-3},
    4:  {"kernel": 7.13e-3, "state": 2.11e-4, "threshold": 5.00e-4},
    8:  {"kernel": 5.42e-5, "state": 8.67e-7, "threshold": 5.00e-4},
    16: {"kernel": 5.76e-11, "state": 6.15e-13, "threshold": 0.0},
}

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_grid(M: int) -> np.ndarray:
    return (np.arange(M) + 0.5) / M


def make_x0(grid: np.ndarray) -> np.ndarray:
    return np.where(grid < 0.5,
                    -0.18 + 1.95 * grid,
                    0.82 + 1.75 * (grid - 0.5))


def build_full_kernel(grid: np.ndarray) -> np.ndarray:
    return (build_block_kernel(grid, B, PARTITION)
            + build_smooth_kernel_exact(grid, AMPLITUDE, DECAY))


def bessel_coefficients(n_modes: int) -> dict:
    """
    Compute Fourier–Bessel coefficients for the smooth kernel.

        c_0 = amplitude * e^{-α} * I_0(α)
        c_m = amplitude * e^{-α} * 2 I_m(α),  m = 1, …, n_modes

    where α = decay / 2 = 5.
    """
    alpha = DECAY / 2.0
    factor = AMPLITUDE * np.exp(-alpha)
    coeffs = {0: factor * float(iv(0, alpha))}
    for m in range(1, n_modes + 1):
        coeffs[m] = factor * 2.0 * float(iv(m, alpha))
    return coeffs


# ── Main experiment ─────────────────────────────────────────────────────────────

def run_experiment() -> dict:
    grid = make_grid(GRID_M)
    x0 = make_x0(grid)

    print(f"\n{'='*70}")
    print(f"Experiment 6 — Structure-preserving Bessel truncation  (M={GRID_M})")
    print(f"{'='*70}")

    # ── Reference: exact smooth component ──────────────────────────────────────
    W_smooth_exact = build_smooth_kernel_exact(grid, AMPLITUDE, DECAY)
    W_block = build_block_kernel(grid, B, PARTITION)
    W_full = W_block + W_smooth_exact

    t0 = time.time()
    res_full = simulate_graphon(W_full, x0, MU, R, DT, T, hard_indicator)
    X_full = res_full["X_path"]
    h_full = res_full["h_path"]
    print(f"Reference simulated in {time.time()-t0:.2f}s | "
          f"terminal h = {h_full[-1]:.4f}")

    records = []
    rows_table = []

    for n_modes in N_MODES_LIST:
        t0 = time.time()

        # Build M-mode Bessel approximation of smooth part
        W_sm_M = build_smooth_kernel_bessel_truncation(
            grid, M=n_modes, amplitude=AMPLITUDE, decay=DECAY
        )
        W_M = W_block + W_sm_M

        # Kernel error: smooth approximation error only (block parts cancel)
        ker_err = float(np.max(np.abs(W_sm_M - W_smooth_exact)))

        # Simulate with W_M
        res_M = simulate_graphon(W_M, x0, MU, R, DT, T, hard_indicator)
        X_M = res_M["X_path"]
        h_M = res_M["h_path"]
        elapsed = time.time() - t0

        # Dynamic errors
        state_err = float(np.max(np.mean(np.abs(X_M - X_full), axis=1)))
        thresh_err = float(np.max(np.abs(h_M - h_full)))
        term_diff = float(abs(h_M[-1] - h_full[-1]))

        del W_sm_M, W_M, res_M, X_M     # free memory

        tgt = TABLE5_TARGETS[n_modes]
        rec = {
            "n_modes": n_modes,
            "kernel_err_inf": ker_err,
            "sup_L1_state": state_err,
            "sup_h_error": thresh_err,
            "terminal_h_diff": term_diff,
        }
        records.append(rec)

        row = [
            n_modes,
            f"{ker_err:.3e}  (tgt {tgt['kernel']:.2e})",
            f"{state_err:.3e}  (tgt {tgt['state']:.2e})",
            f"{thresh_err:.3e}  (tgt {tgt['threshold']:.2e})",
        ]
        rows_table.append(row)
        print(f"  M={n_modes:2d}  ker={ker_err:.3e}  state={state_err:.3e}  "
              f"thresh={thresh_err:.3e}  [{elapsed:.2f}s]")

    print("\n" + tabulate(rows_table,
          headers=["M (modes)", "kernel ∞-err", "sup L1 state", "sup |h|"],
          tablefmt="github"))

    return {
        "records": records,
        "h_full_terminal": float(h_full[-1]),
        "h_full": h_full,
        "t_grid": res_full["t_grid"],
    }


def make_plots(result: dict, out_path: Path) -> None:
    records = result["records"]
    Ms = [r["n_modes"] for r in records]
    ker_errs = [r["kernel_err_inf"] for r in records]
    state_errs = [r["sup_L1_state"] for r in records]
    thresh_errs = [r["sup_h_error"] for r in records]

    # Replace exact zeros with a small floor for log-log plot
    floor = 1e-16
    ker_plot   = [max(e, floor) for e in ker_errs]
    state_plot = [max(e, floor) for e in state_errs]
    thresh_plot= [max(e, floor) for e in thresh_errs]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ax = axes[0]
    ax.loglog(Ms, ker_plot, "o-", label=r"$\|W^{(M)} - W\|_\infty$")
    ax.set_xlabel("Number of Bessel modes M")
    ax.set_ylabel("Kernel ∞-error")
    ax.set_title("Bessel truncation: kernel error")
    ax.legend()
    ax.grid(True, which="both", ls="--", alpha=0.4)

    ax = axes[1]
    ax.loglog(Ms, state_plot,  "o-", label=r"$\sup_n\|X^M - X_{\rm ref}\|_{L^1}$")
    ax.loglog(Ms, thresh_plot, "s-", label=r"$\sup_n|h^M - h_{\rm ref}|$")
    ax.set_xlabel("Number of Bessel modes M")
    ax.set_ylabel("Error")
    ax.set_title("Bessel truncation: dynamics error")
    ax.legend()
    ax.grid(True, which="both", ls="--", alpha=0.4)

    fig.suptitle("Exp 6 — Structure-preserving trigonometric approximation",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {out_path}")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    result = run_experiment()

    json_path = RESULTS_DIR / "exp_6_results.json"
    with open(json_path, "w") as fh:
        json.dump(
            {
                "settings": {
                    "grid_M": GRID_M, "T": T, "dt": DT, "mu": MU,
                    "amplitude": AMPLITUDE, "decay": DECAY,
                    "B": B.tolist(), "n_modes_list": N_MODES_LIST,
                },
                "table5_targets": TABLE5_TARGETS,
                "h_full_terminal": result["h_full_terminal"],
                "truncation_results": result["records"],
            },
            fh,
            indent=2,
        )
    print(f"\nResults saved to {json_path}")

    make_plots(result, RESULTS_DIR / "exp_6_plot.png")


if __name__ == "__main__":
    main()
