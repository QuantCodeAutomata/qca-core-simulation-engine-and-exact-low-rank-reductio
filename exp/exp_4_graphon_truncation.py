"""
Experiment 4 — Graphon truncation accuracy.

Tests how many spectral modes K are needed to accurately approximate the
reference (30-mode) graphon dynamics.  The kernel is:

    W(u,v) = Σ_{m=1}^{30} σ_m cos(2π m (u-v)),    σ_m = 0.35 m^{-1.8}

Loss: positive-side ramp with eps = 0.02.
Settings: mu=-0.006, r=0, T=2, dt=2e-3, M=2000 midpoint grid.
"""

import sys
import os
import json
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.graphon import build_kernel_from_modes, simulate_graphon
from src.losses import positive_ramp

# ── Constants ──────────────────────────────────────────────────────────────────
MU = -0.006
R = 0.0
T = 2.0
DT = 2e-3
M_GRID = 2000
N_MODES_REF = 30
EPS = 0.02
K_LIST = [1, 2, 4, 6, 8, 12, 16, 24]
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_grid(M: int) -> np.ndarray:
    """Midpoint grid: u_j = (j + 0.5) / M, j = 0, …, M-1."""
    return (np.arange(M) + 0.5) / M


def make_sigma(n_modes: int) -> np.ndarray:
    """σ_m = 0.35 * m^{-1.8}, m = 1, …, n_modes."""
    m = np.arange(1, n_modes + 1)
    return 0.35 * m ** (-1.8)


def make_x0(grid: np.ndarray) -> np.ndarray:
    """Initial profile x_0(u) = 0.13 + 0.08 sin(2πu) − 0.04 cos(6πu)."""
    return (0.13
            + 0.08 * np.sin(2.0 * np.pi * grid)
            - 0.04 * np.cos(6.0 * np.pi * grid))


def kernel_errors(W_K: np.ndarray, W_ref: np.ndarray) -> dict:
    """Compute L1, L∞ and relative-Frobenius kernel errors."""
    diff = np.abs(W_K - W_ref)
    M = W_ref.shape[0]
    l1 = diff.mean()                                          # (1/M²) Σ|·|
    linf = diff.max()
    frob_ref = np.linalg.norm(W_ref, "fro")
    rel_frob = np.linalg.norm(W_K - W_ref, "fro") / frob_ref
    return {"L1_kernel": float(l1), "Linf_kernel": float(linf),
            "relFrob_kernel": float(rel_frob)}


def dynamic_errors(
    X_K: np.ndarray, h_K: np.ndarray,
    X_ref: np.ndarray, h_ref: np.ndarray,
) -> dict:
    """sup_n L1 state error and sup_n |h^K - h_ref|."""
    sup_l1 = float(np.max(np.mean(np.abs(X_K - X_ref), axis=1)))
    sup_h = float(np.max(np.abs(h_K - h_ref)))
    return {"sup_L1_state": sup_l1, "sup_h_error": sup_h}


# ── Main experiment ─────────────────────────────────────────────────────────────

def run_main_table(M: int = M_GRID) -> dict:
    grid = make_grid(M)
    sigma_all = make_sigma(N_MODES_REF)
    x0 = make_x0(grid)
    loss_fn = lambda x: positive_ramp(x, EPS)

    print(f"\n{'='*70}")
    print(f"Experiment 4 — Graphon truncation  (M={M}, T={T}, dt={DT})")
    print(f"{'='*70}")

    # Build reference kernel and simulate
    t0 = time.time()
    W_ref = build_kernel_from_modes(grid, sigma_all)
    res_ref = simulate_graphon(W_ref, x0, MU, R, DT, T, loss_fn)
    X_ref = res_ref["X_path"]
    h_ref = res_ref["h_path"]
    frob_ref = np.linalg.norm(W_ref, "fro")
    print(f"Reference (K=30) simulated in {time.time()-t0:.2f}s | "
          f"terminal h = {h_ref[-1]:.4f}")

    rows = []
    records = []

    for K in K_LIST:
        t0 = time.time()
        W_K = build_kernel_from_modes(grid, sigma_all[:K])
        res_K = simulate_graphon(W_K, x0, MU, R, DT, T, loss_fn)
        X_K = res_K["X_path"]
        h_K = res_K["h_path"]
        elapsed = time.time() - t0

        kerr = kernel_errors(W_K, W_ref)
        derr = dynamic_errors(X_K, h_K, X_ref, h_ref)
        del W_K, res_K, X_K       # free memory

        row = (K,
               kerr["L1_kernel"], kerr["Linf_kernel"], kerr["relFrob_kernel"],
               derr["sup_L1_state"], derr["sup_h_error"],
               h_K[-1] if False else h_ref[-1])  # terminal h (ref value shown)
        # Recompute terminal h from the derr dict (we deleted h_K)
        row = (K,
               kerr["L1_kernel"], kerr["Linf_kernel"], kerr["relFrob_kernel"],
               derr["sup_L1_state"], derr["sup_h_error"])
        rows.append(row)
        records.append({"K": K, **kerr, **derr})
        print(f"  K={K:2d} done in {elapsed:.2f}s | "
              f"Linf_ker={kerr['Linf_kernel']:.3e} | "
              f"supL1={derr['sup_L1_state']:.3e}")

    headers = ["K", "L1 kernel", "Linf kernel", "rel Frob",
               "sup L1 state", "sup |h|"]
    print("\n" + tabulate(rows, headers=headers, floatfmt=".3e",
                          tablefmt="github"))
    return {"records": records, "W_ref_frob": float(frob_ref),
            "h_ref_terminal": float(h_ref[-1]),
            "X_ref": X_ref, "h_ref": h_ref, "t_grid": res_ref["t_grid"]}


def run_grid_sensitivity() -> list:
    """Re-run K=4 truncation and reference at M=1200 and M=2400."""
    print(f"\n{'─'*70}")
    print("Grid sensitivity: M ∈ {1200, 2000, 2400}, K=4 vs K=30")
    print(f"{'─'*70}")
    K_SENS = 4
    sens_rows = []
    for M in [1200, 2000, 2400]:
        grid = make_grid(M)
        sigma_all = make_sigma(N_MODES_REF)
        x0 = make_x0(grid)
        loss_fn = lambda x: positive_ramp(x, EPS)

        W_ref = build_kernel_from_modes(grid, sigma_all)
        res_ref = simulate_graphon(W_ref, x0, MU, R, DT, T, loss_fn)
        h_ref_term = float(res_ref["h_path"][-1])
        del W_ref, res_ref

        W_K = build_kernel_from_modes(grid, sigma_all[:K_SENS])
        res_K = simulate_graphon(W_K, x0, MU, R, DT, T, loss_fn)
        h_K_term = float(res_K["h_path"][-1])
        del W_K, res_K

        diff = abs(h_ref_term - h_K_term)
        sens_rows.append({"M": M, "h_ref_terminal": h_ref_term,
                           "h_K4_terminal": h_K_term, "diff": diff})
        print(f"  M={M:4d} | h_ref={h_ref_term:.4f} | "
              f"h_K4={h_K_term:.4f} | diff={diff:.4e}")
    return sens_rows


def make_plots(result: dict, out_path: Path) -> None:
    records = result["records"]
    Ks = [r["K"] for r in records]
    L1_ker = [r["L1_kernel"] for r in records]
    Linf_ker = [r["Linf_kernel"] for r in records]
    relFrob = [r["relFrob_kernel"] for r in records]
    sup_L1 = [r["sup_L1_state"] for r in records]
    sup_h = [r["sup_h_error"] for r in records]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ax = axes[0]
    ax.semilogy(Ks, L1_ker, "o-", label=r"$L^1$ kernel")
    ax.semilogy(Ks, Linf_ker, "s-", label=r"$L^\infty$ kernel")
    ax.semilogy(Ks, relFrob, "^-", label="rel. Frobenius")
    ax.set_xlabel("Truncation rank K")
    ax.set_ylabel("Error")
    ax.set_title("Kernel approximation error vs K")
    ax.legend()
    ax.grid(True, which="both", ls="--", alpha=0.4)

    ax = axes[1]
    ax.semilogy(Ks, sup_L1, "o-", label=r"$\sup_n \|X^K - X_{\rm ref}\|_{L^1}$")
    ax.semilogy(Ks, sup_h, "s-", label=r"$\sup_n |h^K - h_{\rm ref}|$")
    ax.set_xlabel("Truncation rank K")
    ax.set_ylabel("Error")
    ax.set_title("Dynamics error vs K")
    ax.legend()
    ax.grid(True, which="both", ls="--", alpha=0.4)

    fig.suptitle("Exp 4 — Graphon spectral truncation accuracy", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {out_path}")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    result = run_main_table(M=M_GRID)
    sens = run_grid_sensitivity()

    # Save JSON
    json_path = RESULTS_DIR / "exp_4_results.json"
    output = {
        "settings": {
            "M": M_GRID, "T": T, "dt": DT, "mu": MU, "eps": EPS,
            "n_modes_ref": N_MODES_REF, "K_list": K_LIST,
        },
        "h_ref_terminal": result["h_ref_terminal"],
        "W_ref_frob": result["W_ref_frob"],
        "truncation_results": result["records"],
        "grid_sensitivity": sens,
    }
    with open(json_path, "w") as fh:
        json.dump(output, fh, indent=2)
    print(f"\nResults saved to {json_path}")

    # Save plot
    make_plots(result, RESULTS_DIR / "exp_4_plot.png")


if __name__ == "__main__":
    main()
