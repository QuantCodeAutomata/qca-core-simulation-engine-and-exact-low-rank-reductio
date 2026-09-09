"""
Experiment 5 — Hard indicator vs smoothed-ramp graphon dynamics.

Piecewise-smooth block+smooth kernel on [0,1]²:
    W(u,v) = B[block(u), block(v)]  +  0.16 exp(-10 sin²(π(u-v)))

Block matrix:  B = [[0.38, 0.24], [0.31, 0.36]]
Initial profile:
    x_0(u) = -0.18 + 1.95 u         for u ∈ [0, 0.5)
    x_0(u) =  0.82 + 1.75 (u-0.5)  for u ∈ [0.5, 1]

Settings: mu=-0.06, r=0, T=2, dt=2e-3, M=2000.

Compares hard-indicator dynamics against positive-ramp approximations with
eps ∈ {0.04, 0.02, 0.01}, reproducing Table 4 of the paper.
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.graphon import simulate_graphon
from src.kernels.trig_family import build_block_kernel, build_smooth_kernel_exact
from src.losses import hard_indicator, positive_ramp

# ── Constants ──────────────────────────────────────────────────────────────────
MU = -0.06
R = 0.0
T = 2.0
DT = 2e-3
M_GRID = 2000
B = np.array([[0.38, 0.24], [0.31, 0.36]])
PARTITION = [0.0, 0.5, 1.0]
EPS_LIST = [0.04, 0.02, 0.01]

# Table 4 reference targets
TABLE4_TARGETS = {
    "hard": {"terminal_h": 0.2195},
    0.04:   {"terminal_h": 0.2255, "sup_L1_state": 9.40e-3, "sup_h": 6.00e-3},
    0.02:   {"terminal_h": 0.2225, "sup_L1_state": 4.70e-3, "sup_h": 3.00e-3},
    0.01:   {"terminal_h": 0.2210, "sup_L1_state": 2.35e-3, "sup_h": 1.50e-3},
}

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


# ── Grid and initial profile ───────────────────────────────────────────────────

def make_grid(M: int) -> np.ndarray:
    return (np.arange(M) + 0.5) / M


def make_x0(grid: np.ndarray) -> np.ndarray:
    u = grid
    return np.where(u < 0.5,
                    -0.18 + 1.95 * u,
                    0.82 + 1.75 * (u - 0.5))


def build_full_kernel(grid: np.ndarray) -> np.ndarray:
    W_block = build_block_kernel(grid, B, PARTITION)
    W_smooth = build_smooth_kernel_exact(grid, amplitude=0.16, decay=10.0)
    return W_block + W_smooth


# ── Transversality verification ────────────────────────────────────────────────

def verify_transversality(W: np.ndarray, grid: np.ndarray) -> dict:
    """
    Compute the transversality margin for the exp_5 setup.

    Bound A = sup_u ∫ W(u,v) dv  ≈  max_i (Σ_j W[i,j] / M)
    min_slope of x_0: 1.75  (minimum of 1.95 and 1.75)
    Transversality margin = min_slope − 2 A  (should be > 0)
    """
    M = len(grid)
    row_integrals = W.sum(axis=1) / M          # approx ∫ W(u_i, v) dv
    A = float(row_integrals.max())
    min_slope = 1.75
    margin = min_slope - 2.0 * A
    return {"A_bound": A, "min_slope": min_slope, "margin": margin}


# ── Error helpers ──────────────────────────────────────────────────────────────

def sup_l1_state(X1: np.ndarray, X2: np.ndarray) -> float:
    return float(np.max(np.mean(np.abs(X1 - X2), axis=1)))


def sup_h_err(h1: np.ndarray, h2: np.ndarray) -> float:
    return float(np.max(np.abs(h1 - h2)))


# ── Main experiment ─────────────────────────────────────────────────────────────

def run_experiment(M: int = M_GRID, verbose: bool = True) -> dict:
    grid = make_grid(M)
    x0 = make_x0(grid)
    W = build_full_kernel(grid)

    if verbose:
        tv = verify_transversality(W, grid)
        print(f"\n{'='*70}")
        print(f"Experiment 5 — Hard indicator vs smoothed ramp  (M={M})")
        print(f"{'='*70}")
        print(f"Transversality: A = {tv['A_bound']:.4f}, "
              f"min_slope = {tv['min_slope']}, "
              f"margin = {tv['margin']:.4f} {'✓' if tv['margin'] > 0 else '✗'}")

    # Hard-indicator baseline
    t0 = time.time()
    res_hard = simulate_graphon(W, x0, MU, R, DT, T, hard_indicator)
    X_hard = res_hard["X_path"]
    h_hard = res_hard["h_path"]
    if verbose:
        print(f"\nHard baseline:  terminal h = {h_hard[-1]:.4f}  "
              f"(target {TABLE4_TARGETS['hard']['terminal_h']:.4f})  "
              f"[{time.time()-t0:.2f}s]")

    eps_results = {}
    rows = [["hard", f"{h_hard[-1]:.4f}", "—", "—",
              f"{TABLE4_TARGETS['hard']['terminal_h']:.4f}"]]

    for eps in EPS_LIST:
        t0 = time.time()
        loss_eps = lambda x, e=eps: positive_ramp(x, e)
        res_eps = simulate_graphon(W, x0, MU, R, DT, T, loss_eps)
        X_eps = res_eps["X_path"]
        h_eps = res_eps["h_path"]
        elapsed = time.time() - t0

        err_L1 = sup_l1_state(X_eps, X_hard)
        err_h  = sup_h_err(h_eps, h_hard)

        eps_results[eps] = {
            "terminal_h": float(h_eps[-1]),
            "sup_L1_state": err_L1,
            "sup_h_error": err_h,
            "h_path": h_eps,
            "X_path": X_eps,
        }
        tgt = TABLE4_TARGETS[eps]
        rows.append([
            f"eps={eps:.2f}",
            f"{h_eps[-1]:.4f}  (tgt {tgt['terminal_h']:.4f})",
            f"{err_L1:.2e}  (tgt {tgt['sup_L1_state']:.2e})",
            f"{err_h:.2e}  (tgt {tgt['sup_h']:.2e})",
            "",
        ])
        if verbose:
            print(f"eps={eps:.2f}: terminal h={h_eps[-1]:.4f}  "
                  f"supL1={err_L1:.3e}  suph={err_h:.3e}  [{elapsed:.2f}s]")

    if verbose:
        print("\n" + tabulate(rows,
              headers=["loss", "terminal h", "sup L1 state", "sup |h|", "note"],
              tablefmt="github"))

    return {
        "M": M,
        "transversality": verify_transversality(W, grid) if True else {},
        "hard_terminal_h": float(h_hard[-1]),
        "eps_results": {
            str(eps): {k: v for k, v in d.items()
                       if k not in ("h_path", "X_path")}
            for eps, d in eps_results.items()
        },
        "h_hard": h_hard,
        "t_grid": res_hard["t_grid"],
        "eps_h_paths": {str(eps): d["h_path"] for eps, d in eps_results.items()},
    }


def run_grid_sensitivity() -> list:
    """Re-run hard + eps=0.02 ramp for M ∈ {1200, 2000, 2400}."""
    print(f"\n{'─'*70}")
    print("Grid sensitivity: M ∈ {1200, 2000, 2400}")
    print(f"{'─'*70}")
    sens_rows = []
    for M in [1200, 2000, 2400]:
        grid = make_grid(M)
        x0 = make_x0(grid)
        W = build_full_kernel(grid)
        loss_fn_eps = lambda x: positive_ramp(x, 0.02)

        res_hard = simulate_graphon(W, x0, MU, R, DT, T, hard_indicator)
        res_eps  = simulate_graphon(W, x0, MU, R, DT, T, loss_fn_eps)
        h_hard_term = float(res_hard["h_path"][-1])
        h_eps_term  = float(res_eps["h_path"][-1])
        diff = abs(h_hard_term - h_eps_term)

        sens_rows.append({"M": M, "h_hard": h_hard_term,
                           "h_eps02": h_eps_term, "diff": diff})
        print(f"  M={M:4d} | h_hard={h_hard_term:.4f} | "
              f"h_eps02={h_eps_term:.4f} | diff={diff:.4e}")
    return sens_rows


def make_plots(result: dict, out_path: Path) -> None:
    t_grid = result["t_grid"]
    h_hard = result["h_hard"]
    eps_h = result["eps_h_paths"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ax = axes[0]
    ax.plot(t_grid, h_hard, "k-", lw=1.8, label="hard indicator")
    colors = ["#d62728", "#ff7f0e", "#1f77b4"]
    for (eps_str, h_eps), col in zip(eps_h.items(), colors):
        ax.plot(t_grid, h_eps, "--", color=col, lw=1.2, label=f"ramp eps={eps_str}")
    ax.set_xlabel("t")
    ax.set_ylabel("h(t) = threshold fraction")
    ax.set_title("Threshold fraction paths")
    ax.legend(fontsize=9)
    ax.grid(True, ls="--", alpha=0.4)

    ax = axes[1]
    eps_vals = [float(k) for k in eps_h]
    sup_L1 = [result["eps_results"][k]["sup_L1_state"] for k in eps_h]
    sup_h  = [result["eps_results"][k]["sup_h_error"]  for k in eps_h]
    ax.loglog(eps_vals, sup_L1, "o-", label=r"$\sup_n\|X^\varepsilon - X^{\rm ind}\|_{L^1}$")
    ax.loglog(eps_vals, sup_h,  "s-", label=r"$\sup_n|h^\varepsilon - h^{\rm ind}|$")
    # reference slope 1 line
    ep_ref = np.array(eps_vals)
    ax.loglog(ep_ref, ep_ref * sup_L1[-1] / eps_vals[-1], "k--",
              lw=0.8, label="slope 1 reference")
    ax.set_xlabel(r"$\varepsilon$")
    ax.set_ylabel("Error")
    ax.set_title("Smoothing error vs eps")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", ls="--", alpha=0.4)

    fig.suptitle("Exp 5 — Hard indicator vs ramp approximation", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {out_path}")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    result = run_experiment(M=M_GRID, verbose=True)
    sens = run_grid_sensitivity()

    # Strip large arrays before JSON serialisation
    json_result = {
        "settings": {"M": M_GRID, "T": T, "dt": DT, "mu": MU,
                     "B": B.tolist(), "eps_list": EPS_LIST},
        "transversality": result["transversality"],
        "hard_terminal_h": result["hard_terminal_h"],
        "eps_results": result["eps_results"],
        "table4_targets": TABLE4_TARGETS,
        "grid_sensitivity": sens,
    }
    json_path = RESULTS_DIR / "exp_5_results.json"
    with open(json_path, "w") as fh:
        json.dump(json_result, fh, indent=2)
    print(f"\nResults saved to {json_path}")

    make_plots(result, RESULTS_DIR / "exp_5_plot.png")


if __name__ == "__main__":
    main()
