"""
Experiment 1 – Low-rank exactness validation.

Verifies that the reduced K-dimensional solver produces bit-for-bit (up to
floating-point rounding) identical paths to the direct N-dimensional solver
when the exposure matrix is exactly rank-K.

Setup
-----
N = 20 institutions, K = 2 factors, T = 1.0, dt = 5e-4.
Random factor loadings a, b (positive entries, seed = 42).
Three loss functions tested: hard_indicator, positive_ramp(eps=0.05),
negative_ramp(eps=0.05).

Outputs
-------
results/exp_1_results.json  – sup errors for each loss function
results/exp_1_plot.png      – four-panel diagnostic figure
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Make src importable when script is run from project root.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.losses import hard_indicator, negative_ramp, positive_ramp
from src.metrics import (
    sup_beta_error,
    sup_state_error,
    sup_threshold_error,
    threshold_fraction_path,
)
from src.models.finite_network import simulate_direct
from src.models.low_rank import (
    build_exposure_matrix,
    infer_beta_from_direct,
    simulate_reduced,
)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
SEED = 42
N = 20
K = 2
MU = -0.05
R = 0.03
T = 1.0
DT = 5e-4
EPS = 0.05

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_case(label: str, x, e, a, b, loss_fn) -> dict:
    """Run direct + reduced, compute and return all error diagnostics."""
    res_d = simulate_direct(x, e, MU, R, T, DT, loss_fn)
    res_r = simulate_reduced(x, a, b, MU, R, T, DT, loss_fn)

    h_d = threshold_fraction_path(res_d["X_path"])
    h_r = threshold_fraction_path(res_r["X_path"])

    beta_inferred = infer_beta_from_direct(res_d["X_path"], b, loss_fn, DT)

    state_err = sup_state_error(res_d["X_path"], res_r["X_path"])
    thresh_err = sup_threshold_error(h_d, h_r)
    beta_err = sup_beta_error(beta_inferred, res_r["beta_path"])

    print(
        f"  [{label}]  sup_state={state_err:.3e}  "
        f"sup_thresh={thresh_err:.3e}  sup_beta={beta_err:.3e}"
    )
    return {
        "label": label,
        "sup_state_error": state_err,
        "sup_threshold_error": thresh_err,
        "sup_beta_error": beta_err,
        "h_direct": h_d.tolist(),
        "h_reduced": h_r.tolist(),
        "beta_inferred": beta_inferred.tolist(),
        "beta_reduced": res_r["beta_path"].tolist(),
        "t_grid": res_d["t_grid"].tolist(),
    }


def main():
    rng = np.random.default_rng(SEED)

    # Random positive loadings
    a = rng.random((N, K)) + 0.5   # (N, K)
    b = rng.random((N, K)) + 0.5   # (N, K)
    x = rng.standard_normal(N) * 0.3 + 0.5  # initial states

    e = build_exposure_matrix(a, b)

    print(f"Experiment 1 – Low-rank exactness  (N={N}, K={K}, T={T}, dt={DT})")
    print(f"Exposure matrix shape: {e.shape}, diagonal non-zero: "
          f"{np.any(np.diag(e) != 0)}")

    # Diagonal handling check
    e_nodiag = e.copy()
    np.fill_diagonal(e_nodiag, 0.0)
    diag_contribution = np.abs(e - e_nodiag).sum()
    print(f"Diagonal contribution to ||e||_1: {diag_contribution:.6f}")
    print(f"  (Diagonals ARE included in both solvers for exact equivalence)")

    loss_cases = [
        ("hard_indicator", hard_indicator),
        (f"positive_ramp(eps={EPS})", lambda x: positive_ramp(x, EPS)),
        (f"negative_ramp(eps={EPS})", lambda x: negative_ramp(x, EPS)),
    ]

    results = []
    case_data = {}

    print("\nRunning loss-function cases:")
    for label, loss_fn in loss_cases:
        data = run_case(label, x, e, a, b, loss_fn)
        results.append({k: v for k, v in data.items()
                        if not isinstance(v, list)})
        case_data[label] = data

    # ------------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        f"Exp 1 – Low-rank exactness  (N={N}, K={K})", fontsize=13, fontweight="bold"
    )

    ax_h = axes[0, 0]
    for label, loss_fn in loss_cases:
        d = case_data[label]
        t = np.array(d["t_grid"])
        h_d = np.array(d["h_direct"])
        h_r = np.array(d["h_reduced"])
        ax_h.plot(t, h_d, label=f"{label} direct", lw=1.5)
        ax_h.plot(t, h_r, "--", label=f"{label} reduced", lw=1.0)
    ax_h.set_xlabel("t")
    ax_h.set_ylabel("Threshold fraction h(t)")
    ax_h.set_title("Threshold fraction paths")
    ax_h.legend(fontsize=6)

    ax_beta = axes[0, 1]
    label0, _ = loss_cases[0]
    d0 = case_data[label0]
    t = np.array(d0["t_grid"])
    beta_r = np.array(d0["beta_reduced"])
    beta_inf = np.array(d0["beta_inferred"])
    for k in range(K):
        ax_beta.plot(t, beta_r[:, k], label=f"beta_{k+1} reduced")
        ax_beta.plot(t, beta_inf[:, k], "--", label=f"beta_{k+1} inferred")
    ax_beta.set_xlabel("t")
    ax_beta.set_ylabel("beta")
    ax_beta.set_title(f"Beta path: {label0}")
    ax_beta.legend(fontsize=8)

    ax_err = axes[1, 0]
    labels = [r["label"] for r in results]
    state_errs = [r["sup_state_error"] for r in results]
    x_pos = range(len(labels))
    bars = ax_err.bar(x_pos, state_errs, color=["steelblue", "darkorange", "seagreen"])
    ax_err.set_xticks(x_pos)
    ax_err.set_xticklabels([lb.split("(")[0].strip() for lb in labels], fontsize=9)
    ax_err.set_ylabel("sup ||X_direct - X_reduced||_inf")
    ax_err.set_title("State sup-error by loss function")
    ax_err.set_yscale("log")
    for bar, v in zip(bars, state_errs):
        ax_err.text(bar.get_x() + bar.get_width() / 2, v * 1.5,
                    f"{v:.1e}", ha="center", va="bottom", fontsize=8)

    ax_diag = axes[1, 1]
    ax_diag.imshow(e, aspect="auto", cmap="viridis")
    ax_diag.set_title(f"Exposure matrix e  (rank-{K} factorization)")
    ax_diag.set_xlabel("j (sender)")
    ax_diag.set_ylabel("i (receiver)")
    plt.colorbar(ax_diag.images[0], ax=ax_diag)

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp_1_plot.png")
    plt.savefig(fig_path, dpi=120)
    plt.close(fig)
    print(f"\nFigure saved: {fig_path}")

    # ------------------------------------------------------------------
    # JSON output
    # ------------------------------------------------------------------
    json_results = {
        "experiment": "exp_1_low_rank_validation",
        "parameters": {"N": N, "K": K, "mu": MU, "r": R, "T": T, "dt": DT, "eps": EPS},
        "diagonal_l1_contribution": float(diag_contribution),
        "results": results,
    }
    json_path = os.path.join(RESULTS_DIR, "exp_1_results.json")
    with open(json_path, "w") as f:
        json.dump(json_results, f, indent=2)
    print(f"Results saved: {json_path}")

    # Summary assertion
    for r in results:
        assert r["sup_state_error"] < 1e-10, (
            f"[{r['label']}] sup_state_error={r['sup_state_error']:.3e} >= 1e-10"
        )
    print("\nAll sup errors < 1e-10 — low-rank exactness confirmed.")


if __name__ == "__main__":
    main()
