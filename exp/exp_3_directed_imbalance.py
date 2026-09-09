"""
Experiment 3 – Directed imbalance (asymmetric exposure).

Studies the effect of the directionality parameter r on group-level distress.
With r > 0 and an asymmetric factor structure, some groups become net
receivers (net lenders of capital) and face reduced distress while net
borrowers face amplified distress.

Setup (K = 1)
-------------
G = 2 groups, K = 1 factor.
  masses = [0.5, 0.5]
  a_g    = [[2.0], [0.6]]   (group 1: high receiver loading)
  b_g    = [[0.6], [2.0]]   (group 2: high sender loading)
  means  = [0.50, 0.45]
  stds   = [0.18, 0.18]
  mu     = -0.05,  T = 2.0,  dt = 5e-4

Comparison: r = 0  vs  r = 0.05.

Expected terminal distress (from population ODE):
  r=0.00:  h_1(T) ≈ 0.52%,   h_2(T) ≈ 0.79%
  r=0.05:  h_1(T) ≈ 0.17%,   h_2(T) ≈ 11.37%

Benchmark (K = 2): overlap vs no-overlap factor structure.
  Overlap:    groups share both factors (cross-group contagion).
  No-overlap: each group loads on a private factor (decoupled).

Outputs
-------
results/exp_3_imbalance_table.json
results/exp_3_imbalance_plot.png
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.losses import hard_indicator
from src.metrics import threshold_fraction_path
from src.models.population import (
    build_quantile_matched_population,
    solve_population_limit_group_gaussian,
)
from src.models.low_rank import simulate_reduced

# ---------------------------------------------------------------------------
# Shared parameters
# ---------------------------------------------------------------------------
MASSES = [0.5, 0.5]
MEANS  = [0.50, 0.45]
STDS   = [0.18, 0.18]
MU     = -0.05
T      = 2.0
DT     = 5e-4
R_VALS = [0.0, 0.05]

# K = 1 factor structure
A_G_K1 = [[2.0], [0.6]]
B_G_K1 = [[0.6], [2.0]]

# K = 2 overlap factor structure (both groups load on both factors)
A_G_K2_OVERLAP    = [[2.0, 0.6], [0.6, 2.0]]
B_G_K2_OVERLAP    = [[0.6, 2.0], [2.0, 0.6]]

# K = 2 no-overlap factor structure (each group has a private factor)
A_G_K2_NOOVERLAP  = [[2.0, 0.0], [0.0, 0.6]]
B_G_K2_NOOVERLAP  = [[0.6, 0.0], [0.0, 2.0]]

N_FINITE = 2000   # population size for finite-N verification
FINITE_SEED = 7

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def build_params(K: int, a_g, b_g, r: float) -> dict:
    return {
        "masses": MASSES, "means": MEANS, "stds": STDS,
        "a_g": a_g, "b_g": b_g,
        "mu": MU, "r": r, "K": K,
    }


def group_h_paths(params: dict) -> dict:
    """
    Return per-group threshold-fraction paths from the population ODE.
    h_g(t) = Phi( z_g(t) ) where z_g is the standardised distress argument.
    """
    masses  = np.asarray(params["masses"])
    means   = np.asarray(params["means"])
    stds    = np.asarray(params["stds"])
    a_g     = np.asarray(params["a_g"])
    b_g     = np.asarray(params["b_g"])
    mu      = params["mu"]
    r       = params["r"]
    K       = params["K"]

    abar = masses @ a_g   # (K,)
    bbar = masses @ b_g   # (K,)
    Lambda_g = (r / K) * (a_g @ bbar - b_g @ abar)   # (G,)

    sol = solve_population_limit_group_gaussian(params, T, DT)
    beta_path = sol["beta_path"]   # (n+1, K)
    t_grid    = sol["t_grid"]

    G = len(masses)
    h_groups = np.zeros((len(t_grid), G))
    for n, (t, beta) in enumerate(zip(t_grid, beta_path)):
        contagion = (1.0 / K) * (a_g @ beta)          # (G,)
        z = (-means - mu * t - t * Lambda_g + contagion) / stds
        h_groups[n] = norm.cdf(z)

    return {
        "t_grid":    t_grid,
        "h_groups":  h_groups,          # (n+1, G)
        "h_total":   sol["h_path"],
        "beta_path": beta_path,
        "Lambda_g":  Lambda_g,
    }


def finite_n_group_h(params: dict, N: int, seed: int) -> dict:
    """Run quantile-matched finite-N simulation; return per-group h^N(t)."""
    pop = build_quantile_matched_population(params, N)
    res = simulate_reduced(
        pop["x"], pop["a"], pop["b"],
        mu=params["mu"], r=params["r"],
        T=T, dt=DT, loss_fn=hard_indicator,
    )
    X_path   = res["X_path"]
    g_idx    = pop["group_idx"]
    t_grid   = res["t_grid"]
    G        = len(params["masses"])

    h_groups = np.zeros((len(t_grid), G))
    for g in range(G):
        mask = g_idx == g
        h_groups[:, g] = np.mean(X_path[:, mask] <= 0.0, axis=1)

    return {"t_grid": t_grid, "h_groups": h_groups}


def main():
    print("Experiment 3 – Directed imbalance (K=1)")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1.  K = 1 comparison:  r = 0  vs  r = 0.05
    # ------------------------------------------------------------------
    k1_results = {}
    for r in R_VALS:
        params = build_params(K=1, a_g=A_G_K1, b_g=B_G_K1, r=r)
        sol    = group_h_paths(params)
        Lambda = sol["Lambda_g"]
        h_T    = sol["h_groups"][-1]   # terminal per-group
        print(f"\nr = {r:.2f}")
        print(f"  Lambda_g = {Lambda}")
        for g, hg in enumerate(h_T):
            print(f"  Group {g+1} terminal h = {100*hg:.4f}%")
        print(f"  Total h(T) = {100*sol['h_total'][-1]:.4f}%")

        k1_results[str(r)] = {
            "Lambda_g":          Lambda.tolist(),
            "h_groups_terminal": h_T.tolist(),
            "h_total_terminal":  float(sol["h_total"][-1]),
            "t_grid":            sol["t_grid"].tolist(),
            "h_groups_path":     sol["h_groups"].tolist(),
            "h_total_path":      sol["h_total"].tolist(),
        }

    # Finite-N verification for r = 0.05
    r_check = 0.05
    params_fn = build_params(K=1, a_g=A_G_K1, b_g=B_G_K1, r=r_check)
    fn_data = finite_n_group_h(params_fn, N_FINITE, FINITE_SEED)
    print(f"\nFinite-N (N={N_FINITE}) terminal h  [r={r_check}]:")
    for g in range(2):
        print(f"  Group {g+1}: {100*fn_data['h_groups'][-1, g]:.4f}%")

    # ------------------------------------------------------------------
    # 2.  K = 2 overlap vs no-overlap  (r = 0.05)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("K = 2 benchmark  (r = 0.05)")

    k2_results = {}
    for label, a_g, b_g in [
        ("overlap",    A_G_K2_OVERLAP,   B_G_K2_OVERLAP),
        ("no_overlap", A_G_K2_NOOVERLAP, B_G_K2_NOOVERLAP),
    ]:
        params = build_params(K=2, a_g=a_g, b_g=b_g, r=0.05)
        sol    = group_h_paths(params)
        Lambda = sol["Lambda_g"]
        h_T    = sol["h_groups"][-1]
        print(f"\n  {label}")
        print(f"    Lambda_g = {Lambda}")
        for g, hg in enumerate(h_T):
            print(f"    Group {g+1} terminal h = {100*hg:.4f}%")
        print(f"    Total h(T) = {100*sol['h_total'][-1]:.4f}%")

        k2_results[label] = {
            "Lambda_g":          Lambda.tolist(),
            "h_groups_terminal": h_T.tolist(),
            "h_total_terminal":  float(sol["h_total"][-1]),
            "t_grid":            sol["t_grid"].tolist(),
            "h_groups_path":     sol["h_groups"].tolist(),
        }

    # ------------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Experiment 3 – Directed Imbalance", fontsize=13, fontweight="bold")

    colors = ["steelblue", "darkorange"]
    r_styles = {0.0: "-", 0.05: "--"}

    # Row 0: K=1 – total h(t) and per-group h(t)
    ax_tot = axes[0, 0]
    for r in R_VALS:
        d = k1_results[str(r)]
        t = np.array(d["t_grid"])
        ax_tot.plot(t, 100 * np.array(d["h_total_path"]),
                    linestyle=r_styles[r], lw=2, label=f"r={r:.2f}")
    ax_tot.set_xlabel("t")
    ax_tot.set_ylabel("h(t)  [%]")
    ax_tot.set_title("K=1 total threshold fraction")
    ax_tot.legend()

    for g in range(2):
        ax_g = axes[0, g + 1]
        for r in R_VALS:
            d = k1_results[str(r)]
            t = np.array(d["t_grid"])
            h_g = 100 * np.array(d["h_groups_path"])[:, g]
            ax_g.plot(t, h_g, linestyle=r_styles[r], lw=2,
                      label=f"r={r:.2f}", color=colors[g])
        ax_g.set_xlabel("t")
        ax_g.set_ylabel(f"h_{g+1}(t)  [%]")
        ax_g.set_title(f"Group {g+1} threshold fraction  (K=1)")
        ax_g.legend()

    # Row 1: K=2 overlap vs no-overlap
    ax_k2 = axes[1, 0]
    for label, style in [("overlap", "-"), ("no_overlap", "--")]:
        d = k2_results[label]
        t = np.array(d["t_grid"])
        ax_k2.plot(t, 100 * np.array(d["h_groups_path"])[:, 0],
                   linestyle=style, lw=2, color="steelblue",
                   label=f"G1 {label}")
        ax_k2.plot(t, 100 * np.array(d["h_groups_path"])[:, 1],
                   linestyle=style, lw=2, color="darkorange",
                   label=f"G2 {label}")
    ax_k2.set_xlabel("t")
    ax_k2.set_ylabel("h_g(t)  [%]")
    ax_k2.set_title("K=2 overlap vs no-overlap  (r=0.05)")
    ax_k2.legend(fontsize=7)

    # Terminal bar chart (K=1)
    ax_bar = axes[1, 1]
    groups = ["Group 1", "Group 2"]
    x_pos = np.arange(len(groups))
    w = 0.35
    for ri, r in enumerate(R_VALS):
        h_T = [100 * v for v in k1_results[str(r)]["h_groups_terminal"]]
        ax_bar.bar(x_pos + (ri - 0.5) * w, h_T, w,
                   label=f"r={r:.2f}", alpha=0.8)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(groups)
    ax_bar.set_ylabel("Terminal h_g(T)  [%]")
    ax_bar.set_title("K=1 terminal distress by group")
    ax_bar.legend()

    # Finite-N vs population limit  (r = 0.05, K=1)
    ax_fn = axes[1, 2]
    d_pop = k1_results["0.05"]
    t_pop = np.array(d_pop["t_grid"])
    t_fn  = fn_data["t_grid"]
    for g in range(2):
        ax_fn.plot(t_pop, 100 * np.array(d_pop["h_groups_path"])[:, g],
                   lw=2, color=colors[g], label=f"Pop. limit G{g+1}")
        ax_fn.plot(t_fn, 100 * fn_data["h_groups"][:, g],
                   "--", lw=1, color=colors[g], label=f"N={N_FINITE} G{g+1}")
    ax_fn.set_xlabel("t")
    ax_fn.set_ylabel("h_g(t)  [%]")
    ax_fn.set_title(f"Finite-N vs limit  (r=0.05, K=1)")
    ax_fn.legend(fontsize=7)

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp_3_imbalance_plot.png")
    plt.savefig(fig_path, dpi=120)
    plt.close(fig)
    print(f"\nFigure saved: {fig_path}")

    # ------------------------------------------------------------------
    # JSON output
    # ------------------------------------------------------------------
    json_out = {
        "experiment": "exp_3_directed_imbalance",
        "parameters": {
            "masses": MASSES, "means": MEANS, "stds": STDS,
            "mu": MU, "T": T, "dt": DT,
            "a_g_K1": A_G_K1, "b_g_K1": B_G_K1,
        },
        "k1_results": k1_results,
        "k2_overlap_results":    k2_results["overlap"],
        "k2_no_overlap_results": k2_results["no_overlap"],
        "finite_n_verification": {
            "N": N_FINITE,
            "r": r_check,
            "h_groups_terminal": fn_data["h_groups"][-1].tolist(),
        },
    }
    # Remove bulky path data from JSON (keep only terminal values)
    for r_key in json_out["k1_results"]:
        for field in ("t_grid", "h_groups_path", "h_total_path"):
            json_out["k1_results"][r_key].pop(field, None)
    for label in ("k2_overlap_results", "k2_no_overlap_results"):
        for field in ("t_grid", "h_groups_path"):
            json_out[label].pop(field, None)

    json_path = os.path.join(RESULTS_DIR, "exp_3_imbalance_table.json")
    with open(json_path, "w") as f:
        json.dump(json_out, f, indent=2)
    print(f"Results saved: {json_path}")


if __name__ == "__main__":
    main()
