"""Experiment 9 – EBA 116-bank sovereign contagion study.

Uses synthetic 116-bank, 38-sovereign data approximating the paper's universe.
Demonstrates:
  1. Exact equivalence of direct and factor-reduced solvers.
  2. Terminal threshold fraction and mean distress statistics.
  3. Time-step refinement robustness.
  4. Retained-bucket sensitivity (K=38 vs K=39 with 'Other').
  5. Scaling-convention comparison (fixed c_E vs fixed lambda_E).
  6. SVD and factor-aligned rank-2 compression.
  7. Resampling convergence: sub-populations of N in {8,16,32,64,128,256,512}.

All results saved to results/exp_9_*.
"""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.eba_loader import create_synthetic_eba_116_bank
from src.eba.cleaning import (
    clean_tiny_negatives,
    remove_aggregate_placeholders,
    remove_zero_institutions,
)
from src.eba.factor_construction import (
    compute_receiver_loadings,
    compute_sender_loadings,
    compute_exposure_matrix,
    compute_initial_buffers,
)
from src.models.contagion import (
    simulate_euler,
    simulate_euler_reduced,
    mean_smoothed_distress,
    threshold_fraction,
)
from src.analysis.svd_surrogates import (
    compute_svd_approximation,
    compute_frobenius_relative_error,
)
from src.analysis.resampling import (
    run_resampling_experiment,
    fit_log_log_slope,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
# Baseline uses the c_E / N convention (keeps total-exposure rate fixed at c_E
# regardless of N, avoiding cascade blow-up as N grows).
# Comparison step also shows fixed-lambda_E = 0.075 (increases with N).
C_E = 0.30
EPS = 0.05
MU = 0.0
R = 0.0
T = 3.0
DT = 1e-3
X_STAR = 0.40
LAMBDA_E_FIXED = 0.075  # for scaling-convention comparison only

# Sovereigns indexed 0-37 (order matches create_synthetic_eba_116_bank)
# Stress: France(0), Germany(1), Italy(2), Netherlands(3), others=0.
SOVEREIGNS_ALL = [
    "France", "Germany", "Italy", "Netherlands", "Spain", "Belgium",
    "Austria", "Sweden", "Denmark", "Finland", "Ireland", "Portugal",
    "Greece", "Luxembourg", "Czech Republic", "Poland", "Hungary",
    "Romania", "Slovakia", "Croatia", "Slovenia", "Bulgaria", "Estonia",
    "Latvia", "Lithuania", "Cyprus", "Malta",
    "United Kingdom", "Switzerland", "Norway", "Iceland",
    "Liechtenstein", "Turkey", "United States", "Japan",
    "China", "Other Developed", "Other Emerging",
]
K = len(SOVEREIGNS_ALL)  # 38

ETA = np.zeros(K)
ETA[0] = 0.35   # France
ETA[1] = 0.15   # Germany
ETA[2] = 0.45   # Italy
ETA[3] = 0.05   # Netherlands


def _build_holdings_matrix(df: pd.DataFrame) -> tuple:
    """Pivot long-form DataFrame to (banks, sovereigns) matrix."""
    pivot = df.pivot_table(
        index="institution_name",
        columns="sovereign",
        values="holdings_meur",
        aggfunc="sum",
    ).reindex(columns=SOVEREIGNS_ALL, fill_value=0.0)
    banks = list(pivot.index)
    S = pivot.values.astype(float)
    return banks, S


def _simulate_euler_wrapper(X0, E, mu, r, T, dt):
    """Wrapper for compare_svd_surrogates / resampling interfaces."""
    return simulate_euler(X0, E, mu, r, T, dt, eps=EPS)


def _loss_fn(X_T):
    return mean_smoothed_distress(X_T)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Experiment 9 – EBA 116-bank sovereign contagion")
    print("=" * 60)

    # ---- Load and clean ----
    df_raw = create_synthetic_eba_116_bank()
    df = clean_tiny_negatives(df_raw)
    df = remove_aggregate_placeholders(df)
    df = remove_zero_institutions(df)
    banks, S = _build_holdings_matrix(df)
    N = len(banks)
    print(f"\nCleaned universe: N={N} banks, K={K} sovereigns")
    print(f"Total sovereign holdings: EUR {S.sum()/1e6:.4f}tn")

    # ---- Factor loadings ----
    # Baseline uses c_E / N scaling: total exposure rate fixed at c_E = 0.30
    # regardless of N, matching the paper's calibration convention for N=116.
    LAMBDA_E = C_E / N   # ≈ 0.00259 for N=116
    a = compute_receiver_loadings(S)
    b = compute_sender_loadings(S)
    E = compute_exposure_matrix(a, b, LAMBDA_E)
    x0 = compute_initial_buffers(a, ETA, X_STAR)

    # Row-mean identity
    row_means = E.mean(axis=1)
    row_mean_err = float(np.max(np.abs(row_means - LAMBDA_E)))
    print(f"\nBaseline lambda_E = c_E/N = {C_E}/{N} = {LAMBDA_E:.5f}")
    print(f"Row-mean identity: max error = {row_mean_err:.2e}  (expected ≈ 0)")

    # ---- Step 1: Direct vs. factor-reduced ----
    print("\n[1] Direct vs. factor-reduced solver comparison")
    traj_direct = simulate_euler(x0, E, MU, R, T, DT, eps=EPS)
    traj_reduced = simulate_euler_reduced(x0, a, b, LAMBDA_E, MU, R, T, DT, eps=EPS)
    max_diff = float(np.max(np.abs(traj_direct - traj_reduced)))
    print(f"    sup_t max_i |X_direct - X_reduced| = {max_diff:.2e}  (target ≈ 2.7e-15)")

    X_T_base = traj_direct[-1]
    distress_base = mean_smoothed_distress(X_T_base)
    thresh_base = threshold_fraction(X_T_base)
    n_fail = int(round(thresh_base * N))
    print(f"    Terminal mean distress:   {distress_base:.4f}  (target ≈ 0.0246)")
    print(f"    Threshold fraction:       {thresh_base:.4f} ({n_fail}/{N})  (target 4/116)")

    # ---- Step 2: Time-step refinement ----
    print("\n[2] Time-step refinement (dt -> dt/2)")
    DT2 = DT / 2.0
    traj_fine = simulate_euler(x0, E, MU, R, T, DT2, eps=EPS)
    X_T_fine = traj_fine[-1]
    dt_change = float(np.max(np.abs(X_T_fine - X_T_base)))
    print(f"    Max terminal change on halving dt = {dt_change:.2e}  (target ≈ 2.3e-6)")

    # ---- Step 3: Retained-bucket sensitivity (K=38 vs K=39) ----
    print("\n[3] Retained-bucket sensitivity: K=38 vs K=39 (+Other sovereigns)")
    # K=39: add one more factor (Other Emerging already included as bucket 37,
    # so we create a synthetic K=39 by splitting the last bucket 50/50).
    S39 = np.hstack([S, S[:, -1:] * 0.5])
    S39[:, -2] *= 0.5          # halve the last original bucket too
    K39_sov = SOVEREIGNS_ALL + ["Other Emerging 2"]
    ETA39 = np.concatenate([ETA, [0.0]])
    a39 = compute_receiver_loadings(S39)
    b39 = compute_sender_loadings(S39)
    E39 = compute_exposure_matrix(a39, b39, LAMBDA_E)
    x0_39 = compute_initial_buffers(a39, ETA39, X_STAR)
    traj39 = simulate_euler(x0_39, E39, MU, R, T, DT, eps=EPS)
    X_T_39 = traj39[-1]
    k39_change = float(np.max(np.abs(X_T_39 - X_T_base)))
    print(f"    Max terminal change vs K=38: {k39_change:.4f}")

    # ---- Step 4: Scaling convention ----
    print("\n[4] Scaling convention: fixed c_E/N (baseline) vs fixed lambda_E=0.075")
    # Baseline already uses c_E/N.  Compare to fixed lambda_E = 0.075 (grows with N).
    E_fixlam = compute_exposure_matrix(a, b, LAMBDA_E_FIXED)
    x0_fixlam = compute_initial_buffers(a, ETA, X_STAR)
    traj_fixlam = simulate_euler(x0_fixlam, E_fixlam, MU, R, T, DT, eps=EPS)
    X_T_fixlam = traj_fixlam[-1]
    distress_fixlam = mean_smoothed_distress(X_T_fixlam)
    thresh_fixlam = threshold_fraction(X_T_fixlam)
    print(f"    Fixed c_E={C_E} (lambda_E={LAMBDA_E:.5f}): distress={distress_base:.4f}, thresh={thresh_base:.4f}")
    print(f"    Fixed lambda_E={LAMBDA_E_FIXED}: distress={distress_fixlam:.4f}, thresh={thresh_fixlam:.4f}")

    # ---- Step 5: SVD and factor-aligned compression ----
    print("\n[5] SVD compression")
    svd_ranks = [1, 2, 4, 8, 16, 38]
    svd_rows = []
    for rk in svd_ranks:
        E_r = compute_svd_approximation(E, rk)
        frob_err = compute_frobenius_relative_error(E_r, E)
        traj_r = simulate_euler(x0, E_r, MU, R, T, DT, eps=EPS)
        X_T_r = traj_r[-1]
        loss_r = mean_smoothed_distress(X_T_r)
        gap = float(np.max(np.abs(traj_r - traj_direct)))
        svd_rows.append({
            "rank": rk,
            "frob_error": frob_err,
            "distress": loss_r,
            "threshold_frac": threshold_fraction(X_T_r),
            "max_path_gap": gap,
        })
        print(
            f"    Rank {rk:2d}: Frob={frob_err:.4f}, distress={loss_r:.4f}, "
            f"gap={gap:.4e}"
        )

    # Factor-aligned rank-2: use only the France (k=0) and Italy (k=2) channels,
    # which dominate the stress vector (eta_France=0.35, eta_Italy=0.45).
    # E_fa2 = lambda_E * (a[:,0:1] @ b[:,0:1].T + a[:,2:3] @ b[:,2:3].T)
    # No renormalisation — this is a genuine partial-channel approximation.
    fa_cols = [0, 2]
    E_fa2 = LAMBDA_E * a[:, fa_cols] @ b[:, fa_cols].T
    frob_fa2 = compute_frobenius_relative_error(E_fa2, E)
    traj_fa2 = simulate_euler(x0, E_fa2, MU, R, T, DT, eps=EPS)
    X_T_fa2 = traj_fa2[-1]
    loss_fa2 = mean_smoothed_distress(X_T_fa2)
    gap_fa2 = float(np.max(np.abs(traj_fa2 - traj_direct)))
    print(
        f"    Factor-aligned rank-2 (FR+IT): Frob={frob_fa2:.4f}, distress={loss_fa2:.4f}, "
        f"gap={gap_fa2:.4e}"
    )

    # ---- Step 6: Resampling convergence ----
    print("\n[6] Resampling convergence (200 replications per N)")
    types_list = [{"holdings": S[i], "x0": float(x0[i])} for i in range(N)]
    params = {
        "lambda_E": float(LAMBDA_E),
        "c_E": C_E,
        "eps": EPS,
        "mu": MU,
        "r": R,
        "eta": ETA,
        "x_star": X_STAR,
    }
    N_values = [8, 16, 32, 64, 128, 256, 512]
    resamp_df = run_resampling_experiment(
        types_list,
        N_values,
        n_replications=200,
        params=params,
        T=T,
        dt=DT,
        loss_fn=_loss_fn,
        simulate_fn=_simulate_euler_wrapper,
        rng_seed=42,
    )
    mean_errors = (
        resamp_df.groupby("N")[["loss_error", "threshold_error"]].mean().reset_index()
    )
    slope_loss = fit_log_log_slope(
        mean_errors["N"].values, mean_errors["loss_error"].values
    )
    slope_thresh = fit_log_log_slope(
        mean_errors["N"].values, mean_errors["threshold_error"].values
    )
    print(f"    Log-log slope (loss error):      {slope_loss:.4f}  (target ≈ -0.5)")
    print(f"    Log-log slope (threshold error): {slope_thresh:.4f}  (target ≈ -0.5)")

    # ---- Save JSON ----
    output = {
        "parameters": {
            "lambda_E_baseline": float(LAMBDA_E),
            "lambda_E_convention": "c_E / N",
            "c_E": C_E, "eps": EPS,
            "mu": MU, "r": R, "T": T, "dt": DT,
            "x_star": X_STAR, "N": N, "K": K,
            "eta_nonzero": {"France": 0.35, "Germany": 0.15, "Italy": 0.45, "Netherlands": 0.05},
        },
        "row_mean_identity_error": row_mean_err,
        "direct_vs_reduced": {"max_diff": max_diff},
        "baseline": {
            "lambda_E": float(LAMBDA_E),
            "distress": distress_base,
            "threshold_frac": thresh_base,
            "n_failing": n_fail,
        },
        "time_step_refinement": {"max_change": dt_change},
        "bucket_sensitivity": {"K38_vs_K39_max_change": k39_change},
        "scaling_convention": {
            "fixed_c_E": {"lambda_E": float(LAMBDA_E), "distress": distress_base, "thresh": thresh_base},
            "fixed_lambda_E_0075": {"lambda_E": LAMBDA_E_FIXED, "distress": distress_fixlam, "thresh": thresh_fixlam},
        },
        "svd_compression": svd_rows,
        "factor_aligned_rank2": {
            "frob_error": frob_fa2, "distress": loss_fa2, "max_path_gap": gap_fa2,
        },
        "resampling": {
            "N_values": N_values,
            "slope_loss": slope_loss,
            "slope_threshold": slope_thresh,
            "mean_loss_errors": mean_errors["loss_error"].tolist(),
            "mean_threshold_errors": mean_errors["threshold_error"].tolist(),
        },
    }
    json_path = RESULTS_DIR / "exp_9_results.json"
    with open(json_path, "w") as fh:
        json.dump(output, fh, indent=2)
    print(f"\nResults saved to {json_path}")

    _write_markdown_tables(output)
    _make_plots(traj_direct, x0, N, mean_errors, slope_loss, slope_thresh, svd_rows)
    print("Done.")


def _write_markdown_tables(output: dict):
    lines = ["# Experiment 9 – EBA 116-bank results\n"]

    lines.append("## Baseline statistics\n")
    bl = output["baseline"]
    sc = output["scaling_convention"]
    lines.append("| Metric | Value | Target |")
    lines.append("|--------|-------|--------|")
    lines.append(f"| Direct vs. reduced max diff | {output['direct_vs_reduced']['max_diff']:.2e} | ~2.7e-15 |")
    lines.append(f"| Terminal mean distress (c_E/N) | {bl['distress']:.4f} | ~0.0246 |")
    lines.append(f"| Threshold fraction (c_E/N) | {bl['threshold_frac']:.4f} | 4/116≈0.0345 |")
    lines.append(f"| Terminal mean distress (fixed λ_E=0.075) | {sc['fixed_lambda_E_0075']['distress']:.4f} | — |")
    lines.append(f"| Time-step halving max change | {output['time_step_refinement']['max_change']:.2e} | ~2.3e-6 |")

    lines.append("\n## SVD compression\n")
    lines.append("| Rank | Frob. rel. error | Mean distress | Max path gap |")
    lines.append("|------|------------------|---------------|--------------|")
    for row in output["svd_compression"]:
        lines.append(
            f"| {row['rank']} | {row['frob_error']:.4f} | {row['distress']:.4f} | "
            f"{row['max_path_gap']:.4e} |"
        )
    fa = output["factor_aligned_rank2"]
    lines.append(
        f"| FA-rank2 | {fa['frob_error']:.4f} | {fa['distress']:.4f} | {fa['max_path_gap']:.4e} |"
    )

    lines.append("\n## Resampling convergence\n")
    lines.append("| N | Mean loss error | Mean threshold error |")
    lines.append("|---|-----------------|----------------------|")
    rs = output["resampling"]
    for i, Nv in enumerate(rs["N_values"]):
        lines.append(
            f"| {Nv} | {rs['mean_loss_errors'][i]:.4f} | "
            f"{rs['mean_threshold_errors'][i]:.4f} |"
        )
    lines.append(f"\nFitted log-log slope (loss): **{rs['slope_loss']:.4f}** (target ≈ −0.5)")
    lines.append(f"Fitted log-log slope (threshold): **{rs['slope_threshold']:.4f}** (target ≈ −0.5)")

    md_path = RESULTS_DIR / "exp_9_tables.md"
    with open(md_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Tables saved to {md_path}")


def _make_plots(traj_direct, x0, N, mean_errors, slope_loss, slope_thresh, svd_rows):
    t_arr = np.linspace(0.0, T, round(T / DT) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Experiment 9 – EBA 116-bank sovereign contagion", fontsize=13)

    # Panel (0,0): sample of 20 bank trajectories
    ax = axes[0, 0]
    subset = np.linspace(0, N - 1, min(20, N), dtype=int)
    for i in subset:
        ax.plot(t_arr, traj_direct[:, i], lw=0.6, alpha=0.7)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("t")
    ax.set_ylabel("X_i(t)")
    ax.set_title(f"Baseline trajectories (sample of {len(subset)} banks)")
    ax.grid(True, ls=":", alpha=0.5)

    # Panel (0,1): terminal buffer distribution
    ax = axes[0, 1]
    X_T = traj_direct[-1]
    ax.hist(X_T, bins=30, color="steelblue", edgecolor="white", alpha=0.8)
    ax.axvline(0, color="red", lw=1.5, ls="--", label="Threshold")
    ax.set_xlabel("X_i(T)")
    ax.set_ylabel("Count")
    ax.set_title("Terminal buffer distribution")
    ax.legend()
    ax.grid(True, ls=":", alpha=0.5)

    # Panel (1,0): SVD compression errors
    ax = axes[1, 0]
    ranks = [r["rank"] for r in svd_rows]
    frob_errs = [r["frob_error"] for r in svd_rows]
    path_gaps = [r["max_path_gap"] for r in svd_rows]
    ax.semilogy(ranks, frob_errs, "o-", label="Frob. rel. error")
    ax.semilogy(ranks, path_gaps, "s--", label="Max path gap")
    ax.set_xlabel("SVD rank")
    ax.set_ylabel("Error (log scale)")
    ax.set_title("SVD compression: approximation quality")
    ax.legend()
    ax.grid(True, which="both", ls=":", alpha=0.5)

    # Panel (1,1): resampling convergence
    ax = axes[1, 1]
    ax.loglog(
        mean_errors["N"], mean_errors["loss_error"], "o-",
        label=f"Loss error (slope {slope_loss:.2f})"
    )
    ax.loglog(
        mean_errors["N"], mean_errors["threshold_error"], "s--",
        label=f"Thresh. error (slope {slope_thresh:.2f})"
    )
    # Reference N^{-1/2} line
    N_ref = mean_errors["N"].values.astype(float)
    ref = mean_errors["loss_error"].values[0] * np.sqrt(N_ref[0] / N_ref)
    ax.loglog(N_ref, ref, "k:", lw=1.2, label="N^{-1/2} reference")
    ax.set_xlabel("Sub-population size N")
    ax.set_ylabel("Mean absolute error")
    ax.set_title(f"Resampling convergence (200 reps)")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", ls=":", alpha=0.5)

    plt.tight_layout()
    plot_path = RESULTS_DIR / "exp_9_plot.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {plot_path}")


if __name__ == "__main__":
    main()
