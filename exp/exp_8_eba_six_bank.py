"""Experiment 8 – EBA six-bank sovereign contagion study.

Uses synthetic six-bank, four-sovereign data that captures the home-bias
structure of large European banks.  Reproduces the qualitative findings of
the paper using the negative-side ramp contagion model.

Saved outputs:
  results/exp_8_results.json
  results/exp_8_tables.md
  results/exp_8_plot.png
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

from src.data.eba_loader import create_synthetic_eba_six_bank
from src.eba.cleaning import clean_tiny_negatives
from src.eba.factor_construction import (
    compute_receiver_loadings,
    compute_sender_loadings,
    compute_exposure_matrix,
    compute_initial_buffers,
    compute_full_book_receiver_loadings,
)
from src.models.contagion import (
    simulate_euler,
    mean_smoothed_distress,
    threshold_fraction,
)
from src.analysis.svd_surrogates import (
    compute_svd_approximation,
    compute_frobenius_relative_error,
    compare_svd_surrogates,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
LAMBDA_E = 0.075
EPS = 0.05
MU = 0.0
R = 0.0
T = 3.0
DT = 1e-3
X_STAR = 0.40
# Stress vector (France, Germany, Italy, Netherlands)
ETA = np.array([0.35, 0.15, 0.45, 0.05])
SOVEREIGNS = ["France", "Germany", "Italy", "Netherlands"]

BANKS = [
    "BNP Paribas",
    "Deutsche Bank",
    "UniCredit",
    "Banco Santander",
    "ING Groep",
    "Intesa Sanpaolo",
]
N_BANKS = len(BANKS)

# Full-book balance-sheet multiplier: sovereign = ~10 % of total assets.
FULL_BOOK_MULTIPLIER = 10.0


def _simulate_fn(X0, E, mu, r, T, dt):
    """Wrapper for compare_svd_surrogates."""
    return simulate_euler(X0, E, mu, r, T, dt, eps=EPS)


def _loss_fn(X_T):
    return mean_smoothed_distress(X_T)


# ---------------------------------------------------------------------------
# Build holdings matrix from synthetic data
# ---------------------------------------------------------------------------

def build_holdings_matrix(df: pd.DataFrame) -> np.ndarray:
    """Pivot DataFrame into (N, K) holdings matrix aligned with BANKS/SOVEREIGNS."""
    pivot = df.pivot(index="institution_name", columns="sovereign", values="holdings_meur")
    pivot = pivot.reindex(index=BANKS, columns=SOVEREIGNS)
    return pivot.values  # (6, 4)


# ---------------------------------------------------------------------------
# Baseline run
# ---------------------------------------------------------------------------

def run_baseline(S: np.ndarray):
    a = compute_receiver_loadings(S)
    b = compute_sender_loadings(S)
    E = compute_exposure_matrix(a, b, LAMBDA_E)
    x0 = compute_initial_buffers(a, ETA, X_STAR)
    traj = simulate_euler(x0, E, MU, R, T, DT, eps=EPS)
    X_T = traj[-1]
    return {
        "a": a, "b": b, "E": E, "x0": x0,
        "trajectory": traj, "X_T": X_T,
        "distress": mean_smoothed_distress(X_T),
        "threshold_frac": threshold_fraction(X_T),
    }


# ---------------------------------------------------------------------------
# Full-book alternative denominator
# ---------------------------------------------------------------------------

def run_full_book(S: np.ndarray, full_book_totals: np.ndarray):
    a_fb = compute_full_book_receiver_loadings(S, full_book_totals)
    b = compute_sender_loadings(S)          # sender loadings unchanged
    E_fb = compute_exposure_matrix(a_fb, b, LAMBDA_E)
    x0_fb = compute_initial_buffers(a_fb, ETA, X_STAR)
    traj = simulate_euler(x0_fb, E_fb, MU, R, T, DT, eps=EPS)
    X_T = traj[-1]
    return {
        "a": a_fb, "b": b, "E": E_fb, "x0": x0_fb,
        "trajectory": traj, "X_T": X_T,
        "distress": mean_smoothed_distress(X_T),
        "threshold_frac": threshold_fraction(X_T),
    }


# ---------------------------------------------------------------------------
# Intensity sensitivity (scale lambda_E)
# ---------------------------------------------------------------------------

def run_intensity_sensitivity(S: np.ndarray, scales=(0.5, 1.0, 2.0)):
    a = compute_receiver_loadings(S)
    b = compute_sender_loadings(S)
    results = {}
    for scale in scales:
        lam = LAMBDA_E * scale
        E = compute_exposure_matrix(a, b, lam)
        x0 = compute_initial_buffers(a, ETA, X_STAR)
        traj = simulate_euler(x0, E, MU, R, T, DT, eps=EPS)
        X_T = traj[-1]
        results[scale] = {
            "lambda_E": lam,
            "distress": mean_smoothed_distress(X_T),
            "threshold_frac": threshold_fraction(X_T),
        }
    return results


# ---------------------------------------------------------------------------
# SVD rank comparison
# ---------------------------------------------------------------------------

def run_svd_comparison(a, b, x0, E_exact):
    ranks = [1, 2, 3, 4]
    svd_results = compare_svd_surrogates(
        E_exact, ranks, x0, MU, R, T, DT, _loss_fn, _simulate_fn
    )
    return svd_results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Experiment 8 – EBA six-bank sovereign contagion")
    print("=" * 60)

    # ---- Load and clean data ----
    df = create_synthetic_eba_six_bank()
    df = clean_tiny_negatives(df)
    S = build_holdings_matrix(df)          # (6, 4) in million EUR

    # ---- Baseline (selected-factor denominator) ----
    base = run_baseline(S)
    print(f"\nBaseline (selected-factor denominator):")
    print(f"  Initial buffers x0: {np.round(base['x0'], 4)}")
    print(f"  Terminal mean distress: {base['distress']:.4f}  (target ≈ 0.1694)")
    print(f"  Threshold fraction:     {base['threshold_frac']:.4f}  (target ≈ {2}/{N_BANKS})")

    # Row-mean identity check
    row_mean_check = base["E"].mean(axis=1)
    print(f"  Row-mean identity check (should be {LAMBDA_E}):")
    print(f"    {np.round(row_mean_check, 6)}")

    # ---- Full-book denominator ----
    # Sovereign holdings ≈ 10 % of total balance sheet.
    full_book_totals = S.sum(axis=1) * FULL_BOOK_MULTIPLIER
    fb = run_full_book(S, full_book_totals)
    print(f"\nFull-book denominator:")
    print(f"  Initial buffers x0: {np.round(fb['x0'], 4)}")
    print(f"  Terminal mean distress: {fb['distress']:.4f}  (target ≈ 0)")
    print(f"  Threshold fraction:     {fb['threshold_frac']:.4f}  (target ≈ 0/{N_BANKS})")

    # ---- Intensity sensitivity ----
    intensity = run_intensity_sensitivity(S, scales=[0.5, 1.0, 2.0])
    print("\nIntensity sensitivity (lambda_E scaling):")
    for scale, res in intensity.items():
        print(
            f"  {scale}x c_E: distress={res['distress']:.4f}, "
            f"threshold={res['threshold_frac']:.4f}"
        )

    # ---- SVD truncation comparison ----
    svd_res = run_svd_comparison(base["a"], base["b"], base["x0"], base["E"])
    print("\nSVD rank comparison:")
    for row in svd_res:
        print(
            f"  Rank {row['rank']}: Frob err={row['frob_error']:.4f}, "
            f"distress={row['loss']:.4f}, max path gap={row['max_path_gap']:.4f}"
        )

    # ---- Save JSON ----
    output = {
        "parameters": {
            "lambda_E": LAMBDA_E, "eps": EPS, "mu": MU, "r": R,
            "T": T, "dt": DT, "x_star": X_STAR, "eta": ETA.tolist(),
        },
        "baseline": {
            "x0": base["x0"].tolist(),
            "distress": base["distress"],
            "threshold_frac": base["threshold_frac"],
            "E": base["E"].tolist(),
        },
        "full_book": {
            "x0": fb["x0"].tolist(),
            "distress": fb["distress"],
            "threshold_frac": fb["threshold_frac"],
        },
        "intensity_sensitivity": {
            str(k): {
                "lambda_E": v["lambda_E"],
                "distress": v["distress"],
                "threshold_frac": v["threshold_frac"],
            }
            for k, v in intensity.items()
        },
        "svd_comparison": [
            {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
            for r in svd_res
        ],
    }
    json_path = RESULTS_DIR / "exp_8_results.json"
    with open(json_path, "w") as fh:
        json.dump(output, fh, indent=2)
    print(f"\nResults saved to {json_path}")

    # ---- Save markdown table ----
    _write_markdown_tables(base, fb, intensity, svd_res)

    # ---- Plots ----
    _make_plots(base, fb, intensity, svd_res)

    print("Done.")


def _write_markdown_tables(base, fb, intensity, svd_res):
    lines = ["# Experiment 8 – EBA six-bank results\n"]

    # Table 1: denominator comparison
    lines.append("## Denominator comparison\n")
    lines.append("| Denominator | Term. mean distress | Threshold frac |")
    lines.append("|-------------|---------------------|----------------|")
    lines.append(
        f"| Selected-factor | {base['distress']:.4f} | {base['threshold_frac']:.4f} |"
    )
    lines.append(
        f"| Full-book | {fb['distress']:.4f} | {fb['threshold_frac']:.4f} |"
    )

    # Table 2: intensity sensitivity
    lines.append("\n## Intensity sensitivity\n")
    lines.append("| Scale c_E | λ_E | Term. mean distress | Threshold frac |")
    lines.append("|-----------|-----|---------------------|----------------|")
    for scale, res in intensity.items():
        lines.append(
            f"| {scale}x | {res['lambda_E']:.4f} | {res['distress']:.4f} | "
            f"{res['threshold_frac']:.4f} |"
        )

    # Table 3: SVD truncation
    lines.append("\n## SVD rank comparison\n")
    lines.append("| Rank | Frob. rel. error | Term. mean distress | Max path gap |")
    lines.append("|------|------------------|---------------------|--------------|")
    for row in svd_res:
        lines.append(
            f"| {row['rank']} | {row['frob_error']:.4f} | {row['loss']:.4f} | "
            f"{row['max_path_gap']:.4f} |"
        )

    md_path = RESULTS_DIR / "exp_8_tables.md"
    with open(md_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Tables saved to {md_path}")


def _make_plots(base, fb, intensity, svd_res):
    t_arr = np.linspace(0.0, T, round(T / DT) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Experiment 8 – EBA six-bank sovereign contagion", fontsize=13)
    colors = plt.cm.tab10(np.linspace(0, 1, N_BANKS))

    # Panel (0,0): baseline trajectories
    ax = axes[0, 0]
    for i, bank in enumerate(BANKS):
        ax.plot(t_arr, base["trajectory"][:, i], color=colors[i], label=bank, lw=1.2)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("t")
    ax.set_ylabel("X_i(t)")
    ax.set_title("Baseline (selected-factor) trajectories")
    ax.legend(fontsize=7)
    ax.grid(True, ls=":", alpha=0.5)

    # Panel (0,1): full-book vs baseline final bars
    ax = axes[0, 1]
    x_pos = np.arange(N_BANKS)
    ax.bar(x_pos - 0.2, base["X_T"], 0.35, label="Selected-factor", color="steelblue")
    ax.bar(x_pos + 0.2, fb["X_T"], 0.35, label="Full-book", color="darkorange")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([b.split()[0] for b in BANKS], rotation=30, fontsize=8)
    ax.set_ylabel("X_i(T)")
    ax.set_title("Terminal buffer: denominator comparison")
    ax.legend(fontsize=9)
    ax.grid(True, ls=":", alpha=0.5)

    # Panel (1,0): intensity sensitivity
    ax = axes[1, 0]
    scales = list(intensity.keys())
    distresses = [intensity[s]["distress"] for s in scales]
    thresholds = [intensity[s]["threshold_frac"] * N_BANKS for s in scales]
    ax2 = ax.twinx()
    ax.bar([str(s) + "x" for s in scales], distresses, color="steelblue", alpha=0.7, label="Distress")
    ax2.plot([str(s) + "x" for s in scales], thresholds, "ro-", lw=2, ms=8, label="Failing banks")
    ax.set_xlabel("c_E scale")
    ax.set_ylabel("Mean distress", color="steelblue")
    ax2.set_ylabel("# failing banks", color="red")
    ax.set_title("Intensity sensitivity")
    ax.grid(True, ls=":", alpha=0.5)

    # Panel (1,1): SVD Frobenius error and path gap
    ax = axes[1, 1]
    ranks = [r["rank"] for r in svd_res]
    frob_errs = [r["frob_error"] for r in svd_res]
    path_gaps = [r["max_path_gap"] for r in svd_res]
    ax.bar([r - 0.2 for r in ranks], frob_errs, 0.35, label="Frob. rel. error", color="steelblue")
    ax.bar([r + 0.2 for r in ranks], path_gaps, 0.35, label="Max path gap", color="darkorange")
    ax.set_xticks(ranks)
    ax.set_xlabel("SVD rank")
    ax.set_ylabel("Error")
    ax.set_title("SVD rank comparison")
    ax.legend(fontsize=9)
    ax.grid(True, ls=":", alpha=0.5)

    plt.tight_layout()
    plot_path = RESULTS_DIR / "exp_8_plot.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {plot_path}")


if __name__ == "__main__":
    main()
