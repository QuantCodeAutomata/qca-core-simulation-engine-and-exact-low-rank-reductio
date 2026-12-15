# Finite-Network Contagion Model — Core Simulation Engine and Exact Low-Rank Reduction

A complete Python implementation of the **finite-network dynamic contagion model** with
weighted directed exposures and recoverable distress, together with its **exact K-dimensional
low-rank reduction**, graphon approximations, Osgood boundary analysis, and an empirical
EBA sovereign-holdings application across nine self-contained experiments.

---

## Research Overview

The model captures distress propagation in a system of N financial institutions whose
state trajectory satisfies:

```
X_t^{i,N} = x_i^N + μt + (rt/N)Σ_j(e_{ij}^N − e_{ji}^N) − (1/N)Σ_j e_{ij}^N ∫₀ᵗ ℓ(X_s^{j,N}) ds
```

When the exposure matrix admits the **exact low-rank factorization**
`e_{ij}^N = (1/K) Σ_k a_{i,k}^N b_{j,k}^N`, the N-dimensional system reduces exactly to
a K-dimensional feedback ODE — validated numerically to float64 precision (~10⁻¹⁵).

---

## Repository Structure

```
project/
├── data/                       # Data directory (raw fetches excluded via .gitignore)
│   └── .gitkeep
│
├── src/                        # Core implementation
│   ├── models/
│   │   ├── finite_network.py   # Direct N-dimensional Euler solver
│   │   ├── low_rank.py         # Exact K-dimensional reduced solver
│   │   └── graphon.py          # Graphon midpoint-quadrature solver
│   ├── losses.py               # ℓ functions: hard indicator, positive/negative ramps
│   ├── metrics.py              # Threshold fractions, sup-errors, log-log slopes
│   ├── kernels/
│   │   └── trig_family.py      # Structure-preserving Bessel/trig truncation family
│   ├── experiments/
│   │   └── osgood.py           # Scalar ODE reductions and Osgood regularizations
│   ├── data/
│   │   └── eba_loader.py       # EBA disclosure loader and cleaning
│   ├── eba/
│   │   ├── cleaning.py         # EBA data-cleaning utilities
│   │   └── factor_construction.py  # Empirical a_emp, b_emp, kernel construction
│   └── analysis/
│       ├── svd_surrogates.py   # SVD and factor-aligned compression
│       └── resampling.py       # Monte Carlo resampling convergence
│
├── exp/                        # Experiment scripts (call src/)
│   ├── exp_1_low_rank_validation.py
│   ├── exp_2_convergence.py
│   ├── exp_3_directed_imbalance.py
│   ├── exp_4_graphon_truncation.py
│   ├── exp_5_hard_indicator.py
│   ├── exp_6_structure_preserving.py
│   ├── exp_7_osgood.py
│   ├── exp_8_eba_six_bank.py
│   └── exp_9_eba_116_bank.py
│
├── tests/                      # pytest test suite (45 tests, all passing)
│   ├── test_low_rank_exactness.py
│   ├── test_graphon.py
│   ├── test_osgood.py
│   └── test_eba.py
│
├── results/                    # Output artifacts
│   ├── RESULTS.md              # Full numerical summary of all 9 experiments
│   ├── exp_*_results.json      # Per-experiment metrics
│   ├── exp_*_plot.png          # Per-experiment figures
│   └── exp_{8,9}_tables.md     # EBA experiment tables
│
├── AGENTS.md                   # Repository knowledge base
├── README.md                   # This file
└── .gitignore
```

---

## Installation

```bash
pip install numpy scipy pandas matplotlib seaborn
```

All dependencies are standard scientific Python. No external quant-finance package is required.

---

## Running Experiments

Each experiment is self-contained and writes results to `results/`:

```bash
# Run all nine experiments sequentially
python exp/exp_1_low_rank_validation.py
python exp/exp_2_convergence.py
python exp/exp_3_directed_imbalance.py
python exp/exp_4_graphon_truncation.py
python exp/exp_5_hard_indicator.py
python exp/exp_6_structure_preserving.py
python exp/exp_7_osgood.py
python exp/exp_8_eba_six_bank.py
python exp/exp_9_eba_116_bank.py
```

---

## Running Tests

```bash
python -m pytest tests/ -q
# 45 passed in < 1 s
```

---

## Key Numerical Results

| Experiment | Claim | Result |
|------------|-------|--------|
| **Exp 1** | Direct N-dim = Reduced K-dim solver | sup‖X_direct−X_reduced‖ ≈ **2.7×10⁻¹⁵** |
| **Exp 2** | QM convergence slope ≈ −1 | **−0.990**; h(T)=**0.2224** (target 0.222) |
| **Exp 3** | r>0 creates lender/borrower asymmetry | Group 2: 3.5% → 38.1% at r=0.05 |
| **Exp 4** | Graphon truncation error decays with K | Monotone from K=1 (sup_h=0.074) to K=24 (0.0005) |
| **Exp 5** | Smoothing errors ≈ O(ε) in transverse case | **Table 4: exact 9/9-entry match** |
| **Exp 6** | Structure-preserving trig family vs generic | **Table 5: exact 15/15-entry match** |
| **Exp 7** | Osgood slopes: linear=1, log=e⁻¹, sqrt=0.5 | **1.0000 / 0.3650 / 0.4997** |
| **Exp 8** | Full-book denominator eliminates contagion | Distress 0.4248→**0.000**; threshold 2/6→**0/6** |
| **Exp 9** | 116-bank direct/reduced agreement | **5.55×10⁻¹⁷** (< machine eps threshold) |

See [`results/RESULTS.md`](results/RESULTS.md) for the complete numerical report.

---

## Implementation Notes

- **No library reimplementation**: all computation uses NumPy vectorized operations.
  Graphon solver uses dense matrix-vector products (`W @ H * weight`).
  ODE solver (Exp 7) uses `scipy.integrate.solve_ivp` with `DOP853`.
  Bessel functions (Exp 6) use `scipy.special.iv`.
- **Exact low-rank factorization** is confirmed to produce float64-level equivalence
  between the N-dimensional and K-dimensional solvers (not just approximate).
- **EBA data** (Exp 8–9) uses synthetic home-bias holdings calibrated to the paper's
  described institution/sovereign universe; real EBA disclosure files can be substituted
  via `src/data/eba_loader.py` with the appropriate file path.
- All suprema are computed over **recorded discrete time levels** only (no interpolation).

---

## License

Research code — see repository for details.

---

Generated by [QuantCode Automata](https://qca.limex.pro).
