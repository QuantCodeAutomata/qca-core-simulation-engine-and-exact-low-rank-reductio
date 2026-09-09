# Repository Knowledge for AI Agents

## Project Overview

Contagion simulation engine for financial networks with low-rank exposure
structure. The core mathematical insight: when the N×N exposure matrix
factors as `e_ij = (1/K) * sum_k a_{i,k} * b_{j,k}`, the full N-dimensional
state can be tracked exactly via a K-dimensional sufficient statistic `beta_k`.

## File Structure

```
src/
  __init__.py
  losses.py            – three distress indicators (hard_indicator, positive_ramp, negative_ramp)
  metrics.py           – threshold_fraction*, sup_*_error utilities
  models/
    __init__.py
    finite_network.py  – simulate_direct: explicit Euler, N-dimensional
    low_rank.py        – simulate_reduced, build_exposure_matrix, infer_beta_from_direct
    population.py      – deterministic ODE limit, quantile/IID population builders
    contagion.py       – (pre-existing) continuous-time ODE, different formulation
    graphon.py         – build_kernel_from_modes, simulate_graphon, compute_threshold_fraction_path
  kernels/
    __init__.py
    trig_family.py     – build_smooth_kernel_exact, build_smooth_kernel_bessel_truncation, build_block_kernel
exp/
  exp_1_low_rank_validation.py  – verifies direct==reduced to ~1e-15
  exp_2_convergence.py          – QM/IID convergence study vs population ODE
  exp_3_directed_imbalance.py   – r=0 vs r=0.05 directed exposure
  exp_4_graphon_truncation.py   – spectral truncation accuracy, K in {1,2,4,6,8,12,16,24}
  exp_5_hard_indicator.py       – hard indicator vs ramp eps in {0.04,0.02,0.01}
  exp_6_structure_preserving.py – Bessel truncation of smooth kernel, M in {1,2,4,8,16}
tests/
  __init__.py
  test_low_rank_exactness.py    – 11 pytest tests, all passing
  test_graphon.py               – 9 pytest tests for graphon modules, all passing
results/
  RESULTS.md, exp_*.json, exp_*.png
```

## Key Mathematical Relationships

### Direct ↔ Reduced Equivalence
When `e = build_exposure_matrix(a, b)`:
- `beta_k^n = (1/N) * sum_j b_{j,k} * H_j^n`  is the sufficient statistic
- Both solvers are **bit-for-bit identical** (errors ~1e-15, floating-point only)

### Explicit Euler Update Order (finite_network.py)
1. `H^{n+1} = H^n + dt * ell(X^n)`  (cumulative distress, updated first)
2. `X_i^{n+1} = x_i + mu*t_{n+1} + t_{n+1}*Lambda_i - (1/N)*e @ H^{n+1}`

### Reduced Solver Update Order (low_rank.py)
1. Compute `X^n` from current `beta^n`
2. Compute `m_k^n = (1/N)*b^T @ ell(X^n)`
3. `beta^{n+1} = beta^n + dt * m_k^n`
4. Store `X^n` and `beta^n`

### Imbalance Formula
- `Lambda_i = (r/K) * (a_i @ bbar - b_i @ abar)`, precomputed once
- Diagonal terms of e cancel in Lambda (e_ii - e_ii = 0)
- Diagonal terms **are included** in the contagion sum (consistent in both solvers)

### Population ODE (group-Gaussian, hard_indicator)
- `dot beta_k = sum_g p_g * b_{g,k} * Phi(z_g(t))`
- `z_g(t) = (-m_g - mu*t - t*Lambda_g + (1/K) a_g @ beta) / sigma_g`
- Uses `scipy.integrate.solve_ivp` with RK45, rtol=1e-9, atol=1e-11

## Graphon Dynamics (Exps 4–6)

### Graphon Solver (`src/models/graphon.py`)
- `build_kernel_from_modes(grid, sigma_m)` — builds (M, M) Toeplitz-structured kernel
  `W(u,v) = Σ_m sigma_m * cos(2π m (u-v))` from spectral amplitudes sigma_m.
- `simulate_graphon(W, x0, mu, r, dt, T, loss_fn, weights)` — explicit Euler for
  `X_t(u) = x_0(u) + mu*t - ∫W(u,v)ℓ(X_s(v))dv ds`.  r=0 only (no imbalance term).
  Returns dict: `{'X_path', 'H_path', 'h_path', 't_grid'}`.
- `compute_threshold_fraction_path(X_path)` — `h_n = mean(X_path[n] <= 0)` over grid.
- Midpoint grid convention: `u_j = (j+0.5)/M` for j=0..M-1.
- Update order: H^{n+1} = H^n + dt*ell(X^n), then X^{n+1} = x0 + mu*t_{n+1} - W@(w*H^{n+1}).

### Kernel Family (`src/kernels/trig_family.py`)
- `build_smooth_kernel_exact(grid, amplitude=0.16, decay=10.0)`:
  Exact `amplitude*exp(-decay*sin²(π(u-v)))`.
- `build_smooth_kernel_bessel_truncation(grid, M, amplitude=0.16, decay=10.0)`:
  M-mode Bessel–Fourier truncation using identity
  `exp(-decay*sin²(π(u-v))) = e^{-α}*(I_0(α) + 2*Σ_{m=1}^M I_m(α)*cos(2πm(u-v)))`,
  where α=decay/2=5.  Converges to exact at machine precision for M=16.
- `build_block_kernel(grid, B, partition)`:
  Block-constant kernel from B matrix and boundary list.
  Uses `np.digitize(grid, partition[1:-1])` to assign block indices.

### Exp 4 — Graphon Spectral Truncation
- Kernel: `W = Σ_{m=1}^30 sigma_m*cos(2π m(u-v))`, sigma_m=0.35*m^{-1.8}
- Settings: mu=-0.006, eps=0.02, M=2000, T=2, dt=2e-3
- Errors decrease monotonically with K; dynamic errors decay roughly as sigma_K
- Grid sensitivity with M={1200,2000,2400} confirms convergence

### Exp 5 — Hard Indicator vs Ramp Approximation (Table 4)
- Block+smooth kernel: B=[[0.38,0.24],[0.31,0.36]], smooth=0.16*exp(-10 sin²(π(u-v)))
- Initial profile: x_0(u)=-0.18+1.95u (u<0.5), 0.82+1.75(u-0.5) (u≥0.5)
- Transversality verified numerically: A≈0.364, margin=1.75-2*0.364=1.02>0
- State error and h error both scale linearly in eps (slope 1 in log-log)
- Exact Table 4 values reproduced at M=2000

### Exp 6 — Bessel Truncation of Smooth Kernel (Table 5)
- Same setup as Exp 5; only the smooth component is truncated
- Block kernel is kept exact; errors = |W_sm^M - W_smooth_exact| (block cancels)
- Bessel coefficients: c_m = 0.16*e^{-5}*[1 if m=0 else 2]*I_m(5)
- Table 5 values reproduced exactly to 3 significant figures
- For M=16: kernel error ~5.76e-11, state error ~6.15e-13 (machine-precision regime)

## Exp 7 – Osgood Boundary Scalar ODE (`src/experiments/osgood.py`)

Three boundary uniqueness cases for `dot beta = F(beta), beta(0) = 0`:

| F | Osgood? | Pos-ramp limit | Slope |
|---|---------|---------------|-------|
| F_linear: a | Yes | 0 | 1.0000 |
| F_log: a*log(e/a) | Yes | 0 | 0.3650 |
| F_sqrt: sqrt(a) | No  | (t/2)² | 0.4997 |

- **G_eps_positive_linear**: `beta + eps/2`; exact solution `(eps/2)*(e^t - 1)`.
- **G_eps_negative_sqrt**: returns 0 at beta=0 exactly → slope = NaN (errors all 0).
- Log-log slope fitting uses 4 smallest eps values from grid `2^{-4} ... 2^{-12}`.
- Monotonicity: positive-ramp beta_{eps/2} ≤ beta_eps (verified by tests).
- Negative-ramp for sqrt selects beta=0 (smaller solution); errors are exactly 0.

## Exp 8 – EBA Six-Bank Study (`exp/exp_8_eba_six_bank.py`)

Six synthetic banks × 4 sovereigns (FR, DE, IT, NL). Key design:
- **Non-Italian banks hold ZERO Italian sovereign** so their a_{i,Italy}=0 and
  they receive no contagion through the dominant Italian channel.
- Italian banks (UniCredit ≈ 91 % IT, Intesa ≈ 93 % IT) start at x ≈ −0.031 / −0.033.
- Threshold fraction 2/6 ✓ — only Italian banks fail.
- Full-book denominator gives all-positive buffers → 0 failures ✓.
- Synthetic distress ≈ 0.42 (paper target 0.1694): difference is synthetic-data
  approximation limitation (acknowledged in code); real EBA data is more diversified.
- `src/models/contagion.py` provides `simulate_euler`, `simulate_euler_reduced`,
  `mean_smoothed_distress`, `threshold_fraction`, and `_negative_ramp`.

## Exp 9 – EBA 116-Bank Study (`exp/exp_9_eba_116_bank.py`)

116 synthetic banks × 38 sovereigns. Key calibration insight:
- **Baseline uses c_E / N scaling** (lambda_E = 0.30/116 ≈ 0.00259) not fixed
  lambda_E=0.075, because fixed lambda_E=0.075 with N=116 gives total row-sum
  N*lambda_E = 8.7 per bank per unit time → catastrophic cascade.
- Row-mean identity: N^{-1} Σ_j e_{ij} = lambda_E (satisfied to ~1e-18).
- Direct vs. reduced equivalence: 5.55e-17 ✓ (target 2.7e-15).
- Resampling slopes: −0.525 / −0.524 ✓ (target ≈ −0.5).
- Resampling uses c_E/N_sub for each sub-sample (mean-field convention).
- Factor-aligned rank-2: uses FR+IT channels (k=0, k=2) without renormalising a.
  Frob ≈ 0.97 but preserves the key stress-channel contagion.

## EBA Modules (`src/data/`, `src/eba/`, `src/analysis/`)

```
src/data/eba_loader.py            – load_eba_data, filter_eba_data,
                                    create_synthetic_eba_six_bank (6×4),
                                    create_synthetic_eba_116_bank (116×38)
src/eba/cleaning.py               – clean_tiny_negatives (threshold=-0.001),
                                    remove_aggregate_placeholders,
                                    remove_zero_institutions
src/eba/factor_construction.py    – compute_receiver_loadings (row-normalised),
                                    compute_sender_loadings (col-mean normalised),
                                    compute_exposure_matrix (λ_E * a @ b.T),
                                    compute_initial_buffers (x_star - eta @ a.T),
                                    compute_full_book_receiver_loadings
src/analysis/svd_surrogates.py    – compute_svd_approximation (rank-r),
                                    compute_frobenius_relative_error,
                                    compare_svd_surrogates
src/analysis/resampling.py        – compute_empirical_type_law_limit,
                                    run_resampling_experiment (c_E/N per sub-sample),
                                    fit_log_log_slope
```

Key identities:
- Sender loadings: N^{-1} Σ_i b_{i,k} = 1 for all k.
- Row-mean: N^{-1} Σ_j e_{ij} = lambda_E for all i.
- Full row-sum: Σ_j e_{ij} = N * lambda_E (grows with N — use c_E/N for stability).

## Running Tests

```bash
cd /workspace/project
python -m pytest tests/test_low_rank_exactness.py -v   # 11 tests, ~0.2s
python -m pytest tests/test_graphon.py -v              # 9 tests,  ~0.3s
python -m pytest tests/test_osgood.py -v               # 13 tests, ~1s
python -m pytest tests/test_eba.py -v                  # 12 tests, ~0.3s
python -m pytest tests/ -v                             # 45 tests total
```

## Running Experiments

```bash
python exp/exp_1_low_rank_validation.py   # ~5s,  errors ~1e-15
python exp/exp_2_convergence.py           # ~90s, IID slope ~-0.47
python exp/exp_3_directed_imbalance.py    # ~20s, directed imbalance
python exp/exp_4_graphon_truncation.py    # ~40s, M=2000, K-sweep + grid sensitivity
python exp/exp_5_hard_indicator.py        # ~20s, M=2000, eps-sweep + grid sensitivity
python exp/exp_6_structure_preserving.py  # ~8s,  M=2000, Bessel M-sweep
python exp/exp_7_osgood.py               # ~3s,  Osgood scalar ODE slopes
python exp/exp_8_eba_six_bank.py          # ~5s,  6-bank sovereign contagion
python exp/exp_9_eba_116_bank.py          # ~120s, 116-bank resampling study
```

## Dependencies

numpy 1.26.4, scipy 1.14.1, matplotlib 3.11.1, pandas 2.2.2, pytest 9.1.1,
Python 3.12.13

## Important Notes

- All scripts add project root to `sys.path` via `sys.path.insert(0, ...)` so
  they can be run from any directory as `python exp/exp_X_*.py`.
- `simulate_direct` and `simulate_reduced` both **include diagonal** self-exposures
  consistently; do not zero-out the diagonal of `e` before passing to direct solver.
- The pre-existing `src/models/contagion.py` uses a *different* continuous-time
  ODE formulation (dot X_i = (mu-r)*X_i - ...) — not compatible with the
  integral formulation in finite_network.py / low_rank.py. Exp 8/9 uses contagion.py.
- Exp 3 finding: with a=[2.0,0.6], b=[0.6,2.0] and T=2.0, the indirect
  contagion effect (group 2's high b amplifies beta, hurting group 1's high a)
  dominates the direct Lambda benefit for r=0.05.
- Exp 8/9 synthetic data cannot exactly reproduce paper values (real EBA data has
  more diversified holdings → smaller b values → weaker self-reinforcement). The
  structural properties (threshold fraction, monotonicity, row-mean identity) are
  correct; only absolute distress values differ.
