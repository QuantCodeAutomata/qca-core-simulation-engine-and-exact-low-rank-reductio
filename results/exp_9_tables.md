# Experiment 9 – EBA 116-bank results

## Baseline statistics

| Metric | Value | Target |
|--------|-------|--------|
| Direct vs. reduced max diff | 5.55e-17 | ~2.7e-15 |
| Terminal mean distress (c_E/N) | 0.0453 | ~0.0246 |
| Threshold fraction (c_E/N) | 0.0517 | 4/116≈0.0345 |
| Terminal mean distress (fixed λ_E=0.075) | 6.1828 | — |
| Time-step halving max change | 2.52e-05 | ~2.3e-6 |

## SVD compression

| Rank | Frob. rel. error | Mean distress | Max path gap |
|------|------------------|---------------|--------------|
| 1 | 0.9810 | 0.0018 | 8.7471e-01 |
| 2 | 0.9642 | 0.0019 | 8.7386e-01 |
| 4 | 0.9314 | 0.0417 | 1.6693e-01 |
| 8 | 0.8650 | 0.0426 | 1.7235e-01 |
| 16 | 0.7258 | 0.0433 | 1.6492e-01 |
| 38 | 0.0000 | 0.0453 | 2.2204e-16 |
| FA-rank2 | 0.9692 | 0.0452 | 3.7024e-02 |

## Resampling convergence

| N | Mean loss error | Mean threshold error |
|---|-----------------|----------------------|
| 8 | 0.0624 | 0.0691 |
| 16 | 0.0433 | 0.0480 |
| 32 | 0.0307 | 0.0345 |
| 64 | 0.0205 | 0.0230 |
| 128 | 0.0132 | 0.0146 |
| 256 | 0.0107 | 0.0118 |
| 512 | 0.0070 | 0.0079 |

Fitted log-log slope (loss): **-0.5254** (target ≈ −0.5)
Fitted log-log slope (threshold): **-0.5239** (target ≈ −0.5)
