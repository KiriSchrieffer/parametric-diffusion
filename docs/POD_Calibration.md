# POD–Galerkin calibration

Run `python -m experiments.calibrate_pod` from the repository root to regenerate the [training snapshots and calibration CSVs](../results/pod) and this report. This run used Python 3.12.14, NumPy 2.3.5, and SciPy 1.17.0.

## Setup

On the [verified grid](FOM_Verification.md) with $N=256$ and $h=1/256$, the 21 full-order interior solutions at $\mu_j=j/40$ for $j=0,\ldots,20$ form a $255\times21$ snapshot matrix. A single thin SVD of the uncentered matrix supplies the first $k$ left singular vectors for each basis, with $k=2,4,8$.

For each calibration midpoint $\mu_j=(j+0.5)/40$ with $j=0,\ldots,19$, the ROM solves $(V_k^\top A_h V_k)c=V_k^\top b$ using the FOM's banded operator and unit forcing. It reconstructs $u_k$ from $V_kc$ and pads the two zero boundary values. One same-grid full-order solution $u_h$ per midpoint is shared across the three bases to measure $e_h=\sqrt{h}\|u_h-u_k\|_2$.

## Calibration errors

| $k$ | Median $e_h$ | Maximum $e_h$ | $\mu$ at maximum |
| --- | --- | --- | --- |
| 2 | 7.326307e-05 | 1.475848e-04 | 0.0125 |
| 4 | 1.965241e-07 | 3.211170e-07 | 0.4375 |
| 8 | 2.543101e-12 | 6.235820e-12 | 0.4875 |

The reduction factors divide the error statistic at the smaller dimension by the corresponding statistic at the larger dimension.

| Dimension change | Median error reduction | Maximum error reduction | Points improved |
| --- | --- | --- | --- |
| 2 → 4 | 372.8 | 459.6 | 20/20 |
| 4 → 8 | 77,277.3 | 51,495.6 | 20/20 |

These errors measure reduction on the fixed grid. The quarter points within the training interval and the points outside it are reserved for the final evaluation.

## Numerical checks

All reconstructed endpoints were exactly zero. The largest $\|V_k^\top V_k-I\|_\infty$ was 1.432e-15. The largest $\|V_k^\top(b-A_h V_kc)\|_2$ was 4.505e-12, within the roundoff tolerance scaled by $\|b\|_2+\|A_h\|_1\|V_kc\|_2$.
