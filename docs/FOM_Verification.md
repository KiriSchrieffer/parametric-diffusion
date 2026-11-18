# Full-order solver verification

Run `python -m experiments.verify_fom` from the repository root with the dependencies in `requirements.txt`. The command regenerates this report from the measured CSVs in [results/fom](../results/fom). This run used Python 3.12.14, NumPy 2.3.5, and SciPy 1.17.0.

The grid has $N$ equal subintervals with $h=1/N$. The solver uses midpoint coefficients in the flux $q_{i+1/2}=a(x_{i+1/2};\mu)(u_{i+1}-u_i)/h$ and enforces $-(q_{i+1/2}-q_{i-1/2})/h=1$ at the interior nodes. This gives a tridiagonal operator scaled by $h^{-2}$, solved in banded form with zero boundary values.

## Constant coefficient

For $\mu=0$, the centered second difference differentiates the quadratic $x(1-x)/2$ exactly at the nodes. This quadratic also satisfies the imposed boundary values, so the measured errors are at the scale of floating-point roundoff. Nonzero parameters expose the truncation error needed to estimate an order of convergence.

| $N$ | $h$ | $u_h(0)$ | $u_h(1)$ | $E_\infty$ |
| --- | --- | --- | --- | --- |
| 64 | 0.015625 | 0.0 | 0.0 | 1.193490e-15 |
| 128 | 0.0078125 | 0.0 | 0.0 | 1.193490e-15 |
| 256 | 0.00390625 | 0.0 | 0.0 | 4.440892e-15 |
| 512 | 0.001953125 | 0.0 | 0.0 | 9.936496e-15 |

## Grid convergence

From $a u'=C-x$ and the two zero boundary values, $C$ is the ratio of the integrals of $s/a(s;\mu)$ and $1/a(s;\mu)$ over $[0,1]$. SciPy's adaptive quadrature evaluates both integrals and integrates $(C-s)/a(s;\mu)$ from $0$ to each node to obtain $u_\mathrm{ref}$. With $e_i=u_h(x_i)-u_\mathrm{ref}(x_i)$, the errors are $E_h=\sqrt{h\sum_{i=0}^N e_i^2}$ and $E_\infty=\max_i |e_i|$. The observed order is $p=\log_2(E_{h,\mathrm{coarse}}/E_{h,\mathrm{fine}})$.

| $\mu$ | $N$ | $h$ | $E_h$ | $E_\infty$ | $p$ |
| --- | --- | --- | --- | --- | --- |
| 0.4 | 64 | 0.015625 | 8.303571e-06 | 1.281383e-05 | — |
| 0.4 | 128 | 0.0078125 | 2.075507e-06 | 3.204944e-06 | 2.00027 |
| 0.4 | 256 | 0.00390625 | 5.188526e-07 | 8.012402e-07 | 2.00007 |
| 0.4 | 512 | 0.001953125 | 1.297116e-07 | 2.003103e-07 | 2.00002 |
| 0.85 | 64 | 0.015625 | 3.097557e-05 | 6.563709e-05 | — |
| 0.85 | 128 | 0.0078125 | 7.739017e-06 | 1.646363e-05 | 2.00091 |
| 0.85 | 256 | 0.00390625 | 1.934454e-06 | 4.120930e-06 | 2.00022 |
| 0.85 | 512 | 0.001953125 | 4.835948e-07 | 1.030368e-06 | 2.00006 |

The observed orders span 2.00002 to 2.00091. Both parameters exhibit second-order convergence.

### Reference sensitivity

The tolerance pairs are (`epsabs`, `epsrel`). The changes in the reference are measured in the two error norms on the finest grid. Each change is at most 2.77e-10 of the measured FOM error in the corresponding norm.

| $\mu$ | $N$ | Baseline tolerance pair | Tightened tolerance pair | $\delta_h$ | $\delta_\infty$ |
| --- | --- | --- | --- | --- | --- |
| 0.4 | 512 | 1e-12, 1e-12 | 2e-14, 2e-14 | 6.992894e-18 | 5.551115e-17 |
| 0.85 | 512 | 1e-12, 1e-12 | 2e-14, 2e-14 | 9.008996e-18 | 6.245005e-17 |

## POD working grid

Use **$N=256$** (255 interior unknowns). It is the coarsest tested grid where both measured norms are at most 1e-05 at both parameters, using one tenth of the planned ROM tolerance (1e-04) as a heuristic margin. The larger sampled $E_h$ on this grid is 1.934454e-06, or 1.9% of that tolerance. Doubling to $N=512$ reduces the measured errors by factors from 3.9995 to 4.0002.

These are FOM discretization errors against the continuous reference at the sampled parameters. The planned ROM tolerance applies to the reduced solution's error against the FOM on the selected grid.
