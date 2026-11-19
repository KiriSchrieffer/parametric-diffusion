# POD–Galerkin test evaluation

## Method and results

We built a $k=4$ POD–Galerkin model for the steady diffusion problem $-(a u')'=1$ on $(0,1)$ with homogeneous Dirichlet boundaries and $a(x;\mu)=1+\mu\sin(2\pi x)$. A single thin SVD of 21 uncentered full-order interior snapshots in $[0,0.5]$ supplied the basis on a uniform grid with $N=256$ subintervals, $h=1/256$, and 255 interior nodes. The absolute discrete error $e_h=\sqrt{h}\|u_\mathrm{FOM}-u_\mathrm{ROM}\|_2$ compares the ROM with the FOM on the same grid. Among 20 in-range holdout points, the maximum was $3.309682\times 10^{-7}$ at $\mu=0.00625$. Among 20 out-of-range points, the maximum was $9.448173\times 10^{-4}$ at $\mu=0.9$, 2,854.7 times the in-range maximum. These maxima describe the sampled points.

## Residual upper bound

Since every face coefficient is at least $1-\mu$, the banded operator satisfies $A_h(\mu)\succeq(1-\mu)L_h$, where $L_h$ is the discrete Dirichlet Laplacian. Its smallest eigenvalue is $4h^{-2}\sin^2(\pi h/2)$, giving the lower bound $\alpha_h=(1-\mu)4h^{-2}\sin^2(\pi h/2)$ for $A_h$. Using the full interior residual $r=b-A_hu_\mathrm{ROM}$ gives $\rho_h=\sqrt{h}\|r\|_2$ and $e_h\le\Delta=\rho_h/\alpha_h$ in exact arithmetic.

| $k$ | Calibration points covered | Maximum calibration $e_h$ | $\mu$ at maximum |
| --- | --- | --- | --- |
| 2 | 20/20 | 1.475848e-04 | 0.0125 |
| 4 | 20/20 | 3.211170e-07 | 0.4375 |
| 8 | 20/20 | 6.235820e-12 | 0.4875 |

The largest absolute difference from the D3–D4 calibration errors was 0.000e+00. The bound covered 40/40 test points. The figure shows the verified bound alongside the measured test error and the frozen tolerance $\tau=10^{-4}$.

## Reproduction

Run `python -m experiments.evaluate_pod` from the repository root. This run used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, and Matplotlib 3.10.8. The signed differences archive stores `u_fom_minus_u_rom` with test cases as rows and all $N+1$ grid nodes as columns, alongside `mu`, `split`, and `x`.

- [Frozen configuration](../experiments/pod_evaluation.json)
- [Calibration upper bounds](../results/pod/evaluation/calibration_bounds.csv)
- [Test point metrics](../results/pod/evaluation/test_errors.csv)
- [Signed nodal differences](../results/pod/evaluation/test_node_differences.npz)
- [Test error figure](../results/pod/evaluation/test_error.pdf)
