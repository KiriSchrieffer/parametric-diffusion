# Spectral error bounds for parametric diffusion

[Project home](../README.md) · [Derivation](#spectral-bound) · [One parameter](#one-parameter) · [Two parameters](#two-parameters) · [Online timings](#online-timings) · [Reproduction](#reproduction)

**How much spectral information does a reliable fallback decision need?** On the finest two-parameter grid, computing the smallest eigenvalue cut the median bound-to-error ratio from 79.98 to 37.17 without changing a single decision. The missing information was the direction of the residual. I tested a bound that resolves its first eight eigenmode components and derived a perturbation correction to reuse that information across queries. Reuse avoided **23,773 of 40,017 unnecessary full solves** without an online eigensolve.

All data and code links below refer to the [fixed study snapshot](https://github.com/KiriSchrieffer/parametric-diffusion/tree/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827). The [original spectral note](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/docs/Spectral_Residual_Bounds.md) develops the one-parameter case.

## The decision

For $\mu_1,\mu_2\ge 0$ and $\mu_1+\mu_2\le 0.9$, consider

$$
-(a u')'=1 \quad (0<x<1), \qquad u(0)=u(1)=0,
$$

$$
a(x;\mu)=1+\mu_1\sin(2\pi x)+\mu_2\sin(4\pi x).
$$

The one-parameter problem sets $\mu_2=0$. On $N$ intervals of width $h=1/N$, let $D$ take forward differences divided by $h$ after extending the $N-1$ interior values by zero at both ends. With $a_\mu$ sampled at face midpoints, the full solution satisfies $A_\mu u_h=b$, where $A_\mu=D^\top\operatorname{diag}(a_\mu)D$ and $b$ is the vector of ones.

I formed a proper orthogonal decomposition (POD) basis $V_k$ from the first $k$ left singular vectors of the training snapshots. The Galerkin approximation, residual and absolute discrete $L^2$ error are

$$
(V_k^\top A_\mu V_k)y=V_k^\top b,\qquad u_k=V_k y,\qquad r=b-A_\mu u_k,
$$

$$
\rho=\sqrt{h} \lVert r\rVert_2,\qquad e=\sqrt{h} \lVert u_h-u_k\rVert_2.
$$

The reference is a direct solve on the **same grid**. This measures reduction error and leaves the PDE discretization error separate.

Accept $u_k$ if the analytic bound $B_0\le\tau$. Otherwise try a second bound $B$. Fall back to the full solve exactly when $B_{\mathrm{eff}}=\min(B_0,B)\gt\tau$. The audit uses the full solution to classify decisions, even for accepted cases. An **unnecessary fallback** under the baseline has $B_0\gt\tau$ and $e\le\tau$. A **false acceptance** has $B_{\mathrm{eff}}\le\tau$ and $e\gt\tau$. The online policy never needs $e$.

## Spectral bound

Write $c_\mu=1-\mu_1-\mu_2$ and $\ell_1=4h^{-2}\sin^2(\pi h/2)$, the smallest eigenvalue of $D^\top D$. Since $A_\mu\succeq c_\mu D^\top D$, it is positive definite. Let $(\lambda_j,q_j)$ be its eigenpairs in increasing eigenvalue order, with Euclidean orthonormal eigenvectors. Expanding $A_\mu(u_h-u_k)=r$ gives

$$
e^2=h\sum_{j=1}^{N-1}\frac{\lvert q_j^\top r\rvert^2}{\lambda_j^2},
\qquad e\le\frac{\rho}{\lambda_1}\le\frac{\rho}{c_\mu\ell_1}=B_0 .
$$

Both scalar estimates assign every component the worst amplification. For example, if $r$ is parallel to $q_9$, then $e=\rho/\lambda_9$ and the scalar bound $\rho/\lambda_1$ overestimates the error by a factor of $\lambda_9/\lambda_1$. Galerkin orthogonality gives $V_k^\top r=0$, but it does not determine the projections $q_j^\top r$.

### Eight modes and the tail

At a parameter $\nu$, use the eigenpairs of $A_\nu$ with the **current** residual $r$ from $\mu$. Set $Q=[q_1,\ldots,q_8]$. Orthogonality and $\lambda_j\ge\lambda_9$ for $j\ge9$ imply

$$
h\lVert A_\nu^{-1}r\rVert_2^2\le d^2
=h\left(\sum_{j=1}^{8}\frac{\lvert q_j^\top r\rvert^2}{\lambda_j^2}
+\frac{\lVert(I-QQ^\top)r\rVert_2^2}{\lambda_9^2}\right).
$$

Recomputing at $\nu=\mu$ gives $B=d\le\rho/\lambda_1(A_\mu)$. Reuse chooses the nearest precomputed parameter (anchor) in the $\ell^1$ norm. In that case $d$ bounds the response at the anchor, so transferring it to $\mu$ requires a correction.

### Perturbation correction

Let $w=A_\nu^{-1}r$, $z=A_\mu^{-1}r-w$ and $\delta=\lVert\mu-\nu\rVert_1$. The face coefficients differ by at most $\delta$. Testing $A_\mu z=(A_\nu-A_\mu)w$ against $z$ in the energy norm $\lVert v\rVert_A^2=v^\top A v$ gives

$$
\lVert z\rVert_{A_\mu}^2
\le \delta\lVert Dz\rVert_2\lVert Dw\rVert_2
\le \frac{\delta}{\sqrt{c_\mu c_\nu}}
\lVert z\rVert_{A_\mu}\lVert w\rVert_{A_\nu}.
$$

Now $h\lVert w\rVert_{A_\nu}^2=h r^\top w\le\rho d$ and $\lVert z\rVert_2\le\lVert z\rVert_{A_\mu}/\sqrt{c_\mu\ell_1}$. The triangle inequality yields

$$
e\le \sqrt{h} (\lVert w\rVert_2+\lVert z\rVert_2)
\le d+\frac{\delta\sqrt{\rho d}}{c_\mu\sqrt{\ell_1 c_\nu}}=B_{\mathrm{reuse}}.
$$

The correction vanishes at the anchor. The [implementation](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/experiments/two_parameter/model.py) uses QR factorizations to represent $\sqrt{h} r$ in a fixed basis and precompute the weighted projections. Online, a small matrix product and a norm give $d$ without forming $w$ or solving an eigenproblem. The [modal routine](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/parametric_diffusion/spectral_bound.py) uses the ninth eigenvalue only for the tail. The two-parameter audit computes 17 eigenpairs together to compare 4, 8 and 16 retained modes.

## One parameter

The [fixed protocol](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/experiments/spectral_evaluation.json) uses $k=4$ POD vectors, $m=8$ retained eigenmodes and $\tau=10^{-4}$. Each grid has its own POD basis from 21 snapshots at $j/40$ for $j=0,\ldots,20$ and spectra at 10 anchors spaced by 0.1 from 0 to 0.9.

The original 40 development cases split evenly between $[0,0.5]$ and $(0.5,0.9]$. For validation I divided each interval into 100 equal strata and took the point one third of the way through each stratum. These [200 values](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/results/pod/spectral/parameters.csv) exclude all training, calibration, development and anchor points. The same values appear on each grid, giving 600 grid–parameter cases.

| Sample | $N$ | Queries | Analytic calls | Required ($e\gt\tau$) | Calls with reuse | Unnecessary calls avoided |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 256 | 40 | 20 | 8 | 10 | 10 / 12 |
| Holdout | 256 | 200 | 98 | 36 | 47 | 51 / 62 |
| Holdout | 512 | 200 | 98 | 36 | 47 | 51 / 62 |
| Holdout | 1,024 | 200 | 98 | 36 | 47 | 51 / 62 |

On each validation grid the denominator is $98-36=62$ and the numerator is $98-47=51$. All 51 savings occur outside the training interval. Computing just $\lambda_1$ avoided 4 of 62, while recomputing eight modes avoided 59 of 62.

[Decision counts by split](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/results/pod/spectral/decision_counts.csv) · [Pointwise measurements](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/results/pod/spectral/pointwise.csv) · [Evaluation code](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/experiments/evaluate_spectral.py)

## Two parameters

I trained on 66 pairs with spacing 0.05 in the triangle $\mu_1+\mu_2\le0.5$. The 55 spectral anchors have spacing 0.1 across the larger triangle up to 0.9. The [sampling protocol](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/experiments/two_parameter/protocol.json) uses seed 20261208 and draws 51,200 pairs uniformly by area in each of the inner and outer regions, excluding training points and anchors. The overall results reflect this equal allocation.

On the finest grid ($N=16{,}384$, $k=4$, $\tau=10^{-4}$), all 102,400 queries triggered the analytic fallback. Only 62,383 reduced solutions exceeded tolerance. The denominator for the fraction avoided is therefore **102,400 − 62,383 = 40,017**. The table counts the solves each policy would request for the same reduced solutions. It excludes reference solves used for the audit.

| Bound | Median effective bound / error | Full solves | Unnecessary solves left | Unnecessary solves avoided |
| --- | ---: | ---: | ---: | ---: |
| Analytic scalar | 79.98 | 102,400 | 40,017 | 0 (0.0%) |
| Computed first eigenvalue | 37.17 | 102,400 | 40,017 | 0 (0.0%) |
| Eight recomputed modes | 1.02 | 62,786 | 403 | 39,614 (99.0%) |
| Eight reused modes | 1.94 | 78,627 | 16,244 | 23,773 (59.4%) |

The median measures tightness over cases with $e\gt 10^{-12}$. The [two-parameter summary](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/experiments/two_parameter/summarize.py) uses $B_{\mathrm{eff}}/e$ and the one-parameter archive reports the raw candidate ratio $B/e$. A tighter bound avoids a solve only when it crosses the tolerance.

**Extrapolation limits the savings.** Outside the training triangle, 50,948 of 51,200 rank-four solutions exceeded tolerance. Reuse avoided just 7 of the 252 unnecessary calls there and 23,766 inside. Increasing the POD rank to eight reduced the outside failure count to 31,591. Improving the approximation and tightening its bound address different sources of cost. Adaptive snapshot selection remains a question for future work.

**Numerical scope.** The inequalities hold in exact arithmetic. The double-precision audits observed zero false acceptances and zero bound violations for the cases in these tables. The two-parameter audit also checked the full solution by independent discrete flux integration and the residual by direct assembly. These checks do not provide rigorous enclosures for floating-point eigenpairs or guarantee coverage at untested points.

[Counts and ratios](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/results/two_parameter/scientific_counts.csv) · [Finest-grid arrays](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/results/two_parameter/pointwise_N16384.npz) · [Numerical checks](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/results/two_parameter/numerical_audit.csv)

## Online timings

The [two-parameter timer](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/experiments/two_parameter/online.py) uses the first 2,048 pairs, balanced across regions, with $k=4$ and $\tau=10^{-4}$. On [host A](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/results/two_parameter/host_A.json), one logical CPU ran two warm-up passes and nine measured passes per method and grid. Each pass shuffled the queries and rotated method order. Entries are median wall times in **milliseconds per batch**. Percentage changes use $100(T_{\mathrm{reuse}}/T_{\mathrm{baseline}}-1)$, with negative values indicating less time.

| $N$ | Direct solves | Analytic fallback | Reuse | vs. analytic | vs. direct |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 51.57 | 77.96 | 87.47 | +12.2% | +69.6% |
| 4,096 | 133.30 | 160.72 | 155.54 | −3.2% | +16.7% |
| 16,384 | 535.47 | 581.22 | 509.26 | −12.4% | −4.9% |

Direct solves always use the banded solver. The other policies pay for the reduced solve and checks, then reconstruct the accepted vector or perform the full solve. The timer excludes POD construction, anchor spectra, other setup and reference audits. On the coarsest grid the extra checks cost more than the solves they saved. These host-specific online times do not establish a total saving after setup.

The [81 timing records](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/results/two_parameter/online_timing.csv) contain no standalone timing for the first eigenvalue or recomputed modes. Their decision counts alone cannot establish a speedup. The separate [one-parameter benchmark](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/results/pod/spectral/timing_summary.csv) includes recomputed modes, with two warm-ups and 24 measured passes of 200 queries per grid. It records setup separately and does not time the first-eigenvalue check on its own.

## Reproduction

Start in a fresh directory with Git and an activated Python 3.12 environment. Fetch the study by its full commit ID. The tests compare the implementation with small dense systems and check the sampling and modal bounds.

```sh
git init diffusion-audit
cd diffusion-audit
git fetch --depth=1 https://github.com/KiriSchrieffer/parametric-diffusion.git 2e501fc387aeb0ccb6a0a2a22d04fe99354fe827
git checkout --detach FETCH_HEAD
python -m pip install -r experiments/two_parameter/requirements.txt
python -m unittest discover -s tests
```

Run this Python block from `diffusion-audit` to recount the two-parameter decisions from the archived arrays and recompute the batch medians from the timing CSV.

```python
import csv
from pathlib import Path
from statistics import median
import numpy as np

root = Path("results/two_parameter")
with np.load(root / "pointwise_N16384.npz") as data:
    i = list(data["pod_rank"]).index(4)
    x = dict(zip(data["fields"], data["values"][:, i, :].T))
tau = 1e-4
unnecessary = (x["analytic"] > tau) & (x["error"] <= tau)
print(int(unnecessary.sum()))  # 40017
for key in ("lambda_min", "local8", "reuse8"):
    print(key, int((unnecessary & (x[key] <= tau)).sum()))  # 0, 39614, 23773

with (root / "online_timing.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
for n in ("1024", "4096", "16384"):
    for method in ("fom", "analytic", "reuse8"):
        times = [float(r["elapsed_s"]) for r in rows
                 if r["N"] == n and r["method"] == method]
        assert len(times) == 9
        print(n, method, round(1000 * median(times), 2))
```

To regenerate the single-parameter audit and check the two-parameter solver on the $\mu_2=0$ axis, use fresh output paths outside the checkout.

```sh
python -m experiments.evaluate_spectral --output-dir ../single-replay
python experiments/two_parameter/calibrate.py regression ../regression.json
```

In `../single-replay/decision_counts.csv`, compare the `total` rows for `analytic` and `reused_modes`. The regression should report zero mismatched decisions on all three grids. Floating-point values and timings can vary by platform. The [full experiment instructions](https://github.com/KiriSchrieffer/parametric-diffusion/blob/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827/experiments/two_parameter/README.md) cover regenerating the two-parameter data and benchmarking on the original hardware configuration.
