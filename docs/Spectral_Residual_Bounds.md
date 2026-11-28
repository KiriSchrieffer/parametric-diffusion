# Low-mode residual bounds for parametric diffusion

The reused-mode check prevented 51 of 62 conservative full-order fallbacks on each of the three grids. The test combined 200 independent parameter values with $N=256,512,1024$. Each grid had 98 full-order calls with the analytic bound, 39 with the per-parameter modal check, and 47 with mode reuse. The 600 grid–parameter cases yielded zero bound violations and zero false acceptances for the reported methods. [Pointwise audit](../results/pod/spectral/pointwise.csv) · [Counts by grid and split](../results/pod/spectral/decision_counts.csv) · [Research brief](Spectral_Residual_Brief.pdf)

## Discrete problem and modal bound

The benchmark solves $-(a u')'=1$ on $(0,1)$ with homogeneous Dirichlet data and $a(x;\mu)=1+\mu\sin(2\pi x)$, $0\le\mu\le 0.9$. Let $h=1/N$ and let $D$ take the $N$ face differences, divided by $h$, of an interior vector extended by zero at both ends. The conservative finite-difference matrix is

$$
A_h(\mu)=D^\top\operatorname{diag}\!\left(1+\mu\sin(2\pi x_{i+1/2})\right)D.
$$

It is symmetric positive definite. Write $L_h=D^\top D$ and $\ell_j=4h^{-2}\sin^2(j\pi h/2)$ for its constant-coefficient eigenvalues, in ascending order. Then $A_h(\mu)\succeq (1-\mu)L_h$, so $\lambda_j(A_h(\mu))\ge (1-\mu)\ell_j$ by the min–max principle. Let $\alpha_h(\mu)=(1-\mu)\ell_1$. [Eigenvalue monotonicity](https://nhigham.com/2021/03/09/eigenvalue-inequalities-for-hermitian-matrices/)

For the Galerkin approximation $u_r=Vc$, define $r=b-A_h(\mu)u_r$, $\rho_h=\sqrt h\|r\|_2$, and $e_h=\sqrt h\|u_h-u_r\|_2$. If $A_h(\mu)q_j=\lambda_j q_j$ with Euclidean orthonormal $q_j$, the equation $A_h(\mu)(u_h-u_r)=r$ gives

$$
e_h^2=h\sum_{j=1}^{N-1}\frac{|q_j^\top r|^2}{\lambda_j^2}.
$$

Let $Q_m=[q_1,\ldots,q_m]$ and choose $0<\beta_{m+1}\le \lambda_{m+1}$. Since every omitted eigenvalue is at least $\beta_{m+1}$, orthogonality gives the bound

$$
e_h\le D_m(\mu;r)=
\sqrt{h\left(\sum_{j=1}^{m}\frac{|q_j^\top r|^2}{\lambda_j^2}
+\frac{\|(I-Q_m Q_m^\top)r\|_2^2}{\beta_{m+1}^2}\right)}.
$$

The per-parameter modal comparison takes $\beta_{m+1}=\lambda_{m+1}$. The analytic-tail comparison takes $(1-\mu)\ell_{m+1}$. The scalar references are the original $\rho_h/\alpha_h(\mu)$ and the smallest-eigenvalue comparison $\rho_h/\lambda_1$. With the actual $\lambda_{m+1}$, $D_m\le\rho_h/\lambda_1$ because each term receives a weight at most $1/\lambda_1^2$. The experiment computes the lowest $m+1$ eigenpairs from the symmetric tridiagonal bands. [SciPy selection by index](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.linalg.eigh_tridiagonal.html)

## Reuse of modes at nearby parameters

Use the current residual $r$ with the eigensystem of an anchor $\nu$, taking $d=D_m(\nu;r)$ with $\beta_{m+1}=\lambda_{m+1}(A_h(\nu))$. Let $w=A_h(\nu)^{-1}r$ and $z=A_h(\mu)^{-1}r-w$. Then $A_h(\mu)z=(A_h(\nu)-A_h(\mu))w$. Write $\|v\|_A=\sqrt{v^\top A v}$ for the energy norm. The difference of the two face coefficients is bounded in absolute value by $|\mu-\nu|$, so

$$
\|z\|_{A_h(\mu)}^2
\le |\mu-\nu|\|Dz\|_2\|Dw\|_2
\le \frac{|\mu-\nu|}{\sqrt{(1-\mu)(1-\nu)}}
\|z\|_{A_h(\mu)}\|w\|_{A_h(\nu)}.
$$

Use $\|z\|_2\le\|z\|_{A_h(\mu)}/\sqrt{\alpha_h(\mu)}$ and
$\|w\|_{A_h(\nu)}^2=r^\top w\le\|r\|_2\|w\|_2$. Since $\sqrt h\|w\|_2\le d$, the triangle inequality yields

$$
e_h\le d+
\frac{|\mu-\nu|}{\sqrt{\alpha_h(\mu)(1-\mu)(1-\nu)}}\sqrt{\rho_h d}.
$$

The transfer term vanishes at the anchor. The policy chooses the nearest anchor, breaking ties toward the lower parameter. It first tests the original bound, then applies the new check to queries that would otherwise fall back.

### Compact online evaluation

Write $A_h(\mu)=A_0+\mu A_1$, precompute $V^\top A_0V$, $V^\top A_1V$, and $V^\top b$, and take a thin QR factorization

$$
[b,-A_0V,-A_1V]=UR,\qquad
s=\sqrt h R[1,c^\top,\mu c^\top]^\top.
$$

Thus $\sqrt h\,r=Us$ and $\rho_h=\|s\|_2$. There are at most $2k+1=9$ residual coordinates for $k=4$. At each anchor, precompute a factor for the stacked map

$$
\begin{bmatrix}
\Lambda_m^{-1} Q_m^\top U\\
\beta_{m+1}^{-1}(I-Q_mQ_m^\top)U
\end{bmatrix}.
$$

The norm of that map applied to $s$ is $d$. QR compresses the factor and evaluates the tail as a norm, avoiding subtraction of two squared norms. The additional online check uses a small matrix product and a scalar correction. Reconstruction of the returned nodal solution and a tridiagonal solve on fallback both enter the timing.

## Experiment and numerical verification

The frozen base is commit `bfcce0875651f42519e58cc469e3ad5c10323c2d`. Each grid uses a new SVD of the same 21 training parameters $\mu_j=j/40$, $j=0,\ldots,20$, with $k=4$, $m=8$, and absolute tolerance $\tau=10^{-4}$. The ten anchors are $0,0.1,\ldots,0.9$. The original 40 cases form the development set at $N=256$. A fresh run matched all original analytic decisions. With those cases, substituting $\lambda_1$ recovered 1 of 12 conservative fallbacks, four local modes recovered 8, eight local modes recovered 12, and eight reused modes recovered 10. [Frozen configuration](../experiments/spectral_evaluation.json) · [Legacy minimum-eigenvalue diagnostic](https://github.com/KiriSchrieffer/parametric-diffusion/blob/offline-eigenvalue-diagnostic/results/pod/eigenvalue_diagnostic/test_eigenvalue_bounds.csv)

The holdout contains one parameter at the one-third position inside each of 100 equal strata in each interval $[0,0.5]$ and $(0.5,0.9]$. These 200 parameters are separate from the training, calibration, development, and anchor values and are shared by all three grids. The reference is the same-grid direct FOM. Each audit compares the compressed residual with direct assembly, the affine ROM with the legacy Galerkin solve, and the decisions with the returned online solutions. The pointwise file records the candidate bounds and decisions. Reported effectivities are medians of raw bound divided by $e_h$, with the eligibility rule $e_h>10^{-12}$. [Parameters](../results/pod/spectral/parameters.csv) · [Training snapshots and POD bases](../results/pod/spectral/training_snapshots.npz)

On each grid, 36 holdout cases genuinely required the FOM. Reuse recovered the same 51 cases on all three grids, at $\mu=0.509333\ldots+0.004j$ for $j=0,\ldots,50$. On the finest grid the extrapolation median effectivity was 211.24 for the analytic bound, 70.05 for the smallest-eigenvalue bound, 1.18 for the per-parameter modal bound, and 2.44 for reuse. The propositions are exact-arithmetic results. The experiment uses double-precision eigenpairs and audits the numerical coverage. [Effectivities and counts](../results/pod/spectral/decision_counts.csv) · [Anchor eigensolver residuals and orthogonality](../results/pod/spectral/anchor_diagnostics.csv)

## Timing and cost

The same implementation assembles the bands from the affine components and calls SciPy's tridiagonal solver for direct FOM and fallback. All ROM policies share affine Galerkin projection, residual calculation, and reconstruction. The benchmark performs two warm-up passes and 24 measured passes per grid. Each pass uses the same shuffled order of all 200 queries, with a rotated method order. The wall times include complete online queries and exclude the FOM solves used to audit true error and the generation of files. The component timings separately measure all added anchor checks and the full-order solves they avoid. The recorded host used one logical CPU and one BLAS thread. [Timing batches](../results/pod/spectral/timing_batches.csv) · [Medians and interquartile ranges](../results/pod/spectral/timing_summary.csv) · [Runtime metadata](../results/pod/spectral/metadata.json)

The comparison uses the median of the paired per-batch savings per query. For the same query mix, a positive value gives an estimated break-even at the median additional setup time divided by that saving, rounded up to a whole query. Setup includes the anchors when comparing with analytic fallback and the POD and anchors when comparing with direct FOM. The grid setup is shared. The counts apply to the sampled parameters, and the timing and amortization estimates apply to the recorded workload and host. [Savings and break-even estimates](../results/pod/spectral/cost_comparisons.csv)

A second run from a clean checkout reproduced the pointwise values, decision counts, and training snapshots byte for byte. Its online timing again favored the reused bound on all three grids. The brief reports the first run. [Raw timing batches from the clean repeat](../results/pod/spectral/timing_batches_repeat.csv)

## Reproduction

Install the pinned dependencies from the repository root, then run the audit and render the brief from its CSVs.

~~~bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests
python -m experiments.evaluate_spectral
python -m experiments.spectral_brief
~~~

On Linux, prefix the audit with `taskset -c <allowed-core>` to pin the process as in the recorded run. Use `--development-only` to replay the original 40 cases. Use `--output-dir` for a fresh result directory and `--data-dir` and `--output` on the brief renderer to render from it. The measurements and snapshots regenerate from the parameter definitions and solvers.
