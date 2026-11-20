# Parametric Diffusion

This project studies whether a residual-based error estimate can determine when a POD–Galerkin reduced-order model (ROM) meets a prescribed tolerance. If the estimate exceeds the tolerance, the solver falls back to a full-order model (FOM). The experiment measures accuracy, fallback frequency, and total online cost.

## Benchmark

The model is a one-dimensional steady diffusion problem on $x\in(0,1)$ with unit forcing and homogeneous Dirichlet boundary conditions.

$$
-\frac{d}{dx}\left(a(x;\mu)\frac{du}{dx}\right)=1,
\qquad u(0)=u(1)=0,
\qquad a(x;\mu)=1+\mu\sin(2\pi x),
\qquad 0\le\mu\le0.9.
$$

## Experiment plan

1. Implement a conservative finite-difference FOM. Verify it against $u(x)=x(1-x)/2$ at $\mu=0$ and run a grid-refinement study.
2. Build proper orthogonal decomposition (POD) bases from FOM snapshots in $[0,0.5]$ and solve the projected systems using Galerkin projection. Use separate parameter sets for basis construction, tolerance calibration, and final evaluation. Evaluate on held-out points in $[0,0.5]$ and on points in $(0.5,0.9]$.
3. Measure the discrete ROM error and compare it with the residual indicator and the error bound derived from a positive lower bound on the smallest eigenvalue of the FOM matrix.
4. Compare plain FOM, ROM, and ROM with FOM fallback. Report error, bound tightness, false acceptances, fallback frequency, and measured runtime. Account for both offline basis construction and online checking and fallback.

## FOM verification

Install the dependencies and run the verification from the repository root.

```bash
python -m pip install -r requirements.txt
python -m experiments.verify_fom
```

The run regenerates the [measurement CSVs](results/fom) and the [verification report](docs/FOM_Verification.md), including the working-grid choice for POD.

## POD calibration

With the same dependencies, run the calibration from the repository root.

```bash
python -m experiments.calibrate_pod
```

The run regenerates the [training snapshots and calibration CSVs](results/pod) and the [experiment record](docs/POD_Calibration.md).

## POD residual bounds and held-out tests

Run the evaluation from the repository root with the dependencies in `requirements.txt`.

```bash
python -m experiments.evaluate_pod
```

The run reads the [frozen configuration](experiments/pod_evaluation.json) and the saved training snapshots. It regenerates the [calibration and test data](results/pod/evaluation), [test error figure](results/pod/evaluation/test_error.pdf), and [evaluation record](docs/POD_Test_Evaluation.md).

## ROM fallback audit

Run the frozen online policy and audit its decisions from the repository root.

```bash
python -m experiments.evaluate_fallback
```

The run regenerates the [pointwise audit, count table, solution arrays, and figure](results/pod/fallback). Accepted cases get a separate audit FOM solve. Each online fallback solve also supplies the audit reference for that case.

The [one-page brief](docs/POD_Fallback_Brief.pdf) includes the figure and count table. To render the PDF after editing the [HTML source](docs/POD_Fallback_Brief.html), run `python -m experiments.fallback_brief`.

## Project documents

- [Project brief](docs/Parametric_Diffusion_Project_Brief.md)
- [One-page research proposal](docs/AMATH600_Research_Proposal_Qingyuan_Zhang.pdf)
- [Research plan](docs/Research_Plan.md)
