# Parametric Diffusion

## Spectral error bounds for parametric diffusion

**When can we trust a reduced solution and skip a full solve?** I studied steady one-dimensional diffusion with two parameters controlling the diffusivity. When a residual bound called for a full solve, I checked whether the rank-four POD–Galerkin solution already met a discrete $L^2$ tolerance of $10^{-4}$ on the same grid.

A scalar bound treats every residual component as if it were amplified as much as the first mode. I weighted the first eight eigenmodes separately, bounded the tail with the ninth eigenvalue and derived a correction for reusing spectra at nearby parameters.

- **Two parameters.** At $N=16{,}384$ grid intervals, the analytic bound called for a full solve on all 102,400 held-out pairs. **40,017 were unnecessary**. Computing the smallest eigenvalue alone avoided none. Recomputing modes avoided 39,614 (99.0%), and reuse from 55 precomputed points avoided 23,773 (59.4%). The double-precision audit found no false acceptances.
- **One parameter.** Reuse avoided 10 of 12 unnecessary calls in development and 51 of 62 on each of three grids with the same 200 new test values.
- **Limits.** Outside the training region, 50,948 of 51,200 two-parameter approximations exceeded tolerance. A tighter bound cannot fix that error. In a separate two-parameter benchmark excluding setup, reuse took 12.4% less time than analytic fallback on the finest grid and 12.2% more on the coarsest.

[Research overview and derivation](docs/Research_Overview.md) · [Decision counts](docs/Research_Overview.md#two-parameters) · [Online timings](docs/Research_Overview.md#online-timings) · [Reproduce the checks](docs/Research_Overview.md#reproduction)

The [archived study](https://github.com/KiriSchrieffer/parametric-diffusion/tree/2e501fc387aeb0ccb6a0a2a22d04fe99354fe827) contains the spectral experiments and data. The sections below document the original one-parameter benchmark and its full-order model (FOM) and reduced-order model (ROM).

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

## Clean reproduction

From the root of a fresh checkout, create an isolated Python environment and move the committed generated files into a temporary backup. Run the four experiments in order.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
backup_dir=$(mktemp -d)
mv results "$backup_dir/"
mv docs/{FOM_Verification.md,POD_Calibration.md,POD_Test_Evaluation.md,POD_Fallback_Brief.html,POD_Fallback_Brief.pdf} "$backup_dir/"
python -m pip install -r requirements.txt
python -m experiments.verify_fom
python -m experiments.calibrate_pod
python -m experiments.evaluate_pod
python -m experiments.evaluate_fallback
```

The application run used Linux x86-64, Python 3.12.14, and pip 25.0.1, with NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8, ReportLab 4.4.9, and pypdf 6.21.4.

<details>
<summary>Resolved indirect dependency versions</summary>

```text
charset-normalizer==3.5.2
contourpy==1.4.0
cycler==0.12.1
fonttools==4.68.0
kiwisolver==1.5.1
packaging==26.3
pillow==13.0.0
pyparsing==3.3.3
python-dateutil==4.0.0
tzdata==2026.6
```

</details>

The clean run started at D7–D8 commit `b0c8f924b19c72a108687607ee25779d565e5b71` and reproduced the archived data and figures byte for byte. Independent recounting from the pointwise decisions matched the count table, and both the ROM error and the residual bound agreed exactly with the D6 test CSV at every held-out parameter. The out-of-range split had 8 necessary and 12 conservative fallbacks out of 20. The run made 20 online fallback FOM calls and 20 audit-only FOM calls, and the final solutions met the frozen tolerance at 40 of 40 points. [Pointwise audit](results/pod/fallback/decision_audit.csv) · [Count table](results/pod/fallback/decision_counts.csv) · [D6 test errors](results/pod/evaluation/test_errors.csv)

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

The one-page brief includes the figure and count table. To render the PDF after editing its HTML source, run `python -m experiments.fallback_brief`. [Research brief PDF](docs/POD_Fallback_Brief.pdf) · [Editable HTML](docs/POD_Fallback_Brief.html) · [Decision figure](results/pod/fallback/fallback_decisions.pdf) · [CV and SOP text](docs/Application_Text.md)

## Project documents

- [Project brief](docs/Parametric_Diffusion_Project_Brief.md)
- [One-page research proposal](docs/AMATH600_Research_Proposal_Qingyuan_Zhang.pdf)
- [Research plan](docs/Research_Plan.md)
