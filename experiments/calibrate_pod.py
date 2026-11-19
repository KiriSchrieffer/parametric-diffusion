"""Regenerate the training snapshots, POD calibration CSVs, and report."""

from math import sqrt
from pathlib import Path
from platform import python_version
from statistics import median

import numpy as np
import scipy

from experiments.output import markdown_table, write_csv
from parametric_diffusion.fom import apply_bands, assemble_bands, solve_fom
from parametric_diffusion.rom import build_pod_basis, build_snapshots, solve_rom


N = 256
DIMENSIONS = (2, 4, 8)
TRAINING_PARAMETERS = tuple(j / 40 for j in range(21))
CALIBRATION_PARAMETERS = tuple((j + 0.5) / 40 for j in range(20))
EPS = np.finfo(float).eps
ROOT = Path(__file__).resolve().parents[1]


def measure_calibration(bases):
    h = 1.0 / N
    rhs = np.ones(N - 1)
    rhs_norm = np.linalg.norm(rhs)
    rows = []

    for mu in CALIBRATION_PARAMETERS:
        _, u_fom = solve_fom(mu, N)
        bands = assemble_bands(mu, N)
        # The banded representation preserves column sums of the absolute operator.
        operator_norm = np.linalg.norm(bands, ord=1)

        for k, basis in bases.items():
            _, u_rom = solve_rom(mu, basis)
            if u_rom[0] != 0.0 or u_rom[-1] != 0.0:
                raise RuntimeError(f"Nonzero ROM endpoint for mu={mu}, k={k}")

            interior = u_rom[1:-1]
            residual = rhs - apply_bands(bands, interior)
            projected_norm = float(np.linalg.norm(basis.T @ residual))
            roundoff_tol = 10 * EPS * (rhs_norm + operator_norm * np.linalg.norm(interior))
            if not projected_norm <= roundoff_tol:
                raise RuntimeError(
                    f"Projected residual {projected_norm:.3e} exceeds {roundoff_tol:.3e} "
                    f"for mu={mu}, k={k}"
                )

            rows.append({
                "mu": mu,
                "k": k,
                "N": N,
                "h": h,
                "e_h": sqrt(h) * float(np.linalg.norm(u_fom - u_rom)),
                "projected_residual_2": projected_norm,
            })
    return rows


def summarize(rows, bases):
    summary = []
    for k, basis in bases.items():
        orthogonality = float(np.linalg.norm(basis.T @ basis - np.eye(k), ord=np.inf))
        if not orthogonality <= N * EPS:
            raise RuntimeError(f"POD basis is not orthonormal for k={k}")

        cases = [row for row in rows if row["k"] == k]
        worst = max(cases, key=lambda row: row["e_h"])
        summary.append({
            "k": k,
            "median_e_h": median(row["e_h"] for row in cases),
            "max_e_h": worst["e_h"],
            "mu_at_max": worst["mu"],
            "orthogonality_inf": orthogonality,
            "max_projected_residual_2": max(row["projected_residual_2"] for row in cases),
        })
    return summary


def render_report(rows, summary):
    error_table = markdown_table(
        ("$k$", "Median $e_h$", "Maximum $e_h$", r"$\mu$ at maximum"),
        (
            (
                str(row["k"]), f"{row['median_e_h']:.6e}",
                f"{row['max_e_h']:.6e}", str(row["mu_at_max"]),
            )
            for row in summary
        ),
    )

    errors = {(row["mu"], row["k"]): row["e_h"] for row in rows}
    changes = []
    for before, after in zip(summary, summary[1:]):
        smaller, larger = before["k"], after["k"]
        improved = sum(errors[mu, larger] < errors[mu, smaller] for mu in CALIBRATION_PARAMETERS)
        changes.append((
            f"{smaller} → {larger}",
            f"{before['median_e_h'] / after['median_e_h']:,.1f}",
            f"{before['max_e_h'] / after['max_e_h']:,.1f}",
            f"{improved}/{len(CALIBRATION_PARAMETERS)}",
        ))
    change_table = markdown_table(
        ("Dimension change", "Median error reduction", "Maximum error reduction", "Points improved"),
        changes,
    )
    max_orthogonality = max(row["orthogonality_inf"] for row in summary)
    max_residual = max(row["max_projected_residual_2"] for row in summary)

    return rf"""# POD–Galerkin calibration

Run `python -m experiments.calibrate_pod` from the repository root to regenerate the [training snapshots and calibration CSVs](../results/pod) and this report. This run used Python {python_version()}, NumPy {np.__version__}, and SciPy {scipy.__version__}.

## Setup

On the [verified grid](FOM_Verification.md) with $N={N}$ and $h=1/{N}$, the {len(TRAINING_PARAMETERS)} full-order interior solutions at $\mu_j=j/40$ for $j=0,\ldots,20$ form a ${N - 1}\times{len(TRAINING_PARAMETERS)}$ snapshot matrix. A single thin SVD of the uncentered matrix supplies the first $k$ left singular vectors for each basis, with $k=2,4,8$.

For each calibration midpoint $\mu_j=(j+0.5)/40$ with $j=0,\ldots,19$, the ROM solves $(V_k^\top A_h V_k)c=V_k^\top b$ using the FOM's banded operator and unit forcing. It reconstructs $u_k$ from $V_kc$ and pads the two zero boundary values. One same-grid full-order solution $u_h$ per midpoint is shared across the three bases to measure $e_h=\sqrt{{h}}\|u_h-u_k\|_2$.

## Calibration errors

{error_table}

The reduction factors divide the error statistic at the smaller dimension by the corresponding statistic at the larger dimension.

{change_table}

These errors measure reduction on the fixed grid. The quarter points within the training interval and the points outside it are reserved for the final evaluation.

## Numerical checks

All reconstructed endpoints were exactly zero. The largest $\|V_k^\top V_k-I\|_\infty$ was {max_orthogonality:.3e}. The largest $\|V_k^\top(b-A_h V_kc)\|_2$ was {max_residual:.3e}, within the roundoff tolerance scaled by $\|b\|_2+\|A_h\|_1\|V_kc\|_2$.
"""


def main():
    snapshots = build_snapshots(TRAINING_PARAMETERS, N)
    modes = build_pod_basis(snapshots, max(DIMENSIONS))
    bases = {k: modes[:, :k] for k in DIMENSIONS}
    rows = measure_calibration(bases)
    summary = summarize(rows, bases)

    output = ROOT / "results" / "pod"
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "training_snapshots.npz", parameters=TRAINING_PARAMETERS, snapshots=snapshots
    )
    write_csv(output / "calibration.csv", rows)
    write_csv(output / "summary.csv", summary)
    (ROOT / "docs" / "POD_Calibration.md").write_text(
        render_report(rows, summary), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
