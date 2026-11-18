"""Run the FOM verification and regenerate its CSVs and Markdown report."""

import csv
from math import log2, pi, sin, sqrt
from pathlib import Path
from platform import python_version
from warnings import catch_warnings, simplefilter

import numpy as np
import scipy
from scipy.integrate import IntegrationWarning, quad

from parametric_diffusion.fom import solve_fom


GRIDS = (64, 128, 256, 512)
PARAMETERS = (0.4, 0.85)
QUAD_TOL = 1e-12
TIGHT_QUAD_TOL = 2e-14
ROM_TOL = 1e-4
ROOT = Path(__file__).resolve().parents[1]


def reference_solution(mu, x, tol):
    """Evaluate the integrated continuous solution independently at each node."""

    def a(s):
        return 1.0 + mu * sin(2.0 * pi * s)

    options = {"epsabs": tol, "epsrel": tol}
    moment = quad(lambda s: s / a(s), 0.0, 1.0, **options)[0]
    weight = quad(lambda s: 1.0 / a(s), 0.0, 1.0, **options)[0]
    c = moment / weight

    def derivative(s):
        return (c - s) / a(s)

    return np.array([quad(derivative, 0.0, node, **options)[0] for node in x])


def error_norms(error, h):
    return sqrt(h * np.dot(error, error)), float(np.max(np.abs(error)))


def measure():
    analytic = []
    for n in GRIDS:
        x, u = solve_fom(0.0, n)
        analytic.append({
            "mu": 0.0,
            "N": n,
            "h": 1.0 / n,
            "u_left": float(u[0]),
            "u_right": float(u[-1]),
            "E_inf": float(np.max(np.abs(u - x * (1.0 - x) / 2.0))),
        })

    convergence = []
    reference_check = []
    for mu in PARAMETERS:
        previous_error = None
        for n in GRIDS:
            h = 1.0 / n
            x, u = solve_fom(mu, n)
            reference = reference_solution(mu, x, QUAD_TOL)
            e_h, e_inf = error_norms(u - reference, h)
            convergence.append({
                "mu": mu,
                "N": n,
                "h": h,
                "E_h": e_h,
                "E_inf": e_inf,
                "p": "" if previous_error is None else log2(previous_error / e_h),
            })
            previous_error = e_h

            if n == GRIDS[-1]:
                tighter_reference = reference_solution(mu, x, TIGHT_QUAD_TOL)
                delta_h, delta_inf = error_norms(tighter_reference - reference, h)
                reference_check.append({
                    "mu": mu,
                    "N": n,
                    "epsabs": QUAD_TOL,
                    "epsrel": QUAD_TOL,
                    "tight_epsabs": TIGHT_QUAD_TOL,
                    "tight_epsrel": TIGHT_QUAD_TOL,
                    "delta_h": delta_h,
                    "delta_inf": delta_inf,
                })
    return analytic, convergence, reference_check


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def markdown_table(headers, rows):
    table_rows = [headers, ["---"] * len(headers), *rows]
    return "\n".join(f"| {' | '.join(row)} |" for row in table_rows)


def render_report(analytic, convergence, reference_check):
    analytic_table = markdown_table(
        ("$N$", "$h$", "$u_h(0)$", "$u_h(1)$", r"$E_\infty$"),
        (
            (row["N"], row["h"], row["u_left"], row["u_right"], f"{float(row['E_inf']):.6e}")
            for row in analytic
        ),
    )
    convergence_table = markdown_table(
        ("$\\mu$", "$N$", "$h$", "$E_h$", "$E_\\infty$", "$p$"),
        (
            (
                row["mu"], row["N"], row["h"], f"{float(row['E_h']):.6e}",
                f"{float(row['E_inf']):.6e}", f"{float(row['p']):.5f}" if row["p"] else "—",
            )
            for row in convergence
        ),
    )
    reference_table = markdown_table(
        ("$\\mu$", "$N$", "Baseline tolerance pair", "Tightened tolerance pair", "$\\delta_h$", "$\\delta_\\infty$"),
        (
            (
                row["mu"], row["N"], f"{row['epsabs']}, {row['epsrel']}",
                f"{row['tight_epsabs']}, {row['tight_epsrel']}",
                f"{float(row['delta_h']):.6e}", f"{float(row['delta_inf']):.6e}",
            )
            for row in reference_check
        ),
    )

    errors = {(float(row["mu"]), int(row["N"])): row for row in convergence}
    orders = [float(row["p"]) for row in convergence if row["p"]]
    max_reference_ratio = max(
        float(row[change]) / float(errors[float(row["mu"]), int(row["N"])][norm])
        for row in reference_check
        for change, norm in (("delta_h", "E_h"), ("delta_inf", "E_inf"))
    )

    target = ROM_TOL / 10
    working_n = next(
        (
            n for n in GRIDS[:-1]
            if all(
                float(errors[mu, n][norm]) <= target
                for mu in PARAMETERS
                for norm in ("E_h", "E_inf")
            )
        ),
        None,
    )
    if working_n is None:
        raise RuntimeError("No tested grid with a measured doubling meets the selection target")
    finer_n = 2 * working_n
    reductions = [
        float(errors[mu, working_n][norm]) / float(errors[mu, finer_n][norm])
        for mu in PARAMETERS
        for norm in ("E_h", "E_inf")
    ]
    worst_working_error = max(float(errors[mu, working_n]["E_h"]) for mu in PARAMETERS)

    return rf"""# Full-order solver verification

Run `python -m experiments.verify_fom` from the repository root with the dependencies in `requirements.txt`. The command regenerates this report from the measured CSVs in [results/fom](../results/fom). This run used Python {python_version()}, NumPy {np.__version__}, and SciPy {scipy.__version__}.

The grid has $N$ equal subintervals with $h=1/N$. The solver uses midpoint coefficients in the flux $q_{{i+1/2}}=a(x_{{i+1/2}};\mu)(u_{{i+1}}-u_i)/h$ and enforces $-(q_{{i+1/2}}-q_{{i-1/2}})/h=1$ at the interior nodes. This gives a tridiagonal operator scaled by $h^{{-2}}$, solved in banded form with zero boundary values.

## Constant coefficient

For $\mu=0$, the centered second difference differentiates the quadratic $x(1-x)/2$ exactly at the nodes. This quadratic also satisfies the imposed boundary values, so the measured errors are at the scale of floating-point roundoff. Nonzero parameters expose the truncation error needed to estimate an order of convergence.

{analytic_table}

## Grid convergence

From $a u'=C-x$ and the two zero boundary values, $C$ is the ratio of the integrals of $s/a(s;\mu)$ and $1/a(s;\mu)$ over $[0,1]$. SciPy's adaptive quadrature evaluates both integrals and integrates $(C-s)/a(s;\mu)$ from $0$ to each node to obtain $u_\mathrm{{ref}}$. With $e_i=u_h(x_i)-u_\mathrm{{ref}}(x_i)$, the errors are $E_h=\sqrt{{h\sum_{{i=0}}^N e_i^2}}$ and $E_\infty=\max_i |e_i|$. The observed order is $p=\log_2(E_{{h,\mathrm{{coarse}}}}/E_{{h,\mathrm{{fine}}}})$.

{convergence_table}

The observed orders span {min(orders):.5f} to {max(orders):.5f}. Both parameters exhibit second-order convergence.

### Reference sensitivity

The tolerance pairs are (`epsabs`, `epsrel`). The changes in the reference are measured in the two error norms on the finest grid. Each change is at most {max_reference_ratio:.2e} of the measured FOM error in the corresponding norm.

{reference_table}

## POD working grid

Use **$N={working_n}$** ({working_n - 1} interior unknowns). It is the coarsest tested grid where both measured norms are at most {target:.0e} at both parameters, using one tenth of the planned ROM tolerance ({ROM_TOL:.0e}) as a heuristic margin. The larger sampled $E_h$ on this grid is {worst_working_error:.6e}, or {worst_working_error / ROM_TOL:.1%} of that tolerance. Doubling to $N={finer_n}$ reduces the measured errors by factors from {min(reductions):.4f} to {max(reductions):.4f}.

These are FOM discretization errors against the continuous reference at the sampled parameters. The planned ROM tolerance applies to the reduced solution's error against the FOM on the selected grid.
"""


def main():
    with catch_warnings():
        simplefilter("error", IntegrationWarning)
        analytic, convergence, reference_check = measure()

    output = ROOT / "results" / "fom"
    output.mkdir(parents=True, exist_ok=True)
    analytic_csv = output / "analytic.csv"
    convergence_csv = output / "convergence.csv"
    reference_csv = output / "reference_check.csv"
    write_csv(analytic_csv, analytic)
    write_csv(convergence_csv, convergence)
    write_csv(reference_csv, reference_check)

    report = render_report(read_csv(analytic_csv), read_csv(convergence_csv), read_csv(reference_csv))
    (ROOT / "docs" / "FOM_Verification.md").write_text(report, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
