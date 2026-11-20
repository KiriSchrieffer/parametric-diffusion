"""Reproduce the calibration bound check and the frozen POD test evaluation."""

from platform import python_version

import matplotlib as mpl
import numpy as np
import scipy
from matplotlib.figure import Figure

from experiments.check_pod_bound import (
    OUTPUT,
    ROOT,
    TEST_SPLITS,
    load_config,
    load_modes,
    measure_calibration,
    measure_parameter,
)
from experiments.output import markdown_table, write_csv


PLOT_STYLE = {
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 13,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
}


def measure_test(config, modes):
    k = config["k"]
    bases = {k: modes[:, :k]}
    rows = []
    differences = []
    for split in TEST_SPLITS:
        for mu in config["parameters"][split]:
            for row, difference in measure_parameter(mu, config["N"], bases):
                rows.append({"split": split, **row})
                differences.append(difference)
    return rows, np.stack(differences)


def scientific_tex(value):
    mantissa, exponent = f"{value:.6e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    power = rf"10^{{{int(exponent)}}}"
    return power if mantissa == "1" else rf"{mantissa}\times {power}"


def make_error_axes(config, figsize=(7, 4.4)):
    figure = Figure(figsize=figsize, layout="constrained")
    ax = figure.subplots()
    ax.set_yscale("log")
    ax.set_xlim(-0.012, 0.925)
    ax.set_xticks(np.arange(10) / 10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", color="#dce2e8", linewidth=0.65)

    boundary = max(config["parameters"]["training"])
    ax.axvline(boundary, color="#697481", linestyle=":", linewidth=1.1)
    ax.text(
        boundary + 0.013, 0.97, rf"Training boundary $\mu={boundary:g}$",
        transform=ax.get_xaxis_transform(), va="top", color="#46515e", fontsize=9,
    )
    ax.set_xlabel(r"Diffusion parameter $\mu$")
    return figure, ax


def plot_bound_and_tolerance(ax, config, rows):
    ax.scatter(
        [row["mu"] for row in rows], [row["Delta"] for row in rows],
        s=21, facecolors="none", edgecolors="#68558b", marker="D",
        linewidths=0.85, label=r"Residual upper bound $\Delta$",
    )
    ax.axhline(
        config["tau"], color="#697481", linewidth=1.1, linestyle=(0, (6, 3)),
        label=rf"Tolerance $\tau={scientific_tex(config['tau'])}$",
    )


def make_figure(config, rows, show_bound):
    figure, ax = make_error_axes(config)
    styles = (
        ("in_range", "In-range test error", "#176391", "o"),
        ("out_of_range", "Out-of-range test error", "#b94720", "s"),
    )
    for split, label, color, marker in styles:
        cases = [row for row in rows if row["split"] == split]
        ax.scatter(
            [row["mu"] for row in cases], [row["e_h"] for row in cases],
            s=24, color=color, marker=marker, linewidths=0, label=label, zorder=3,
        )
    if show_bound:
        plot_bound_and_tolerance(ax, config, rows)

    ax.set_ylabel("Discrete error or bound" if show_bound else "Discrete absolute error")
    ax.set_title(
        f"POD–Galerkin test error ($N={config['N']}$, $k={config['k']}$)",
        loc="left", fontweight="semibold",
    )
    ax.legend(loc="upper left", frameon=False, fontsize=9, markerscale=1.15)
    return figure


def render_report(config, calibration, rows, prior_gap, violations):
    in_range = [row for row in rows if row["split"] == "in_range"]
    out_of_range = [row for row in rows if row["split"] == "out_of_range"]
    in_max = max(in_range, key=lambda row: row["e_h"])
    out_max = max(out_of_range, key=lambda row: row["e_h"])
    ratio = out_max["e_h"] / in_max["e_h"]
    training = config["parameters"]["training"]

    counts = []
    for k in sorted({row["k"] for row in calibration}):
        cases = [row for row in calibration if row["k"] == k]
        worst = max(cases, key=lambda row: row["e_h"])
        counts.append((
            str(k), f"{sum(row['covered'] for row in cases)}/{len(cases)}",
            f"{worst['e_h']:.6e}", str(worst["mu"]),
        ))
    calibration_table = markdown_table(
        ("$k$", "Calibration points covered", "Maximum calibration $e_h$", r"$\mu$ at maximum"),
        counts,
    )

    if violations:
        violation_table = markdown_table(
            ("Split", r"$\mu$", "$k$", "$e_h$", r"$\rho_h$", r"$\alpha_h$", r"$\Delta$"),
            (
                (
                    split, str(row["mu"]), str(row["k"]), f"{row['e_h']:.6e}",
                    f"{row['rho_h']:.6e}", f"{row['alpha_h']:.6e}", f"{row['Delta']:.6e}",
                )
                for split, row in violations
            ),
        )
        figure_note = (
            "The figure shows measured test error while the bound violations below are investigated."
            f"\n\n{violation_table}"
        )
    else:
        figure_note = (
            r"The figure shows the verified bound alongside the measured test error and the "
            rf"frozen tolerance $\tau={scientific_tex(config['tau'])}$."
        )

    test_passed = sum(row["covered"] for row in rows)
    n = config["N"]
    return rf"""# POD–Galerkin test evaluation

## Method and results

We built a $k={config['k']}$ POD–Galerkin model for the steady diffusion problem $-(a u')'=1$ on $(0,1)$ with homogeneous Dirichlet boundaries and $a(x;\mu)=1+\mu\sin(2\pi x)$. A single thin SVD of {len(training)} uncentered full-order interior snapshots in $[{min(training):g},{max(training):g}]$ supplied the basis on a uniform grid with $N={n}$ subintervals, $h=1/{n}$, and {n - 1} interior nodes. The absolute discrete error $e_h=\sqrt{{h}}\|u_\mathrm{{FOM}}-u_\mathrm{{ROM}}\|_2$ compares the ROM with the FOM on the same grid. Among {len(in_range)} in-range holdout points, the maximum was ${scientific_tex(in_max['e_h'])}$ at $\mu={in_max['mu']:g}$. Among {len(out_of_range)} out-of-range points, the maximum was ${scientific_tex(out_max['e_h'])}$ at $\mu={out_max['mu']:g}$, {ratio:,.1f} times the in-range maximum. These maxima describe the sampled points.

## Residual upper bound

Since every face coefficient is at least $1-\mu$, the banded operator satisfies $A_h(\mu)\succeq(1-\mu)L_h$, where $L_h$ is the discrete Dirichlet Laplacian. Its smallest eigenvalue is $4h^{{-2}}\sin^2(\pi h/2)$, giving the lower bound $\alpha_h=(1-\mu)4h^{{-2}}\sin^2(\pi h/2)$ for $A_h$. Using the full interior residual $r=b-A_hu_\mathrm{{ROM}}$ gives $\rho_h=\sqrt{{h}}\|r\|_2$ and $e_h\le\Delta=\rho_h/\alpha_h$ in exact arithmetic.

{calibration_table}

The largest absolute difference from the D3–D4 calibration errors was {prior_gap:.3e}. The bound covered {test_passed}/{len(rows)} test points. {figure_note}

## Reproduction

Run `python -m experiments.evaluate_pod` from the repository root. This run used Python {python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, and Matplotlib {mpl.__version__}. The signed differences archive stores `u_fom_minus_u_rom` with test cases as rows and all $N+1$ grid nodes as columns, alongside `mu`, `split`, and `x`.

- [Frozen configuration](../experiments/pod_evaluation.json)
- [Calibration upper bounds](../results/pod/evaluation/calibration_bounds.csv)
- [Test point metrics](../results/pod/evaluation/test_errors.csv)
- [Signed nodal differences](../results/pod/evaluation/test_node_differences.npz)
- [Test error figure](../results/pod/evaluation/test_error.pdf)
"""


def main():
    config = load_config()
    modes = load_modes(config)
    calibration, prior_gap = measure_calibration(config, modes)
    rows, differences = measure_test(config, modes)
    violations = [
        (row.get("split", "calibration"), row)
        for row in calibration + rows if not row["covered"]
    ]

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "calibration_bounds.csv", calibration)
    write_csv(OUTPUT / "test_errors.csv", rows)
    np.savez_compressed(
        OUTPUT / "test_node_differences.npz",
        mu=[row["mu"] for row in rows],
        split=[row["split"] for row in rows],
        x=np.linspace(0.0, 1.0, config["N"] + 1),
        u_fom_minus_u_rom=differences,
    )
    with mpl.rc_context(PLOT_STYLE):
        figure = make_figure(config, rows, show_bound=not violations)
        figure.savefig(OUTPUT / "test_error.pdf", metadata={"CreationDate": None, "ModDate": None})

    (ROOT / "docs" / "POD_Test_Evaluation.md").write_text(
        render_report(config, calibration, rows, prior_gap, violations),
        encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    main()
