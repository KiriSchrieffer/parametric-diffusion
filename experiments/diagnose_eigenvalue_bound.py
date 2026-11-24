"""Compare frozen POD fallback decisions using offline eigenvalue references.

Use the frozen test configuration and rebuild the snapshots and POD basis
in memory. The archived CSVs are used only to verify the reproduced
pre-fallback errors, residuals, and decisions.
"""

import argparse
import csv
from math import isclose
from pathlib import Path

from scipy.linalg import eigh_tridiagonal

from experiments.check_pod_bound import POD_RESULTS, TEST_SPLITS, load_config, measure_parameter
from experiments.output import write_csv
from parametric_diffusion.fom import assemble_bands
from parametric_diffusion.rom import build_pod_basis, build_snapshots


def measure(config):
    n, k, tau = config["N"], config["k"], config["tau"]
    parameters = config["parameters"]
    snapshots = build_snapshots(parameters["training"], n)
    bases = {k: build_pod_basis(snapshots, k)}
    rows = []
    for split in TEST_SPLITS:
        for mu in parameters[split]:
            # This solver comparison uses the ROM before any fallback.
            original, _ = next(measure_parameter(mu, n, bases))
            e_h, rho_h = original["e_h"], original["rho_h"]
            delta_old = original["Delta"]
            bands = assemble_bands(mu, n)
            lambda_min_ref = float(eigh_tridiagonal(
                bands[1], bands[2, :-1], eigvals_only=True,
                select="i", select_range=(0, 0), lapack_driver="stebz",
            )[0])
            if lambda_min_ref <= 0.0:
                raise RuntimeError(f"Nonpositive minimum eigenvalue at mu={mu:g}")
            delta_ref = rho_h / lambda_min_ref
            # Allow roundoff in the bound checks only. Decisions use exact <= tau.
            for lower, upper in ((e_h, delta_ref), (delta_ref, delta_old)):
                if not (lower <= upper or isclose(lower, upper, rel_tol=1e-9, abs_tol=5e-14)):
                    raise RuntimeError(f"Bound ordering failed at mu={mu:g}: {lower} > {upper}")
            if delta_ref <= tau < e_h:
                raise RuntimeError(f"Reference bound falsely accepted mu={mu:g}")
            rows.append({
                "split": split, "mu": mu, "N": n, "h": config["h"], "k": k, "tau": tau,
                "e_h": e_h, "rho_h": rho_h, "alpha_h": original["alpha_h"],
                "lambda_min_ref": lambda_min_ref,
                "Delta_old": delta_old, "Delta_ref": delta_ref,
                "denominator_required": rho_h / tau,
                "decision_old": "accept" if delta_old <= tau else "fallback",
                "decision_ref": "accept" if delta_ref <= tau else "fallback",
                "rom_within_tolerance": e_h <= tau,
            })
    return rows


def check_archive(path, rows, *, audit=False):
    with path.open(encoding="utf-8", newline="") as handle:
        archived_rows = list(csv.DictReader(handle))
    by_case = {(row["split"], float(row["mu"])): row for row in archived_rows}
    case_keys = {(row["split"], row["mu"]) for row in rows}
    if len(by_case) != len(archived_rows) or by_case.keys() != case_keys:
        raise RuntimeError(f"{path.name} does not contain the same unique test cases")
    metrics = (
        ("e_h", "e_ROM" if audit else "e_h", 5e-14),
        ("rho_h", "rho_h", 5e-11),
        ("alpha_h", "alpha_h", 5e-14),
        ("Delta_old", "Delta", 5e-12),
    )
    gaps = {metric: 0.0 for metric, _, _ in metrics}
    for row in rows:
        prior = by_case[row["split"], row["mu"]]
        if audit:
            if float(prior["tau"]) != row["tau"] or prior["decision"] != row["decision_old"]:
                raise RuntimeError(f"{path.name}: original decision or tau differs at mu={row['mu']}")
        elif int(prior["k"]) != row["k"]:
            raise RuntimeError(f"{path.name}: original basis dimension differs at mu={row['mu']}")
        for metric, field, atol in metrics:
            expected = float(prior[field])
            value = row[metric]
            gaps[metric] = max(gaps[metric], abs(value - expected))
            if not isclose(value, expected, rel_tol=1e-7, abs_tol=atol):
                raise RuntimeError(
                    f"{path.name}: {field} at mu={row['mu']} was {expected:.17g}, got {value:.17g}"
                )
    print(f"{path.name} maximum absolute gaps:", ", ".join(
        f"{metric}={gap:.3e}" for metric, gap in gaps.items()
    ))


def print_summary(rows):
    for split in TEST_SPLITS:
        cases = [row for row in rows if row["split"] == split]
        conservative = [
            row for row in cases
            if row["decision_old"] == "fallback" and row["rom_within_tolerance"]
        ]
        changed = [row["mu"] for row in conservative if row["decision_ref"] == "accept"]
        old_accepts = sum(row["decision_old"] == "accept" for row in cases)
        ref_accepts = sum(row["decision_ref"] == "accept" for row in cases)
        misses = sum(not row["rom_within_tolerance"] for row in cases)
        print(
            f"{split} ({len(cases)} points): accepts {old_accepts} -> {ref_accepts}, "
            f"{misses} ROM errors above tau, "
            f"{len(conservative)} original conservative fallbacks, "
            f"{len(changed)} avoided, {len(conservative) - len(changed)} remaining. "
            f"Changed mu: {changed}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=POD_RESULTS,
                        help="directory containing the original evaluation/ and fallback/ CSVs")
    parser.add_argument("--output", type=Path,
                        default=POD_RESULTS / "eigenvalue_diagnostic" / "test_eigenvalue_bounds.csv")
    args = parser.parse_args()

    rows = measure(load_config())
    check_archive(args.archive / "evaluation" / "test_errors.csv", rows)
    check_archive(args.archive / "fallback" / "decision_audit.csv", rows, audit=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)
    print_summary(rows)


if __name__ == "__main__":
    main()
