"""Audit and time low-mode residual bounds on the frozen diffusion benchmark."""

import argparse
import csv
import json
import os
import platform
from fractions import Fraction
from functools import partial
from math import hypot, isclose, sqrt
from pathlib import Path
from statistics import median

import numpy as np
import scipy
from scipy.linalg import solve_banded

from experiments.check_pod_bound import POD_RESULTS, ROOT, TEST_SPLITS, load_config
from experiments.output import write_csv
from experiments.spectral_timing import measure, run_batch, savings_summary, timing_summary
from parametric_diffusion.fom import apply_bands, assemble_affine_bands, assemble_bands, solve_fom
from parametric_diffusion.rom import AffinePOD, build_pod_basis, build_snapshots, solve_rom
from parametric_diffusion.spectral_bound import (
    AnchorBound,
    laplacian_eigenvalue,
    low_spectrum,
    modal_bound,
    modal_residual_parts,
)


CONFIG = ROOT / "experiments" / "spectral_evaluation.json"
OUTPUT = ROOT / "results" / "pod" / "spectral"
AUDIT_METHODS = ("analytic", "lambda_min", "local_modes", "local_analytic_tail", "reused_modes")
ONLINE_METHODS = ("fom", "analytic", "local_modes", "reused_modes")


def holdout_parameters(config, prior):
    """Place a new point at the same fixed offset in every equal-width stratum."""
    count = config["holdout_strata_per_interval"]
    offset = Fraction(config["holdout_stratum_offset"])
    edges = (Fraction(0), Fraction(1, 2), Fraction(9, 10))
    if count < 1 or not 0 < offset < 1:
        raise ValueError("Holdout parameters must be in the interiors of the strata")
    parameters = {
        split: [float(lo + (hi - lo) * (i + offset) / count) for i in range(count)]
        for split, lo, hi in zip(TEST_SPLITS, edges[:-1], edges[1:], strict=True)
    }
    excluded = set(config["anchors"]).union(*prior["parameters"].values())
    if excluded.intersection(set().union(*parameters.values())):
        raise ValueError("The holdout parameters must exclude all previously used parameters")
    return parameters


class Grid:
    def __init__(self, n):
        self.n = n
        self.root_h = 1.0 / sqrt(n)
        self.laplacian_min = laplacian_eigenvalue(n)
        self.bands0, self.bands1 = assemble_affine_bands(n)
        self.rhs = np.ones(n - 1)

    def bands(self, mu):
        return self.bands0 + mu * self.bands1

    def pad(self, interior):
        result = np.zeros(self.n + 1)
        result[1:-1] = interior
        return result

    def solve(self, mu, bands=None):
        if bands is None:
            bands = self.bands(mu)
        return self.pad(solve_banded((1, 1), bands, self.rhs))


def prepare_rom(grid, training, dimension):
    snapshots = build_snapshots(training, grid.n)
    basis = build_pod_basis(snapshots, dimension)
    return snapshots, AffinePOD(basis, grid.bands0, grid.bands1, grid.rhs)


def prepare_anchors(grid, rom, config):
    spectra = {
        nu: low_spectrum(grid.bands(nu), config["spectral_modes"]) for nu in config["anchors"]
    }
    return AnchorBound(grid.n, rom.residual_basis, spectra), spectra


class OnlinePolicies:
    """Use the same affine solve and reconstruction across the timed policies."""

    def __init__(self, grid, rom, anchors, tau, modes):
        self.grid = grid
        self.rom = rom
        self.anchors = anchors
        self.tau = tau
        self.modes = modes

    def query(self, mu, method):
        grid = self.grid
        if method == "fom":
            return grid.solve(mu), True
        coefficients, coordinates = self.rom.evaluate(mu)
        rho = float(np.linalg.norm(coordinates))
        delta = rho / ((1.0 - mu) * grid.laplacian_min)
        bands = None
        if delta > self.tau:
            if method == "local_modes":
                bands = grid.bands(mu)
                residual = self.rom.residual_basis @ coordinates
                delta = modal_bound(low_spectrum(bands, self.modes), residual)
            elif method == "reused_modes":
                delta, _, _ = self.anchors.evaluate(mu, coordinates, rho)
        if delta > self.tau:
            return grid.solve(mu, bands), True
        return grid.pad(self.rom.basis @ coefficients), False


def audit_case(solver, spectra, config, dataset, split, mu):
    grid, rom = solver.grid, solver.rom
    tau = solver.tau
    bands = grid.bands(mu)
    coefficients, coordinates = rom.evaluate(mu)
    interior = rom.basis @ coefficients
    rho = float(np.linalg.norm(coordinates))
    residual = rom.residual_basis @ coordinates
    assembled = assemble_bands(mu, grid.n)
    direct_residual = grid.root_h * (grid.rhs - apply_bands(assembled, interior))
    residual_gap = float(np.linalg.norm(residual - direct_residual))
    if residual_gap > 3e-9:
        raise RuntimeError(f"Affine residual differs from direct assembly at N={grid.n}, mu={mu}")

    _, u_fom = solve_fom(mu, grid.n)
    _, u_legacy_rom = solve_rom(mu, rom.basis)
    u_rom = grid.pad(interior)
    error = grid.root_h * float(np.linalg.norm(u_fom - u_rom))
    rom_gap = grid.root_h * float(np.linalg.norm(u_legacy_rom - u_rom))
    if rom_gap > 1e-9:
        raise RuntimeError(f"Affine and legacy ROM solutions differ at N={grid.n}, mu={mu}")

    alpha = (1.0 - mu) * grid.laplacian_min
    local_spectrum = low_spectrum(bands, solver.modes)
    values = local_spectrum[0]
    low, tail = modal_residual_parts(local_spectrum, residual)
    analytic_tail = (1.0 - mu) * laplacian_eigenvalue(grid.n, solver.modes + 1)
    reused, at_anchor, nu = solver.anchors.evaluate(mu, coordinates, rho)
    explicit_anchor = modal_bound(spectra[nu], direct_residual)
    if abs(explicit_anchor - at_anchor) > residual_gap / spectra[nu][0][0] + 1e-12:
        raise RuntimeError(f"Compressed and direct anchor bounds differ at N={grid.n}, mu={mu}")
    estimates = {
        "analytic": rho / alpha,
        "lambda_min": rho / values[0],
        "local_modes": hypot(low, tail / values[-1]),
        "local_analytic_tail": hypot(low, tail / analytic_tail),
        "reused_modes": reused,
    }
    development = ""
    if dataset == "development":
        retained = config["development_modes"] + 1
        development = modal_bound(
            (values[:retained], local_spectrum[1][:, :retained]), residual
        )
    if any(not np.isfinite(bound) or bound < 0 for bound in estimates.values()):
        raise RuntimeError(f"Invalid bound at N={grid.n}, mu={mu}")

    fallbacks = {method: min(estimates["analytic"], estimate) > tau
                 for method, estimate in estimates.items()}
    returned_max_error = 0.0
    for method in ONLINE_METHODS:
        returned, used_fom = solver.query(mu, method)
        if used_fom != (method == "fom" or fallbacks[method]):
            raise RuntimeError(f"Online {method} disagrees with audit at N={grid.n}, mu={mu}")
        expected = u_fom if used_fom else u_rom
        if grid.root_h * np.linalg.norm(returned - expected) > 1e-9:
            raise RuntimeError(f"Online {method} returned a different solution at N={grid.n}, mu={mu}")
        returned_max_error = max(
            returned_max_error, grid.root_h * float(np.linalg.norm(returned - u_fom))
        )

    return {
        "dataset": dataset, "N": grid.n, "h": 1.0 / grid.n, "split": split, "mu": mu,
        "k": rom.dimension, "m": solver.modes, "tau": tau,
        "e_h": error, "rho_h": rho, "alpha_h": alpha, "lambda_min": values[0],
        "lambda_tail": values[-1], "analytic_tail_lower": analytic_tail,
        "local_low_error_norm": low, "local_tail_residual_norm": tail,
        "anchor_mu": nu, "anchor_modal_bound": at_anchor, "anchor_transfer_term": reused - at_anchor,
        **{f"bound_{method}": bound for method, bound in estimates.items()},
        "bound_local_modes_development": development,
        **{f"fallback_{method}": int(value) for method, value in fallbacks.items()},
        "rom_exceeds_tau": int(error > tau),
        "recovered_by_local": int(fallbacks["analytic"] and not fallbacks["local_modes"]),
        "recovered_by_reuse": int(fallbacks["analytic"] and not fallbacks["reused_modes"]),
        "max_returned_error": returned_max_error,
        "affine_residual_gap": residual_gap, "affine_rom_gap": rom_gap,
    }


def summarize(rows):
    counts = []
    for split in (*TEST_SPLITS, "total"):
        cases = rows if split == "total" else [row for row in rows if row["split"] == split]
        for method in AUDIT_METHODS:
            fallback = f"fallback_{method}"
            bound = f"bound_{method}"
            ratios = [row[bound] / row["e_h"] for row in cases if row["e_h"] > 1e-12]
            counts.append({
                "dataset": cases[0]["dataset"], "N": cases[0]["N"], "split": split,
                "method": method, "tests": len(cases),
                "fallbacks": sum(row[fallback] for row in cases),
                "necessary_fallbacks": sum(row[fallback] and row["rom_exceeds_tau"] for row in cases),
                "conservative_fallbacks": sum(row[fallback] and not row["rom_exceeds_tau"] for row in cases),
                "avoided_vs_analytic": sum(row["fallback_analytic"] and not row[fallback] for row in cases),
                "false_accepts": sum(not row[fallback] and row["rom_exceeds_tau"] for row in cases),
                "bound_violations": sum(row["e_h"] > row[bound] for row in cases),
                "effectivity_cases": len(ratios),
                "median_effectivity": median(ratios) if ratios else "",
            })
    return counts


def audit_anchors(grid, spectra):
    diagnostics = []
    for nu, (values, vectors) in spectra.items():
        bands = grid.bands(nu)
        defects = apply_bands(bands, vectors) - vectors * values
        orthogonality = vectors.T @ vectors - np.eye(values.size)
        diagnostics.append({
            "N": grid.n, "anchor_mu": nu, "lambda_min": values[0], "lambda_last_retained": values[-2],
            "lambda_tail": values[-1], "gap_at_cutoff": values[-1] - values[-2],
            "max_eigenpair_residual_2": float(np.max(np.linalg.norm(defects, axis=0))),
            "orthogonality_defect_2": float(np.linalg.norm(orthogonality, ord=2)),
        })
    return diagnostics


def check_development(rows):
    archive_path = POD_RESULTS / "fallback" / "decision_audit.csv"
    with archive_path.open(encoding="utf-8", newline="") as source:
        archived = {(row["split"], float(row["mu"])): row for row in csv.DictReader(source)}
    if archived.keys() != {(row["split"], row["mu"]) for row in rows}:
        raise RuntimeError("The legacy archive has different parameters")

    fields = {"e_h": "e_ROM", "rho_h": "rho_h", "bound_analytic": "Delta"}
    gaps = {field: 0.0 for field in fields}
    for row in rows:
        match = archived[row["split"], row["mu"]]
        if bool(row["fallback_analytic"]) != (match["decision"] == "fallback"):
            raise RuntimeError(f"Legacy fallback decision differs at mu={row['mu']}")
        for field, prior in fields.items():
            expected = float(match[prior])
            gaps[field] = max(gaps[field], abs(row[field] - expected))
            if not isclose(row[field], expected, rel_tol=2e-6, abs_tol=1e-10):
                raise RuntimeError(f"Legacy archive {field} differs at mu={row['mu']}")
    transitions = {
        "minimum_eigenvalue": sum(row["fallback_analytic"] and not row["fallback_lambda_min"] for row in rows),
        "four_modes": sum(row["fallback_analytic"] and row["bound_local_modes_development"] <= row["tau"]
                          for row in rows),
        "eight_modes": sum(row["recovered_by_local"] for row in rows),
        "reused_modes": sum(row["recovered_by_reuse"] for row in rows),
    }
    print(f"Development archive reproduced ({len(rows)} cases); avoided fallbacks {transitions}.", flush=True)
    return {"maximum_absolute_archive_differences": gaps, "avoided_fallbacks": transitions}


def benchmark_grid(grid, solver, training, config, parameters, rows):
    controls = config["timing"]
    repeats, warmups = controls["repeats"], controls["warmups"]
    random = np.random.default_rng(controls["seed"])
    order = [parameters[i] for i in random.permutation(len(parameters))]
    operations = [
        (method, len(order), partial(run_batch, partial(solver.query, method=method), order))
        for method in ONLINE_METHODS
    ]
    online = measure(grid.n, "online", operations, repeats, warmups)
    offline = measure(grid.n, "offline", [
        ("grid", 1, partial(Grid, grid.n)),
        ("pod_and_residual", 1, partial(prepare_rom, grid, training, solver.rom.dimension)),
        ("anchors", 1, partial(prepare_anchors, grid, solver.rom, config)),
    ], repeats, warmups)

    by_mu = {row["mu"]: row for row in rows}
    avoided = [mu for mu in order if by_mu[mu]["recovered_by_reuse"]]
    checks = []
    for mu in order:
        if by_mu[mu]["fallback_analytic"]:
            _, coordinates = solver.rom.evaluate(mu)
            checks.append((mu, coordinates, float(np.linalg.norm(coordinates))))

    def check_anchor(state):
        solver.anchors.evaluate(*state)

    components = measure(grid.n, "component", [
        ("avoided_fom_solves", len(avoided), partial(run_batch, grid.solve, avoided)),
        ("extra_anchor_checks", len(checks), partial(run_batch, check_anchor, checks)),
    ], repeats, warmups)
    return online + offline + components


def run_metadata(config, development):
    cpuinfo = Path("/proc/cpuinfo")
    model = "unavailable"
    if cpuinfo.is_file():
        model = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                      if line.startswith("model name")), model)
    return {
        "baseline_commit": config["baseline_commit"],
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "blas": np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"],
        "os": platform.system(), "machine": platform.machine(), "cpu": model,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "thread_environment": {key: os.environ.get(key) for key in
                               ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "development": development,
    }


def parameter_rows(prior, config, holdout):
    categories = [
        (kind, "", prior["parameters"][kind]) for kind in ("training", "calibration")
    ] + [("anchor", "", config["anchors"])]
    categories += [("development", split, prior["parameters"][split]) for split in TEST_SPLITS]
    categories += [("holdout", split, holdout[split]) for split in TEST_SPLITS]
    return [{"dataset": kind, "split": split, "mu": mu}
            for kind, split, parameters in categories for mu in parameters]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--development-only", action="store_true",
                        help="check the original 40 cases and stop before evaluating the holdout")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    prior = load_config()
    training = prior["parameters"]["training"]
    k, tau, m = config["pod_dimension"], config["tolerance"], config["spectral_modes"]
    if (config["grids"][0], k, tau) != (prior["N"], prior["k"], prior["tau"]):
        raise ValueError("The development run must keep the legacy N, k, and tolerance")

    holdout = holdout_parameters(config, prior)
    pointwise, counts, anchor_rows, timing_rows = [], [], [], []
    arrays = {"training_parameters": training}
    for n in config["grids"]:
        grid = Grid(n)
        snapshots, rom = prepare_rom(grid, training, k)
        arrays[f"snapshots_N{n}"] = snapshots
        arrays[f"pod_basis_N{n}"] = rom.basis
        anchors, spectra = prepare_anchors(grid, rom, config)
        anchor_rows.extend(audit_anchors(grid, spectra))
        solver = OnlinePolicies(grid, rom, anchors, tau, m)
        if n == prior["N"]:
            development = [
                audit_case(solver, spectra, config, "development", split, mu)
                for split in TEST_SPLITS for mu in prior["parameters"][split]
            ]
            archive_check = check_development(development)
            counts.extend(summarize(development))
            pointwise.extend(development)
            if args.development_only:
                return
        rows = [
            audit_case(solver, spectra, config, "holdout", split, mu)
            for split in TEST_SPLITS for mu in holdout[split]
        ]
        pointwise.extend(rows)
        counts.extend(summarize(rows))
        if any(row["false_accepts"] or row["bound_violations"] for row in counts):
            raise RuntimeError(f"At least one bound or acceptance failed on grids through N={n}")
        timing_rows.extend(benchmark_grid(
            grid, solver, training, config, [row["mu"] for row in rows], rows
        ))
        print(f"N={n}: audited {len(rows)} new parameters and completed the timing batches.", flush=True)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "parameters.csv", parameter_rows(prior, config, holdout))
    write_csv(out / "pointwise.csv", pointwise)
    write_csv(out / "decision_counts.csv", counts)
    write_csv(out / "anchor_diagnostics.csv", anchor_rows)
    write_csv(out / "timing_batches.csv", timing_rows)
    write_csv(out / "timing_summary.csv", timing_summary(timing_rows))
    write_csv(out / "cost_comparisons.csv", savings_summary(timing_rows))
    np.savez_compressed(out / "training_snapshots.npz", **arrays)
    metadata = run_metadata(config, archive_check)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
