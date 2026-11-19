"""Verify the full-residual upper bound on the POD calibration set."""

import csv
import json
from math import isclose, sqrt
from pathlib import Path

import numpy as np

from experiments.calibrate_pod import CALIBRATION_PARAMETERS, DIMENSIONS, N, TRAINING_PARAMETERS
from experiments.output import write_csv
from parametric_diffusion.fom import assemble_bands, solve_fom
from parametric_diffusion.rom import build_pod_basis, residual_bound, solve_rom


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "pod_evaluation.json"
POD_RESULTS = ROOT / "results" / "pod"
OUTPUT = POD_RESULTS / "evaluation"
TEST_SPLITS = ("in_range", "out_of_range")


def load_config(path=CONFIG):
    config = json.loads(path.read_text(encoding="utf-8"))
    parameters = config["parameters"]
    splits = ("training", "calibration", *TEST_SPLITS)
    if set(parameters) != set(splits):
        raise ValueError("The configuration must contain the four parameter splits")

    all_mu = [mu for split in splits for mu in parameters[split]]
    if len(set(all_mu)) != len(all_mu):
        raise ValueError("The parameter splits contain duplicate or overlapping values")
    if not all(0.0 <= mu <= 0.9 for mu in all_mu):
        raise ValueError("Every parameter must be in the benchmark domain [0, 0.9]")

    if config["N"] != N or config["h"] != 1.0 / N:
        raise ValueError("The evaluation must use the same grid as POD calibration")
    if tuple(parameters["training"]) != TRAINING_PARAMETERS:
        raise ValueError("The configured training parameters differ from POD calibration")
    if tuple(parameters["calibration"]) != CALIBRATION_PARAMETERS:
        raise ValueError("The configured calibration parameters differ from POD calibration")
    if any(len(parameters[split]) != 20 for split in TEST_SPLITS):
        raise ValueError("Each test split must contain 20 points")
    lo, hi = min(parameters["training"]), max(parameters["training"])
    if not all(lo <= mu <= hi for mu in parameters["in_range"]):
        raise ValueError("The in-range test split must lie in the training interval")
    if not all(hi < mu for mu in parameters["out_of_range"]):
        raise ValueError("The out-of-range test split must lie above the training interval")
    if config["k"] not in DIMENSIONS or not np.isfinite(config["tau"]) or config["tau"] <= 0:
        raise ValueError("The test needs a calibrated dimension and a positive finite tolerance")
    return config


def load_modes(config):
    training = config["parameters"]["training"]
    with np.load(POD_RESULTS / "training_snapshots.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["parameters"], training):
            raise ValueError("Snapshot columns must match the frozen training parameters")
        snapshots = archive["snapshots"]
    if snapshots.shape != (config["N"] - 1, len(training)) or not np.isfinite(snapshots).all():
        raise ValueError("The snapshot matrix does not match the frozen grid and training set")
    return build_pod_basis(snapshots, max(DIMENSIONS))


def measure_parameter(mu, n, bases):
    _, u_fom = solve_fom(mu, n)
    bands = assemble_bands(mu, n)
    for k, basis in bases.items():
        _, u_rom = solve_rom(mu, basis)
        rho_h, alpha_h, delta = residual_bound(mu, bands, u_rom[1:-1])
        difference = u_fom - u_rom
        e_h = sqrt(1.0 / n) * float(np.linalg.norm(difference))
        yield {
            "mu": mu,
            "k": k,
            "e_h": e_h,
            "rho_h": rho_h,
            "alpha_h": alpha_h,
            "Delta": delta,
            "covered": e_h <= delta,
        }, difference


def check_prior_errors(rows):
    with (POD_RESULTS / "calibration.csv").open(encoding="utf-8", newline="") as handle:
        prior = {
            (float(row["mu"]), int(row["k"])): float(row["e_h"])
            for row in csv.DictReader(handle)
        }
    if {(row["mu"], row["k"]) for row in rows} != prior.keys():
        raise ValueError("The evaluated calibration cases must match the archived cases")

    gaps = []
    for row in rows:
        key = row["mu"], row["k"]
        expected = prior[key]
        if not isclose(row["e_h"], expected, rel_tol=1e-7, abs_tol=5e-14):
            raise RuntimeError(
                f"Calibration error mismatch at mu={key[0]}, k={key[1]}: "
                f"{row['e_h']:.9e} versus {expected:.9e}"
            )
        gaps.append(abs(row["e_h"] - expected))
    return max(gaps)


def measure_calibration(config, modes):
    bases = {k: modes[:, :k] for k in DIMENSIONS}
    rows = [
        row
        for mu in config["parameters"]["calibration"]
        for row, _ in measure_parameter(mu, config["N"], bases)
    ]
    return rows, check_prior_errors(rows)


def main():
    config = load_config()
    rows, prior_gap = measure_calibration(config, load_modes(config))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "calibration_bounds.csv", rows)
    for k in DIMENSIONS:
        cases = [row for row in rows if row["k"] == k]
        worst = max(cases, key=lambda row: row["e_h"])
        passed = sum(row["covered"] for row in cases)
        print(f"k={k}: covered {passed}/{len(cases)}, max e_h={worst['e_h']:.9e} at mu={worst['mu']}")
    print(f"Largest absolute difference from D3–D4: {prior_gap:.3e}")
    for row in rows:
        if not row["covered"]:
            print(f"Bound violation: {row}")


if __name__ == "__main__":
    main()
