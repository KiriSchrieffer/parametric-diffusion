"""Two-coefficient diffusion audit. One full solve and one spectrum per query."""

import math
import os
import sys
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.linalg import solve_banded

from parametric_diffusion.fom import _pack_bands, apply_bands, assemble_affine_bands
from parametric_diffusion.rom import build_pod_basis
from parametric_diffusion.spectral_bound import laplacian_eigenvalue, low_spectrum, modal_bound

GRIDS = (1024, 4096, 16384)
RANKS = (4, 8)
MODES = (4, 8, 16)
TAUS = (1e-3, 1e-4, 1e-5)
FIELDS = ("error", "rho", "analytic", "lambda_min", "local4", "local8", "local16",
          "reuse4", "reuse8", "reuse16", "residual_gap", "flux_gap")
SEED = 20261208


def lattice(step, limit):
    return np.array([(i * step, j * step) for i in range(limit + 1)
                     for j in range(limit + 1 - i)])


def parameters(count, seed=SEED):
    """Area-uniform in each triangular shell. Every even prefix is balanced."""
    if count % 2:
        raise ValueError("Use an even number of holdout points")
    random = np.random.default_rng(seed).random((count, 2))
    low, high = np.zeros(count), np.full(count, 0.5)
    low[1::2], high[1::2] = 0.5, 0.9
    radius = np.sqrt(low**2 + (high**2 - low**2) * random[:, 0])
    points = np.column_stack((radius * random[:, 1], radius * (1 - random[:, 1])))
    if len(np.unique(points, axis=0)) != count:
        raise ValueError("Repeated holdout point")
    excluded = set(map(tuple, lattice(0.05, 10))) | set(map(tuple, lattice(0.1, 9)))
    if any(tuple(point) in excluded for point in points):
        raise ValueError("Holdout overlaps training or anchors")
    return points


def operators(n):
    base, first = assemble_affine_bands(n)
    faces = (np.arange(n) + 0.5) / n
    second = _pack_bands(n**2 * np.sin(4 * np.pi * faces))
    return np.stack((base, first, second))


def assemble(ops, mu):
    return ops[0] + mu[0] * ops[1] + mu[1] * ops[2]


def prepare(n, training=None, anchors=None):
    training = lattice(0.05, 10) if training is None else training
    anchors = lattice(0.1, 9) if anchors is None else anchors
    ops = operators(n)
    rhs = np.ones(n - 1)
    snapshots = np.column_stack([solve_banded((1, 1), assemble(ops, p), rhs) for p in training])
    basis = build_pod_basis(snapshots, max(RANKS))
    images = [apply_bands(op, basis) for op in ops]
    reduced = np.stack([basis.T @ image for image in images])
    residual_basis, factor = np.linalg.qr(np.column_stack([rhs] + [-image for image in images]))
    factors = []
    for anchor in anchors:
        values, vectors = low_spectrum(assemble(ops, anchor), max(MODES))
        per_mode = []
        for m in MODES:
            retained = vectors[:, :m]
            low = retained.T @ residual_basis
            tail = residual_basis - retained @ low
            tail_factor = np.linalg.qr(tail, mode="r")
            weighted = np.vstack((low / values[:m, None], tail_factor / values[m]))
            per_mode.append(np.linalg.qr(weighted, mode="r"))
        factors.append(per_mode)
    return dict(ops=ops, basis=basis, reduced=reduced, rhs=rhs, reduced_rhs=basis.T @ rhs,
                residual_basis=residual_basis, factor=factor / math.sqrt(n),
                anchors=anchors, factors=np.array(factors), ell=laplacian_eigenvalue(n))


def make_state(path, grids=GRIDS):
    arrays = {f"n{n}_{name}": value for n in grids for name, value in prepare(n).items()}
    np.savez(path, **arrays)


def read_state(path):
    with np.load(path, allow_pickle=False) as archive:
        grids = {}
        for key in archive.files:
            label, name = key.split("_", 1)
            grids.setdefault(int(label[1:]), {})[name] = archive[key]
    return grids


def flux_reference(n, mu):
    """Independent discrete flux integration with the right Dirichlet condition."""
    faces = (np.arange(n) + 0.5) / n
    diffusivity = 1 + mu[0] * np.sin(2 * np.pi * faces) + mu[1] * np.sin(4 * np.pi * faces)
    x = np.arange(n) / n
    c = np.sum(x / diffusivity) / np.sum(1 / diffusivity)
    return np.cumsum((c - x) / diffusivity)[:-1] / n


def audit(n, state, mu):
    bands = assemble(state["ops"], mu)
    fom = solve_banded((1, 1), bands, state["rhs"])
    values, vectors = low_spectrum(bands, max(MODES))
    root_n = math.sqrt(n)
    flux_gap = np.linalg.norm(fom - flux_reference(n, mu)) / root_n
    distances = np.abs(state["anchors"] - mu).sum(axis=1)
    # Round only for tie-breaking. The correction uses the unrounded distance.
    anchor = int(np.argmin(np.round(distances, 14)))
    floor_mu = 1 - sum(mu)
    floor_anchor = 1 - sum(state["anchors"][anchor])
    transfer = distances[anchor] / (floor_mu * math.sqrt(float(state["ell"]) * floor_anchor))
    base, first, second = state["reduced"]
    reduced = base + mu[0] * first + mu[1] * second
    results = np.empty((len(RANKS), len(FIELDS)))
    for index, k in enumerate(RANKS):
        c = np.linalg.solve(reduced[:k, :k], state["reduced_rhs"][:k])
        padded = np.zeros(max(RANKS))
        padded[:k] = c
        coordinates = state["factor"] @ np.concatenate(([1.0], padded, mu[0]*padded, mu[1]*padded))
        residual = state["residual_basis"] @ coordinates
        rho = float(np.linalg.norm(coordinates))
        rom = state["basis"][:, :k] @ c
        direct = (state["rhs"] - apply_bands(bands, rom)) / root_n
        local = [modal_bound((values[:m+1], vectors[:, :m+1]), residual) for m in MODES]
        at_anchor = np.linalg.norm(state["factors"][anchor] @ coordinates, axis=1)
        reuse = at_anchor + transfer * np.sqrt(rho * at_anchor)
        results[index] = (np.linalg.norm(rom - fom) / root_n, rho,
                          rho / (floor_mu * state["ell"]), rho / values[0],
                          *local, *reuse, np.linalg.norm(direct - residual), flux_gap)
    return results
