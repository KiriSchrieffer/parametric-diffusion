"""Proper orthogonal decomposition and Galerkin projection."""

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from parametric_diffusion.fom import apply_bands, assemble_bands, solve_fom


def build_snapshots(parameters: Iterable[float], n: int) -> NDArray[np.float64]:
    """Stack the full-order interior solutions in parameter order."""
    columns = []
    for mu in parameters:
        _, u = solve_fom(mu, n)
        columns.append(u[1:-1])
    return np.column_stack(columns)


def build_pod_basis(snapshots: NDArray[np.float64], k: int) -> NDArray[np.float64]:
    """Take the first k left singular vectors of the uncentered snapshots."""
    if snapshots.ndim != 2 or not 1 <= k <= min(snapshots.shape):
        raise ValueError("k must be between 1 and the smaller snapshot matrix dimension")
    left_vectors, _, _ = np.linalg.svd(snapshots, full_matrices=False)
    return left_vectors[:, :k]


def solve_rom(mu: float, basis: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Solve on the mesh implied by the basis and return nodes and solution."""
    if basis.ndim != 2 or not 1 <= basis.shape[1] <= basis.shape[0]:
        raise ValueError("basis must have shape (n - 1, k) with 1 <= k <= n - 1")

    n = basis.shape[0] + 1
    bands = assemble_bands(mu, n)
    rhs = np.ones(n - 1)
    reduced_matrix = basis.T @ apply_bands(bands, basis)
    coefficients = np.linalg.solve(reduced_matrix, basis.T @ rhs)

    x = np.linspace(0.0, 1.0, n + 1)
    u = np.zeros_like(x)
    u[1:-1] = basis @ coefficients
    return x, u
