"""Conservative finite differences for the one-dimensional diffusion model."""

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_banded


def _pack_bands(scaled_faces: NDArray[np.float64]) -> NDArray[np.float64]:
    # Each face contributes to both of its neighboring flux balances.
    bands = np.zeros((3, scaled_faces.size - 1))
    bands[1] = scaled_faces[:-1] + scaled_faces[1:]
    bands[0, 1:] = -scaled_faces[1:-1]
    bands[2, :-1] = -scaled_faces[1:-1]
    return bands


def assemble_bands(mu: float, n: int) -> NDArray[np.float64]:
    """Assemble the interior operator in SciPy's (1, 1) banded layout.

    The mesh has n equal subintervals and n - 1 interior nodes.
    """
    if n < 1:
        raise ValueError("n must be a positive number of subintervals")
    if not 0.0 <= mu <= 0.9:
        raise ValueError("mu must be in [0, 0.9]")

    h = 1.0 / n
    midpoints = (np.arange(n) + 0.5) * h
    scaled_faces = (1.0 + mu * np.sin(2.0 * np.pi * midpoints)) / h**2

    return _pack_bands(scaled_faces)


def assemble_affine_bands(n: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Pack A0 and A1 for A(mu) = A0 + mu A1 on a fixed mesh."""
    constant = assemble_bands(0.0, n)
    h = 1.0 / n
    midpoints = (np.arange(n) + 0.5) * h
    return constant, _pack_bands(np.sin(2.0 * np.pi * midpoints) / h**2)


def apply_bands(bands: NDArray[np.float64], values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Apply the interior operator to a vector or a matrix of column vectors."""
    if values.ndim not in (1, 2) or values.shape[0] != bands.shape[1]:
        raise ValueError("values must have one row per interior node")

    columns = values[:, None] if values.ndim == 1 else values
    product = bands[1, :, None] * columns
    product[:-1] += bands[0, 1:, None] * columns[1:]
    product[1:] += bands[2, :-1, None] * columns[:-1]
    return product.reshape(values.shape)


def solve_fom(mu: float, n: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the nodal grid and discrete solution, including both boundaries."""
    bands = assemble_bands(mu, n)
    x = np.linspace(0.0, 1.0, n + 1)
    u = np.zeros_like(x)
    if n > 1:
        u[1:-1] = solve_banded((1, 1), bands, np.ones(n - 1))
    return x, u
