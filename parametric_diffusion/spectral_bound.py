"""Discrete residual bounds from the lowest diffusion eigenmodes."""

from bisect import bisect_left
from math import hypot, pi, sin, sqrt

import numpy as np
from scipy.linalg import eigh_tridiagonal


def laplacian_eigenvalue(n, index=1):
    """Return the index-th Dirichlet Laplacian eigenvalue, starting at one."""
    return (2.0 * n * sin(index * pi / (2.0 * n)))**2


def low_spectrum(bands, modes):
    """Compute m low eigenpairs and the next eigenpair for the tail denominator."""
    if not 1 <= modes < bands.shape[1]:
        raise ValueError("A spectral bound needs retained modes and a nonempty tail")
    return eigh_tridiagonal(
        bands[1], bands[2, :-1], select="i", select_range=(0, modes), lapack_driver="stebz"
    )


def modal_residual_parts(spectrum, scaled_residual):
    """Return the low-mode error norm and the residual norm in its complement."""
    values, vectors = spectrum
    retained = vectors[:, :-1]
    components = retained.T @ scaled_residual
    low_error = float(np.linalg.norm(components / values[:-1]))
    tail_residual = float(np.linalg.norm(scaled_residual - retained @ components))
    return low_error, tail_residual


class AnchorBound:
    """Reuse low modes at nearby parameters using the diffusion form inequality."""

    def __init__(self, n, residual_basis, anchor_spectra):
        parameters = tuple(anchor_spectra)
        if not parameters or tuple(sorted(parameters)) != parameters:
            raise ValueError("Provide spectra in ascending parameter order")

        self.midpoints = tuple((left + right) / 2 for left, right in zip(parameters, parameters[1:]))
        self.entries = []
        for nu, (values, vectors) in anchor_spectra.items():
            retained = vectors[:, :-1]
            low = retained.T @ residual_basis
            tail = residual_basis - retained @ low
            tail_factor = np.linalg.qr(tail, mode="r")
            stacked = np.vstack((low / values[:-1, None], tail_factor / values[-1]))
            weighted_factor = np.linalg.qr(stacked, mode="r")
            weight = 1.0 / sqrt(laplacian_eigenvalue(n) * (1.0 - nu))
            self.entries.append((nu, weighted_factor, weight))

    def evaluate(self, mu, scaled_coordinates, residual_norm):
        """Return the corrected bound, its anchor contribution, and the anchor."""
        nu, factor, weight = self.entries[bisect_left(self.midpoints, mu)]
        anchor_delta = float(np.linalg.norm(factor @ scaled_coordinates))
        correction = abs(mu - nu) * weight / (1.0 - mu) * sqrt(residual_norm * anchor_delta)
        return anchor_delta + correction, anchor_delta, nu


def modal_bound(spectrum, scaled_residual):
    low, tail = modal_residual_parts(spectrum, scaled_residual)
    return hypot(low, tail / spectrum[0][-1])
