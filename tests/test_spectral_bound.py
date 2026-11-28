import unittest
from math import sqrt

import numpy as np
from scipy.linalg import solve_banded

from parametric_diffusion.fom import apply_bands, assemble_affine_bands, assemble_bands
from parametric_diffusion.rom import AffinePOD, build_pod_basis, build_snapshots
from parametric_diffusion.spectral_bound import AnchorBound, low_spectrum, modal_bound


class SpectralBoundTest(unittest.TestCase):
    def test_first_omitted_mode_makes_the_tail_inequality_sharp(self):
        n, m = 64, 4
        bands = assemble_bands(0.63, n)
        values, vectors = low_spectrum(bands, m)
        scaled_residual = 2 * vectors[:, 0] - 3 * vectors[:, m]
        bound = modal_bound((values, vectors), scaled_residual)
        error = np.linalg.norm(solve_banded((1, 1), bands, scaled_residual))
        self.assertAlmostEqual(error, bound, places=12)
        self.assertLess(bound, np.linalg.norm(scaled_residual) / values[0])

    def test_compressed_bound_agrees_with_direct_anchor_bound(self):
        n, m = 64, 8
        bands0, bands1 = assemble_affine_bands(n)
        training = [i / 40 for i in range(21)]
        basis = build_pod_basis(build_snapshots(training, n), 4)
        rhs = np.ones(n - 1)
        rom = AffinePOD(basis, bands0, bands1, rhs)
        spectra = {nu: low_spectrum(assemble_bands(nu, n), m) for nu in (0.4, 0.6, 0.8)}
        anchors = AnchorBound(n, rom.residual_basis, spectra)

        for mu, nearest in ((0.42, 0.4), (0.5, 0.4), (0.6, 0.6), (0.82, 0.8)):
            with self.subTest(mu=mu):
                bands = assemble_bands(mu, n)
                coefficients, coordinates = rom.evaluate(mu)
                residual = (rhs - apply_bands(bands, basis @ coefficients)) / sqrt(n)
                rho = float(np.linalg.norm(coordinates))
                corrected, reference, nu = anchors.evaluate(mu, coordinates, rho)
                np.testing.assert_allclose(rom.residual_basis @ coordinates, residual, atol=2e-13)
                self.assertEqual(nearest, nu)
                self.assertAlmostEqual(reference, modal_bound(spectra[nu], residual), places=12)
                self.assertLessEqual(np.linalg.norm(solve_banded((1, 1), bands, residual)), corrected)
                if mu == nu:
                    self.assertEqual(corrected, reference)
