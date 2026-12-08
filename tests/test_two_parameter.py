"""Independent small-matrix checks for the second coefficient and anchor transfer."""

import unittest

from experiments.two_parameter import model
import numpy as np


def dense_operator(n, point):
    faces = (np.arange(n) + 0.5) / n
    values = (1 + point[0]*np.sin(2*np.pi*faces) + point[1]*np.sin(4*np.pi*faces))*n**2
    return np.diag(values[:-1]+values[1:]) - np.diag(values[1:-1],1) - np.diag(values[1:-1],-1)


def dense_modal(values, vectors, residual, m):
    coordinates = vectors.T @ residual
    low = np.sum((coordinates[:m]/values[:m])**2)
    tail = np.sum(coordinates[m:]**2) / values[m]**2
    return np.sqrt(low+tail)


class TwoParameterBoundTest(unittest.TestCase):
    def test_all_ranks_and_modes_match_dense_independent_arithmetic(self):
        n = 48
        state = model.prepare(n)
        point = np.array([0.327,0.184])
        operator = dense_operator(n,point)
        eig, vectors = np.linalg.eigh(operator)
        rhs = np.ones(n-1)
        exact = np.linalg.solve(operator,rhs)
        anchor = np.array([0.3,0.2])
        anchor_eig, anchor_vectors = np.linalg.eigh(dense_operator(n,anchor))
        audit = model.audit(n,state,point)
        for row,k in zip(audit,model.RANKS,strict=True):
            v = state["basis"][:,:k]
            rom = v @ np.linalg.solve(v.T @ operator @ v,v.T @ rhs)
            residual = (rhs-operator@rom)/np.sqrt(n)
            rho = np.linalg.norm(residual)
            alpha = (1-sum(point))*4*n**2*np.sin(np.pi/(2*n))**2
            expected = [np.linalg.norm(exact-rom)/np.sqrt(n),rho,rho/alpha,rho/eig[0]]
            expected.extend(dense_modal(eig,vectors,residual,m) for m in model.MODES)
            for m in model.MODES:
                d = dense_modal(anchor_eig,anchor_vectors,residual,m)
                correction = np.linalg.norm(point-anchor,ord=1)/np.sqrt(alpha*(1-sum(point))*(1-sum(anchor)))
                expected.append(d+correction*np.sqrt(rho*d))
            np.testing.assert_allclose(row[:10],expected,rtol=1e-8,atol=2e-12)
            self.assertLess(row[-1],1e-12)

    def test_nested_manifest_with_both_strata(self):
        points = model.parameters(512)
        np.testing.assert_array_equal(points[:128],model.parameters(128))
        total = points.sum(axis=1)
        self.assertTrue(np.all(total[::2]<=0.5))
        self.assertTrue(np.all((total[1::2]>0.5)&(total[1::2]<=0.9)))


if __name__=="__main__":
    unittest.main()
