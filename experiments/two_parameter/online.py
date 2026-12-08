"""Independent single-core online timings, excluding reference audits and setup."""

import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import model
import numpy as np
import psutil
from scipy.linalg import solve_banded
from summarize import OUT, save_rows


def query(n, s, mu, method, k=4, tau=1e-4):
    if method != "fom":
        matrices = s["reduced"][:,:k,:k]
        coefficients = np.linalg.solve(matrices[0]+mu[0]*matrices[1]+mu[1]*matrices[2],s["reduced_rhs"][:k])
        weights = np.zeros(1+3*max(model.RANKS))
        weights[0] = 1
        for index,scale in enumerate((1,mu[0],mu[1])):
            start = 1+index*max(model.RANKS)
            weights[start:start+k] = scale*coefficients
        coordinates = s["factor"] @ weights
        rho = np.linalg.norm(coordinates)
        floor = 1-sum(mu)
        accept = rho/(floor*s["ell"]) <= tau
        if not accept and method=="reuse8":
            distances = np.abs(s["anchors"]-mu).sum(axis=1)
            a = int(np.argmin(np.round(distances,14)))
            d = np.linalg.norm(s["factors"][a,model.MODES.index(8)] @ coordinates)
            correction = distances[a]/(floor*math.sqrt(s["ell"]*(1-sum(s["anchors"][a]))))
            accept = d+correction*math.sqrt(rho*d) <= tau
        if accept:
            return s["basis"][:,:k] @ coefficients, False
    return solve_banded((1,1),model.assemble(s["ops"],mu),s["rhs"]), True


def main():
    process = psutil.Process()
    cpu = min(process.cpu_affinity())
    process.cpu_affinity([cpu])
    count, rounds = 2048, 9
    points = model.parameters(count)
    methods = ("fom","analytic","reuse8")
    rows = []
    for n in model.GRIDS:
        state = model.prepare(n)
        with np.load(OUT/f"pointwise_N{n}.npz") as archive:
            audit = archive["values"][:count,0,:]
        expected = dict(fom=count,analytic=int((audit[:,2]>1e-4).sum()),
                        reuse8=int((np.minimum(audit[:,2],audit[:,8])>1e-4).sum()))
        rng = np.random.default_rng(7612)
        for repeat in range(rounds+2):
            order = rng.permutation(count)
            for j in range(3):
                method = methods[(j+repeat)%3]
                calls = 0
                checksum = 0.0
                start = time.perf_counter()
                for i in order:
                    returned, fallback = query(n,state,points[i],method)
                    calls += fallback
                    checksum += returned[(n-1)//2]
                elapsed = time.perf_counter()-start
                if calls != expected[method] or not np.isfinite(checksum):
                    raise RuntimeError("Online actions disagree with the archived numerical audit")
                if repeat>=2:
                    rows.append(dict(N=n,host="A",logical_cpu=cpu,k=4,m=8,tau=1e-4,
                                     queries=count,repeat=repeat-1,method=method,fallback=calls,
                                     elapsed_s=elapsed,checksum=checksum))
    save_rows(OUT/"online_timing.csv",rows)


if __name__ == "__main__":
    main()
