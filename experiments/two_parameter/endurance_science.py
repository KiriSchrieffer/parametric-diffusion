"""Deterministic, one-thread numerical tasks for the MS-02U endurance study."""

from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model  # pins BLAS threads before importing numpy or scipy
import numpy as np
from scipy.linalg import solve_banded
from parametric_diffusion.fom import apply_bands
from parametric_diffusion.rom import build_pod_basis
from parametric_diffusion.spectral_bound import laplacian_eigenvalue, low_spectrum


GRIDS = model.GRIDS
BUDGETS = (8, 24, 48)
POOL_SIZE = 4096
TAU = 1e-4
SEED = 20261210
ANCHORS = model.lattice(0.1, 9)
ORIGINAL = model.lattice(0.05, 10)
SHELLS = ((0.0, 0.5), (0.5, 0.75), (0.75, 0.9))


def _clock():
    return time.perf_counter(), time.process_time()


def _duration(clock):
    return dict(elapsed_s=time.perf_counter() - clock[0], cpu_s=time.process_time() - clock[1])


def _digest(values):
    return sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _save(path, arrays=None, document=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with tmp.open("wb") as out:
            if document is not None:
                out.write(json.dumps(document, allow_nan=False).encode("utf-8"))
            else:
                np.savez(out, **arrays)
        # Short-lived readers on Windows may open without delete sharing.
        for attempt in range(12):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 11:
                    raise
                time.sleep(.05)
    finally:
        tmp.unlink(missing_ok=True)


@lru_cache(maxsize=32)
def _read(path):
    with np.load(path, allow_pickle=False) as packed:
        return dict(packed.items())


def _points(rep, stream, stratum, start, count):
    if rep < 0 or start < 0 or count < 1 or stratum not in (0, 1, 2):
        raise ValueError("invalid parameter stream indices")
    # Two raw doubles per point; a split block exactly reproduces a contiguous draw.
    gen = np.random.PCG64(np.random.SeedSequence([SEED, rep, stream, stratum]))
    gen.advance(2 * start)
    uv = np.random.Generator(gen).random((count, 2))
    lo, hi = SHELLS[stratum]
    s = np.sqrt(lo * lo + (hi * hi - lo * lo) * uv[:, 0])
    return np.column_stack((s * uv[:, 1], s * (1.0 - uv[:, 1])))


def _grid_path(stage, n):
    return Path(stage) / "cache" / f"grid_{n}.npz"


def _model_path(stage, rep, method, budget, n):
    tag = "baseline" if method == "baseline" else f"r{rep}_{method}_{budget}"
    return Path(stage) / "cache" / f"{tag}_N{n}.npz"


def _full(grid, mu):
    return solve_banded((1, 1), model.assemble(grid["ops"], mu), grid["rhs"], check_finite=False)


def _fit(grid, snaps, rank=8):
    n = len(grid["rhs"]) + 1
    basis = np.ascontiguousarray(build_pod_basis(snaps, rank))
    images = [apply_bands(op, basis) for op in grid["ops"]]
    reduced = np.stack([basis.T @ im for im in images])
    q, r = np.linalg.qr(np.column_stack([grid["rhs"]] + [-im for im in images]))
    vals = grid["eigenvalues"]
    # Equivalent to low-mode weights plus the orthogonal tail at lambda_9.
    # This form adds positive squares and avoids subtracting near-equal norms.
    projections = (grid["eigenrows"] @ q).reshape(len(ANCHORS), 8, -1)
    scales = np.sqrt(1 / vals[:, :8]**2 - 1 / vals[:, 8, None]**2)
    return dict(basis=basis, reduced=reduced, reduced_rhs=basis.T @ grid["rhs"],
                factor=r / math.sqrt(n), weighted=projections * scales[:, :, None],
                lambda9=vals[:, 8].copy(), ell=np.array(laplacian_eigenvalue(n)))


def prepare_shared(stage_dir):
    """Build immutable common operators, baseline snapshots and anchor spectra."""
    clock = _clock()
    for n in GRIDS:
        path = _grid_path(stage_dir, n)
        grid = dict(ops=model.operators(n), rhs=np.ones(n - 1))
        grid["snapshots"] = np.column_stack([_full(grid, p) for p in ORIGINAL])
        vals, rows = [], []
        for p in ANCHORS:
            v, u = low_spectrum(model.assemble(grid["ops"], p), 8)
            vals.append(v)
            rows.append(u[:, :8].T)
        grid.update(eigenvalues=np.array(vals), eigenrows=np.vstack(rows))
        _save(path, grid)
        _save(_model_path(stage_dir, 0, "baseline", 0, n), _fit(grid, grid["snapshots"]))
    # Sorted pairs for exact disjointness checks against previous holdout and offline data.
    excluded = np.vstack([model.parameters(102400), ORIGINAL, ANCHORS])
    _save(Path(stage_dir) / "cache" / "exclude.npz", {"points": excluded[np.argsort(excluded[:, 0])]})
    return dict(grids=list(GRIDS), training=len(ORIGINAL), anchors=len(ANCHORS), seed=SEED,
                rank=[4, 8], modes=8, tau=TAU, budgets=list(BUDGETS), **_duration(clock))


def _disjoint(points, sorted_reference):
    x = sorted_reference[:, 0]
    left = x.searchsorted(points[:, 0])
    right = x.searchsorted(points[:, 0], side="right")
    for i in np.flatnonzero(left < right):
        if np.any(sorted_reference[left[i]:right[i], 1] == points[i, 1]):
            raise ValueError("parameter overlap with reserved data")
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("duplicate point within a parameter block")


def _geometry(n, points):
    distances = np.abs(points[:, None, :] - ANCHORS).sum(axis=2)
    ids = np.argmin(np.round(distances, 14), axis=1)
    floor = 1 - points.sum(axis=1)
    d = distances[np.arange(len(points)), ids]
    transfer = d / (floor * np.sqrt(laplacian_eigenvalue(n) * (1 - ANCHORS[ids].sum(axis=1))))
    return ids, floor, transfer


def _coefficients(fit, points, k):
    matrices = fit["reduced"][:, :k, :k]
    p0, p1 = points.T
    systems = matrices[0] + p0[:, None, None] * matrices[1] + p1[:, None, None] * matrices[2]
    rhs = np.broadcast_to(fit["reduced_rhs"][:k, None], (len(points), k, 1))
    return np.linalg.solve(systems, rhs)[:, :, 0]


def _bounds(fit, points, geom, k):
    ids, floor, transfer = geom
    c = _coefficients(fit, points, k)
    r = fit["reduced"].shape[1]
    weights = np.zeros((len(points), 1 + 3 * r))
    weights[:, 0] = 1
    for j, scale in enumerate((1, points[:, 0, None], points[:, 1, None])):
        weights[:, 1+j*r:1+j*r+k] = scale * c
    coord = weights @ fit["factor"].T
    rho = np.linalg.norm(coord, axis=1)
    low = np.einsum("bji,bi->bj", fit["weighted"][ids], coord)
    d = np.hypot(rho / fit["lambda9"][ids], np.linalg.norm(low, axis=1))
    return c, np.minimum(rho / (floor * fit["ell"]), d + transfer * np.sqrt(rho * d))


def _train(stage_dir, rep, method, primary_only):
    if method not in ("uniform", "adaptive"):
        raise ValueError(method)
    clock = _clock()
    n = max(GRIDS)
    grid = _read(_grid_path(stage_dir, n))
    pool = _points(rep, 1, 1, 0, POOL_SIZE)
    holdout_hashes = []
    if not primary_only:
        excluded = _read(Path(stage_dir) / "cache" / "exclude.npz")["points"]
        _disjoint(pool, excluded)
        for s in range(3):
            test = _points(rep, 3, s, 0, 8192)
            _disjoint(test, excluded)
            _disjoint(test, _sorted_pool(rep))
            holdout_hashes.append(_digest(test))
    geom = _geometry(n, pool)
    mask = np.ones(POOL_SIZE, dtype=bool)
    order = np.random.default_rng([SEED, rep, 2]).permutation(POOL_SIZE)
    chosen = []
    originals = grid["snapshots"]
    limit = 24 if primary_only else max(BUDGETS)
    snaps = np.empty((n-1, len(ORIGINAL)+limit), order="F")
    snaps[:, :len(ORIGINAL)] = originals
    current = _read(_model_path(stage_dir, 0, "baseline", 0, n))
    milestones = {}
    for b in range(1, limit+1):
        if method == "adaptive":
            _, bound = _bounds(current, pool, geom, 4)
            if not np.isfinite(bound).all():
                raise RuntimeError("nonfinite development-pool bound")
            idx = int(np.argmax(np.where(mask, bound, -np.inf)))
        else:
            idx = int(order[b-1])
        mask[idx] = False
        chosen.append(idx)
        snaps[:, len(ORIGINAL)+b-1] = _full(grid, pool[idx])
        rank = 8 if b in BUDGETS else 4
        current = _fit(grid, snaps[:, :len(ORIGINAL)+b], rank)
        if b in BUDGETS and not primary_only:
            _save(_model_path(stage_dir, rep, method, b, n), current)
            milestones[str(b)] = _duration(clock)
    selected = pool[chosen]
    path = Path("selections") / f"rep{rep}_{method}.json"
    if primary_only:
        measured = _duration(clock)
        matched = None
        record = Path(stage_dir) / path
        if record.exists():
            expected = json.loads(record.read_text(encoding="utf-8"))
            matched = expected["candidate_ids"][:limit] == chosen and expected["pool_sha256"] == _digest(pool)
            if not matched:
                raise RuntimeError("Repeated +24 development selection differs from stored training manifest")
        return dict(rep=rep, n=n, method=method, count=limit, candidate_ids=chosen,
                    selection_sha256=_digest(selected), matched_recorded_selection=matched, **measured)
    for n in GRIDS[:-1]:
        grid = _read(_grid_path(stage_dir, n))
        extra = np.column_stack([_full(grid, p) for p in selected])
        for b in BUDGETS:
            fit = _fit(grid, np.column_stack([grid["snapshots"], extra[:, :b]]))
            _save(_model_path(stage_dir, rep, method, b, n), fit)
    result = dict(rep=rep, method=method, pool_sha256=_digest(pool), pool_size=POOL_SIZE,
                  holdout_per_stratum=8192, holdout_sha256=holdout_hashes,
                  selection_sha256=_digest(selected), selection_path=path.as_posix(),
                  fine_grid_milestones=milestones, **_duration(clock))
    _save(Path(stage_dir)/path, document=dict(**result, candidate_ids=chosen,
                                              parameters=selected.tolist(), seed=SEED))
    return result


def prepare_rep(stage_dir, rep, method):
    """Select nested training sets and persist both ranks from a common SVD."""
    return _train(stage_dir, rep, method, primary_only=False)


def prepare_primary(stage_dir, rep, method):
    """Measure the incremental production-grid +24 path from the frozen baseline."""
    return _train(stage_dir, rep, method, primary_only=True)


@lru_cache(maxsize=16)
def _sorted_pool(rep):
    p = _points(rep, 1, 1, 0, POOL_SIZE)
    return p[np.argsort(p[:, 0])]


def audit_block(stage_dir, rep, n, stratum, start, count):
    clock = _clock()
    points = _points(rep, 3, stratum, start, count)
    _disjoint(points, _read(Path(stage_dir) / "cache" / "exclude.npz")["points"])
    _disjoint(points, _sorted_pool(rep))
    grid = _read(_grid_path(stage_dir, n))
    methods = [("baseline", 0)] + [(m, b) for m in ("uniform", "adaptive") for b in BUDGETS]
    fits = [_read(_model_path(stage_dir, rep, m, b, n)) for m, b in methods]
    errors = np.empty((len(methods), 2, count))
    bounds = np.empty_like(errors)
    flux = np.empty(count)
    for begin in range(0, count, 32):
        win = slice(begin, begin+32)
        pp = points[win]
        geom = _geometry(n, pp)
        full = np.stack([_full(grid, p) for p in pp])
        ref = np.stack([model.flux_reference(n, p) for p in pp])
        flux[win] = np.linalg.norm(full-ref, axis=1) / math.sqrt(n)
        for i, fit in enumerate(fits):
            for j, rank in enumerate((4, 8)):
                c, bounds[i, j, win] = _bounds(fit, pp, geom, rank)
                rom = c @ fit["basis"][:, :rank].T
                errors[i, j, win] = np.linalg.norm(rom-full, axis=1) / math.sqrt(n)
    if not all(np.isfinite(a).all() for a in (errors, bounds, flux)):
        raise ValueError("nonfinite held-out results")
    accepted, within = bounds <= TAU, errors <= TAU
    numerics = sha256()
    for values in (points, errors, bounds, flux):
        numerics.update(values.tobytes(order="C"))
    records = []
    for i, (method, budget) in enumerate(methods):
        for j, rank in enumerate((4, 8)):
            a, w = accepted[i, j], within[i, j]
            gap = errors[i, j]-bounds[i, j]
            records.append(dict(method=method, budget=budget, k=rank, accepted=int(a.sum()),
                                within_tolerance=int(w.sum()), necessary_fallback=int((~a & ~w).sum()),
                                conservative_fallback=int((~a & w).sum()), false_accept=int((a & ~w).sum()),
                                violations_gt_1e_12=int((gap > 1e-12).sum()),
                                max_error=float(errors[i,j].max()), max_bound_violation=max(0.,float(gap.max()))))
    ia, iu = methods.index(("adaptive",24)), methods.index(("uniform",24))
    a, u = accepted[ia,0], accepted[iu,0]
    paired = dict(adaptive_only=int((a & ~u).sum()), uniform_only=int((u & ~a).sum()))
    pointwise = None
    if n == max(GRIDS):
        path = Path("pointwise") / f"rep{rep}" / f"s{stratum}_{start}_{count}.npz"
        pointwise = path.as_posix()
        _save(Path(stage_dir)/path, dict(points=points, error=errors, bound=bounds, flux_gap=flux,
              method=np.array([m for m,b in methods]), budget=np.array([b for m,b in methods]), ranks=np.array([4,8])))
    return dict(rep=rep, n=n, stratum=stratum, start=start, count=count, points_sha256=_digest(points),
                numerical_sha256=numerics.hexdigest(),
                records=records, max_flux_gap=float(flux.max()), paired=paired, pointwise=pointwise, **_duration(clock))


def online_block(stage_dir, rep, n, method, start, count):
    """Scalar online solve, including returned vectors, checked against a deterministic stream."""
    clock = _clock()
    if method not in ("fom", "baseline", "uniform", "adaptive") or count <= 0 or start < 0:
        raise ValueError("invalid online request")
    grid = _read(_grid_path(stage_dir, n))
    fit = None if method == "fom" else _read(_model_path(stage_dir, rep, method, 24, n))
    offsets = np.arange(start, start+count)
    points = np.empty((count, 2))
    for s in range(3):
        mask = offsets % 3 == s
        if mask.any():
            points[mask] = _points(rep, 4, s, int(offsets[mask][0]//3), int(mask.sum()))
    fallback, checksum = 0, 0.
    execution = _clock()
    for mu in points:
        accepted = False
        if fit is not None:
            k, r = 4, len(fit["reduced_rhs"])
            matrices = fit["reduced"][:, :k, :k]
            c = np.linalg.solve(matrices[0] + mu[0]*matrices[1] + mu[1]*matrices[2], fit["reduced_rhs"][:k])
            w = np.zeros(1 + 3*r)
            w[0] = 1
            for j, scale in enumerate((1, *mu)):
                w[1+j*r:1+j*r+k] = scale*c
            q = fit["factor"] @ w
            rho, floor = np.linalg.norm(q), 1. - mu.sum()
            accepted = rho / (floor * fit["ell"]) <= TAU
            if not accepted:
                ids, _, transfer = _geometry(n, mu[None,:])
                idx = ids[0]
                d = math.hypot(rho/fit["lambda9"][idx], np.linalg.norm(fit["weighted"][idx] @ q))
                accepted = d + transfer[0]*math.sqrt(rho*d) <= TAU
        if accepted:
            vector = fit["basis"][:, :4] @ c
        else:
            vector = _full(grid, mu)
            fallback += 1
        checksum += float(vector[(n-1)//2])
    if not math.isfinite(checksum):
        raise ValueError("nonfinite online checksum")
    return dict(rep=rep,n=n,method=method,start=start,count=count,fallback=fallback,checksum=checksum,
                query_s=_duration(execution)["elapsed_s"], points_sha256=_digest(points), **_duration(clock))
