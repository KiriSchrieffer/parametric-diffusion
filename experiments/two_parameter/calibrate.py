"""Recheck the previous decisions or measure per-host sustained process throughput."""

import argparse
import csv
import json
import multiprocessing as mp
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model
import numpy as np
import psutil
from threadpoolctl import threadpool_info


def regression():
    path = model.ROOT / "results/pod/spectral/pointwise.csv"
    with path.open() as stream:
        archived = [r for r in csv.DictReader(stream) if r["dataset"] == "holdout"]
    summary = []
    for n in (256, 512, 1024):
        training = [(i/40, 0) for i in range(21)]
        anchors = np.array([(i/10, 0) for i in range(10)])
        state = model.prepare(n, training, anchors)
        counts = np.zeros(2, dtype=int)
        flips = 0
        for row in (r for r in archived if int(r["N"]) == n):
            data = model.audit(n, state, (float(row["mu"]), 0))[0]
            analytic = data[2] > 1e-4
            reuse = analytic and data[8] > 1e-4
            counts += (analytic, reuse)
            flips += int(analytic != bool(int(row["fallback_analytic"])) or
                         reuse != bool(int(row["fallback_reused_modes"])))
        if list(counts) != [98, 47] or flips:
            raise RuntimeError((n, counts, flips))
        summary.append(dict(N=n, cases=200, analytic=int(counts[0]), reuse=int(counts[1]),
                            mismatched_decisions=flips))
    return summary


def init_lane(state_path, barrier):
    global grids, gate
    grids = model.read_state(state_path)
    gate = barrier


def lane(settings):
    index, duration = settings
    points = model.parameters(1024, seed=93000 + index)
    for n in model.GRIDS:
        model.audit(n, grids[n], points[0])
    gate.wait(120)
    start = time.perf_counter()
    count = 0
    times = np.zeros(len(model.GRIDS))
    while time.perf_counter() - start < duration:
        for i, n in enumerate(model.GRIDS):
            before = time.perf_counter()
            model.audit(n, grids[n], points[(count + 1) % len(points)])
            times[i] += time.perf_counter() - before
        count += 1
    return dict(start=start, end=time.perf_counter(), triplets=count,
                grid_seconds=list(times), peak_rss=psutil.Process().memory_info().peak_wset,
                available_bytes=psutil.virtual_memory().available)


def calibrate(duration):
    ctx = mp.get_context("spawn")
    trials = []
    with tempfile.TemporaryDirectory() as tmp:
        state_path = Path(tmp) / "grids.npz"
        start = time.perf_counter()
        model.make_state(state_path)
        setup = time.perf_counter() - start
        for p in (1, 8, 16, 24):
            with ctx.Pool(p, initializer=init_lane, initargs=(state_path, ctx.Barrier(p))) as pool:
                lanes = pool.map(lane, [(i, duration) for i in range(p)], chunksize=1)
            elapsed = max(v["end"] for v in lanes) - min(v["start"] for v in lanes)
            trips = sum(v["triplets"] for v in lanes)
            trial = dict(workers=p, seconds=elapsed, parameters_per_s=trips/elapsed,
                         samples=trips, worker_grid_seconds=(np.sum([v["grid_seconds"] for v in lanes],
                         axis=0)/trips).tolist(), max_worker_rss=max(v["peak_rss"] for v in lanes),
                         min_available_bytes=min(v["available_bytes"] for v in lanes))
            trials.append(trial)
            print(platform.node(), p, round(trial["parameters_per_s"], 2), flush=True)
    return dict(host=platform.node(), python=platform.python_version(), windows=platform.platform(),
                numpy=np.__version__, blas=threadpool_info(), setup_seconds=setup,
                physical_bytes=psutil.virtual_memory().total, logical_cpus=os.cpu_count(), trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("regression", "calibrate"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=15.0)
    args = parser.parse_args()
    result = regression() if args.mode == "regression" else calibrate(args.seconds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(args.mode, "completed", flush=True)
