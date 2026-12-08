"""Identical process-pool work for standalone and heterogeneous two-host trials."""

import argparse
import collections
import concurrent.futures as futures
import hashlib
import json
import math
import multiprocessing as mp
import platform
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model
import numpy as np
import psutil
from access import ssh

OUT = model.ROOT / "results/two_parameter"
PROTOCOL = Path(__file__).with_name("protocol.json")


def initialize(state_path, points_path):
    global grids, points
    grids = model.read_state(state_path)
    points = np.load(points_path, mmap_mode="r")


def evaluate_block(block):
    n, lo, hi = block
    start, cpu_start = time.perf_counter(), time.process_time()
    result = np.empty((hi-lo, len(model.RANKS), len(model.FIELDS)))
    for i in range(lo, hi):
        result[i-lo] = model.audit(n, grids[n], points[i])
    return result, dict(worker_s=time.perf_counter()-start, cpu_s=time.process_time()-cpu_start)


class Monitor:
    def __init__(self):
        self.stop_event = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        psutil.cpu_percent()
        while not self.stop_event.wait(1):
            vm = psutil.virtual_memory()
            self.samples.append((psutil.cpu_percent(), vm.available, psutil.swap_memory().used))

    def start(self):
        self.thread.start()

    def finish(self):
        self.stop_event.set()
        self.thread.join()
        return dict(host=platform.node(), samples=len(self.samples),
                    mean_system_cpu_pct=np.mean([v[0] for v in self.samples]) if self.samples else None,
                    min_available_bytes=min((v[1] for v in self.samples), default=None),
                    max_pagefile_used_bytes=max((v[2] for v in self.samples), default=None))


def frame_write(stream, header, data=b""):
    encoded = (json.dumps(dict(header, size=len(data)), separators=(",", ":"))+"\n").encode("ascii")
    stream.write(encoded)
    stream.write(data)
    stream.flush()
    return len(encoded) + len(data)


def frame_read(stream):
    line = stream.readline(8192)
    if not line.endswith(b"\n"):
        raise EOFError("The peer ended the experiment protocol before sending a complete header")
    header = json.loads(line)
    size = header.pop("size")
    if not 0 <= size <= 256*1024**2:
        raise ValueError("Unexpected frame size")
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("Incomplete experiment frame")
    return header, data, len(line)+size


def pool_run(workers, state, points_path, initial, on_result):
    with futures.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                     initializer=initialize, initargs=(state, points_path)) as pool:
        pending = {pool.submit(evaluate_block, b): b for b in initial}
        while pending:
            ready, _ = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
            for task in ready:
                block = pending.pop(task)
                array, stats = task.result()
                replacement = on_result(block, array, stats)
                if replacement is not None:
                    pending[pool.submit(evaluate_block, replacement)] = replacement


def serve():
    reader, writer = sys.stdin.buffer, sys.stdout.buffer
    receive_start = time.perf_counter()
    cfg, raw, _ = frame_read(reader)
    state_receive_s = time.perf_counter() - receive_start
    monitor = Monitor()
    monitor.start()
    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp)/"state.npz"
        state.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        if digest != cfg["state_sha256"]:
            raise ValueError("State transfer checksum mismatch")
        points_path = Path(tmp)/"points.npy"
        points = model.parameters(cfg["count"])
        if hashlib.sha256(points.tobytes()).hexdigest() != cfg["manifest_sha256"]:
            raise ValueError("Remote manifest mismatch")
        np.save(points_path, points)
        frame_write(writer, dict(ready=True, state_sha256=digest, host=platform.node(),
                                 state_receive_s=state_receive_s))
        initial, _, _ = frame_read(reader)

        def complete(block, array, stats):
            frame_write(writer, dict(block=block, stats=stats), array.tobytes())
            replacement, _, _ = frame_read(reader)
            return replacement["block"]

        pool_run(cfg["workers"], state, points_path, initial["blocks"], complete)
    frame_write(writer, dict(finished=True, resources=monitor.finish()))


def remote_run(state, count, workers, manifest, initial, take, record, meta):
    cmd = r"runtime-31210\python.exe experiments\two_parameter\job.py serve"
    start = time.perf_counter()
    phases = {}
    with subprocess.Popen(ssh(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as peer:
        phases["ssh_spawn_s"] = time.perf_counter()-start
        tx = rx = 0
        try:
            raw = state.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            tx += frame_write(peer.stdin, dict(workers=workers, count=count, state_sha256=digest,
                                                manifest_sha256=manifest), raw)
            phases["state_sent_at_s"] = time.perf_counter()-start
            ready, _, size = frame_read(peer.stdout)
            phases["ready_ack_at_s"] = time.perf_counter()-start
            phases["peer_state_receive_s"] = ready.get("state_receive_s")
            rx += size
            if ready.get("state_sha256") != digest:
                raise ValueError("Remote state acknowledgement mismatch")
            tx += frame_write(peer.stdin, dict(blocks=initial))
            while True:
                msg, data, size = frame_read(peer.stdout)
                rx += size
                if msg.get("finished"):
                    meta["B"] = msg["resources"]
                    break
                if "first_result_at_s" not in phases:
                    phases["first_result_at_s"] = time.perf_counter()-start
                n, lo, hi = msg["block"]
                array = np.frombuffer(data, dtype=np.float64).reshape(hi-lo, len(model.RANKS), len(model.FIELDS))
                record("B", (n, lo, hi), array, msg["stats"])
                tx += frame_write(peer.stdin, dict(block=take()))
            if peer.wait(timeout=30):
                raise RuntimeError("Remote executor returned a nonzero exit code")
        except BaseException:
            peer.kill()
            raise
    return dict(application_tx_bytes=tx, application_rx_bytes=rx, phases=phases)


def blocks_for(count, protocol):
    """Dispatch the estimated most expensive blocks first and bound the final tail."""
    blocks = []
    for n, seconds in zip(model.GRIDS, protocol["seconds_per_case"], strict=True):
        size = min(max(1, round(6 / seconds)), max(1, math.ceil(count/(2*sum(protocol["workers"].values())))))
        for lo in range(0, count, size):
            hi = min(count, lo + size)
            blocks.append((seconds * (hi-lo), n, lo, hi))
    return collections.deque((n, lo, hi) for _, n, lo, hi in sorted(blocks, reverse=True))


def verify(output_path, points, seen):
    records = np.load(output_path, mmap_mode="r")
    if not np.all(seen) or not np.all(np.isfinite(records)) or np.min(records) < 0:
        raise ValueError("Missing, nonfinite, or negative pointwise values")
    decisions = hashlib.sha256()
    safety = {}
    true_error = records[:,:,:,0]
    analytic = records[:,:,:,2]
    for j in range(2, 10):
        effective = np.minimum(analytic, records[:,:,:,j])
        for tau in model.TAUS:
            fallback = effective > tau
            decisions.update(np.packbits(fallback).tobytes())
            decisions.update(np.packbits(true_error > tau).tobytes())
            safety[f"{model.FIELDS[j]}_{tau}"] = int(np.count_nonzero(~fallback & (true_error > tau)))
    raw = hashlib.sha256(memoryview(records).cast("B")).hexdigest()
    return dict(manifest_sha256=hashlib.sha256(points.tobytes()).hexdigest(), raw_sha256=raw,
                decision_sha256=decisions.hexdigest(), false_accepts=safety,
                grid_parameters=int(seen.sum()), bound_errors_over_1e_12=int(np.count_nonzero(
                    records[:,:,:,2:10] + 1e-12 < true_error[:,:,:,None])))


def run(mode, count, run_id):
    protocol = json.loads(PROTOCOL.read_text())
    if count not in protocol["counts"] and not run_id.startswith("smoke"):
        raise ValueError("The job size is outside the frozen protocol")
    out = OUT/"runs"/run_id
    out.mkdir(parents=True, exist_ok=True)
    anchor_node = "B" if mode == "B" else "A"
    begin = time.perf_counter()
    monitor = Monitor()
    monitor.start()
    tasks = blocks_for(count, protocol)
    lock = threading.Lock()
    chunks, node_meta = [], {}
    seen = np.zeros((len(model.GRIDS), count), dtype=bool)
    values = np.empty((len(model.GRIDS), count, len(model.RANKS), len(model.FIELDS)))
    points = model.parameters(count)
    manifest = hashlib.sha256(points.tobytes()).hexdigest()

    def take():
        with lock:
            return tasks.popleft() if tasks else None

    def record(node, block, data, stats):
        n, lo, hi = block
        i = model.GRIDS.index(n)
        with lock:
            if np.any(seen[i, lo:hi]):
                raise ValueError("Duplicate block")
            values[i, lo:hi] = data
            seen[i, lo:hi] = True
            chunks.append(dict(node=node, n=n, lo=lo, hi=hi, received_s=time.perf_counter()-begin, **stats))

    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp)/"state.npz"
        points_path = Path(tmp)/"points.npy"
        np.save(points_path, points)
        model.make_state(state)
        setup_s = time.perf_counter()-begin
        transport = {}
        with futures.ThreadPoolExecutor(1) as remote_thread:
            remote = None
            workers = protocol["workers"][anchor_node]
            initial = []
            if mode == "AB":
                remote_workers = protocol["workers"]["B"]
                first_remote = []
                for i in range(max(workers, remote_workers)):
                    if i < workers and (block := take()) is not None:
                        initial.append(block)
                    if i < remote_workers and (block := take()) is not None:
                        first_remote.append(block)
                remote = remote_thread.submit(remote_run, state, count, protocol["workers"]["B"],
                                              manifest, first_remote, take, record, node_meta)
            else:
                initial = [b for _ in range(workers) if (b := take()) is not None]

            def local_result(block, data, stats):
                record(anchor_node, block, data, stats)
                return take()

            pool_run(workers, state, points_path, initial, local_result)
            if remote:
                transport = remote.result()
    dispatch_end = time.perf_counter()-begin
    if mode == "AB" and {c["node"] for c in chunks} != {"A","B"}:
        raise RuntimeError("The dual-host job did not execute on both hosts")
    np.save(out/"pointwise.npy", values)
    integrity = verify(out/"pointwise.npy", points, seen)
    node_meta[anchor_node] = monitor.finish()
    meta = dict(mode=mode, count=count, run_id=run_id, host=socket.gethostname(), setup_s=setup_s,
                dispatch_s=dispatch_end-setup_s, write_verify_s=time.perf_counter()-begin-dispatch_end,
                chunks=chunks, resources=node_meta, transport=transport, integrity=integrity)
    (out/"job.json").write_text(json.dumps(meta, separators=(",",":")), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("A", "B", "AB", "serve"))
    parser.add_argument("count", nargs="?", type=int)
    parser.add_argument("run_id", nargs="?")
    options = parser.parse_args()
    if options.mode == "serve":
        serve()
    else:
        run(options.mode, options.count, options.run_id)
