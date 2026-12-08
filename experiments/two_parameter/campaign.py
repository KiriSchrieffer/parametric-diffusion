"""Rotate modes and sizes, copy B's checked files after timing, audit every trial."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import model
import numpy as np
from access import ssh, copy_from

OUT = model.ROOT / "results/two_parameter"
RUNS = OUT / "runs"


def run_job(mode, count, label):
    directory = RUNS/label
    directory.mkdir(parents=True,exist_ok=True)
    if mode == "B":
        command = rf"runtime-31210\python.exe experiments\two_parameter\launch.py B {count} {label}"
        subprocess.run(ssh(command), check=True)
        for name in ("job.json", "pointwise.npy", "timing.json"):
            source = f"results/two_parameter/runs/{label}/{name}"
            subprocess.run(copy_from(source, directory/name), check=True)
    else:
        subprocess.run([sys.executable,str(HERE/"launch.py"),mode,str(count),label],check=True)
    return json.loads((directory/"timing.json").read_text())


def compare(label, reference):
    directory = RUNS/label
    meta = json.loads((directory/"job.json").read_text())
    canonical = json.loads((reference/"job.json").read_text())
    data = np.load(directory/"pointwise.npy",mmap_mode="r")
    other = np.load(reference/"pointwise.npy",mmap_mode="r")
    if meta["integrity"]["manifest_sha256"] != canonical["integrity"]["manifest_sha256"]:
        raise RuntimeError("Parameter manifests differ")
    if hashlib.sha256(memoryview(data).cast("B")).hexdigest() != meta["integrity"]["raw_sha256"]:
        raise RuntimeError("Result transfer hash mismatch")
    gaps = np.max(np.abs(data-other),axis=(0,1,2))
    mismatch_count = 0
    for tau in model.TAUS:
        for col in range(2,10):
            mismatch_count += np.count_nonzero((np.minimum(data[...,2],data[...,col]) > tau) !=
                                               (np.minimum(other[...,2],other[...,col]) > tau))
        mismatch_count += np.count_nonzero((data[...,0] > tau) != (other[...,0] > tau))
    return dict(reference=reference.name, fields=model.FIELDS, max_absolute_gaps=gaps.tolist(),
                mismatched_decisions=int(mismatch_count),
                identical_floats=meta["integrity"]["raw_sha256"] == canonical["integrity"]["raw_sha256"])


def verified_run(mode, count, label, reference_file):
    directory = RUNS/label
    verified = directory/"comparison.json"
    files = [directory/name for name in ("timing.json","job.json","pointwise.npy")]
    if verified.exists() and reference_file.exists() and all(p.is_file() for p in files):
        try:
            prior = json.loads(verified.read_text())
        except (OSError,ValueError):
            prior = {}
        if prior.get("reference") == reference_file.read_text().strip():
            return
    reference = RUNS/reference_file.read_text().strip() if reference_file.exists() else directory
    # A stopped controller can leave a complete retrieved output before marking it verified.
    if all(p.is_file() for p in files):
        try:
            timing = json.loads(files[0].read_text())
            comparison = compare(label,reference)
        except (OSError,ValueError,KeyError,RuntimeError):
            timing = run_job(mode,count,label)
            comparison = compare(label,reference)
    else:
        timing = run_job(mode,count,label)
        comparison = compare(label,reference)
    if not reference_file.exists():
        pending_reference = reference_file.with_suffix(".tmp")
        pending_reference.write_text(label,encoding="utf-8")
        pending_reference.replace(reference_file)
    pending = verified.with_suffix(".tmp")
    pending.write_text(json.dumps(comparison,indent=2),encoding="utf-8")
    pending.replace(verified)
    print(json.dumps(dict(**timing, mismatch=comparison["mismatched_decisions"],
                          identical=comparison["identical_floats"])),flush=True)


def main(smoke, order_check):
    protocol = json.loads((HERE/"protocol.json").read_text())
    counts = protocol["counts"]
    if order_check:
        for rotation, size_order in enumerate(((2,0,1),(1,0,2)),start=1):
            for size in size_order:
                count = counts[size]
                original_start = (size+1)%3
                for i in range(3):
                    mode = ("A","B","AB")[(original_start+rotation+i)%3]
                    label = f"order-{count}-{rotation:02d}-{mode}"
                    verified_run(mode,count,label,OUT/f"reference_{count}.txt")
        return
    rounds = 1 if smoke else protocol["repeats"]
    for r in range(rounds):
        sizes = [2,0,1]
        for j in range(1 if smoke else 3):
            size = sizes[(j+r)%3]
            count = 256 if smoke else counts[size]
            for t in range(3):
                mode = ("A","B","AB")[(t+r+j)%3]
                label = f"{'smoke' if smoke else 'run'}-{count}-{r+1:02d}-{mode}"
                reference_file = OUT/f"{'smoke_' if smoke else ''}reference_{count}.txt"
                verified_run(mode,count,label,reference_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke",action="store_true")
    group.add_argument("--order-check",action="store_true")
    options = parser.parse_args()
    main(options.smoke,options.order_check)
