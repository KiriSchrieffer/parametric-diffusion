"""Pull completed results and live telemetry over the study's existing SSH link."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from access import ssh

RUNS = HERE.parents[1] / "results" / "endurance" / "runs"
EXCLUDED = {"cache", "__pycache__", ".collector"}


def inventory(root):
    files = {}
    for directory, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in EXCLUDED and not d.startswith(".")]
        for name in names:
            if name.startswith(".") or name.endswith((".tmp", ".part", ".lock")):
                continue
            path = Path(directory) / name
            if path.is_file() and not path.is_symlink():
                files[path.relative_to(root).as_posix()] = path
    return files


def signature(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns // 1_000_000]


def tail_digest(path, end):
    with path.open("rb") as stream:
        start = max(0, end - 256)
        stream.seek(start)
        return hashlib.sha256(stream.read(end - start)).hexdigest()


def emit(root, known, stream):
    if not root.is_dir():
        raise FileNotFoundError(root)
    manifest = []
    total = 0
    more = False
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, path in inventory(root).items():
            size, mtime = signature(path)
            old = known.get(name, [])
            if old[:2] == [size, mtime]:
                continue
            offset = 0
            if len(old) == 3 and 0 < old[0] < size and tail_digest(path, old[0]) == old[2]:
                offset = old[0]
            if total and total + size - offset > 64 * 1024**2:
                more = True
                continue
            with path.open("rb") as src, archive.open(str(len(manifest)), "w", force_zip64=True) as dst:
                src.seek(offset)
                remaining = size - offset
                while remaining:
                    chunk = src.read(min(remaining, 1024**2))
                    if not chunk:
                        raise OSError(f"{name} changed while being read")
                    dst.write(chunk)
                    remaining -= len(chunk)
            total += size - offset
            manifest.append([name, size, mtime, offset])
        archive.writestr("manifest.json", json.dumps({"files": manifest, "more": more}))


def collect(root, remote_command):
    root.mkdir(parents=True, exist_ok=True)
    known = {}
    for name, path in inventory(root).items():
        sig = signature(path)
        if path.suffix.lower() in {".csv", ".jsonl", ".log"}:
            sig.append(tail_digest(path, sig[0]))
        known[name] = sig
    with tempfile.TemporaryFile() as payload:
        subprocess.run(remote_command, input=json.dumps(known).encode(), stdout=payload, check=True,
                       timeout=300)
        payload.seek(0)
        with zipfile.ZipFile(payload) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            for index, (name, size, mtime, offset) in enumerate(manifest["files"]):
                path = (root / name).resolve()
                if not path.is_relative_to(root.resolve()):
                    raise ValueError("Invalid archive path")
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + ".part")
                if offset and path.stat().st_size != offset:
                    raise OSError("Mirror offset mismatch")
                try:
                    with archive.open(str(index)) as src, (path if offset else tmp).open("ab" if offset else "wb") as out:
                        while chunk := src.read(1024**2):
                            out.write(chunk)
                        if out.tell() != size:
                            raise OSError("Mirror length mismatch")
                    if not offset:
                        tmp.replace(path)
                    os.utime(path, ns=(time.time_ns(), mtime * 1_000_000))
                except Exception:
                    if offset:
                        with path.open("r+b") as restore:
                            restore.truncate(offset)
                    else:
                        tmp.unlink(missing_ok=True)
                    raise
    return manifest


def plot_finished_run(root):
    with (root / "events.jsonl").open(encoding="utf-8") as src:
        start = next((json.loads(line)["utc"] for line in src if '"event":"formal_start"' in line), None)
    if not start:
        return
    import csv
    from datetime import datetime
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def rows(filename):
        with (root / filename).open(encoding="utf-8-sig", newline="") as src:
            return list(csv.DictReader(src))

    minutes = rows("minute-series.csv")
    fixed = rows("fixed-batches.csv")
    if not minutes:
        return
    started = datetime.fromisoformat(start)
    hours = [(int(row["minute"])-0.5)/60 for row in minutes]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 6), constrained_layout=True)
    for ax, field, label, color in zip(axes, ("mean_w", "mean_cpu_pct"),
                                       ("CPU package (W)", "CPU busy (%)"), ("#226888", "#28724e")):
        ax.plot(hours, [float(r[field]) if r[field] else float("nan") for r in minutes], color=color)
        ax.set_ylabel(label)
    axes[1].axhline(95, color="0.5", linewidth=1, linestyle="--")
    axes[2].plot([(datetime.fromisoformat(r["utc"])-started).total_seconds()/3600 for r in fixed],
                 [float(r["tasks_per_s"]) for r in fixed], "o-", color="#9a522e")
    axes[2].set_ylabel("Fixed tasks/s")
    axes[2].set_xlabel("Hours since formal start")
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
        ax.axvline(9, color=".65", linestyle=":", linewidth=1)
    fig.suptitle("MS-02U 285HX endurance run")
    fig.savefig(root / "endurance-curves.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--emit", action="store_true")
    modes.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("Invalid run ID")
    root = RUNS / args.run_id
    if args.emit:
        emit(root, json.load(sys.stdin), sys.stdout.buffer)
        return
    command = ssh(f"runtime-31210\\python.exe -B experiments\\two_parameter\\endurance_collect.py {args.run_id} --emit")
    while True:
        try:
            manifest = collect(root, command)
        except (OSError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
            if not args.watch:
                raise
            print(f"Mirror retry: {exc}", file=sys.stderr, flush=True)
        else:
            if manifest["more"]:
                continue
            if (root / "host-finalized.json").is_file():
                if (root / "minute-series.csv").is_file():
                    plot_finished_run(root)
                break
            if not args.watch:
                break
        time.sleep(60)


if __name__ == "__main__":
    main()
