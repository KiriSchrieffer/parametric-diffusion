"""Run the 285HX endurance experiment locally, independently of an SSH session."""

import argparse
import collections
from concurrent import futures
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

GRIDS = (16384, 4096, 1024)
METHODS = ("fom", "baseline", "uniform", "adaptive")
CLOCK = time.monotonic


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf-8")
    for retry in range(12):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if retry == 11:
                raise
            time.sleep(.025)


def worker_init(run_dir):
    pid = os.getpid()
    (Path(run_dir) / "workers" / str(pid)).touch()


def sentinel(loops):
    import model
    import numpy as np
    from scipy.linalg import solve_banded

    n = 4096
    ops = model.operators(n)
    rhs = np.ones(n - 1)
    points = model.parameters(32, seed=20261210)
    total = 0.
    worst = 0.
    for j in range(loops):
        mu = points[j % len(points)]
        band = model.assemble(ops, mu)
        solution = solve_banded((1, 1), band, rhs)
        values, _ = model.low_spectrum(band, 8)
        gap = float(np.linalg.norm(solution - model.flux_reference(n, mu)) / math.sqrt(n))
        worst = max(worst, gap)
        total += float(values[0] + solution[n // 2])
    if not math.isfinite(total) or worst > 1.e-9:
        raise ArithmeticError("Fixed input diffusion/flux check failed")
    return dict(checksum=total, max_flux_gap=worst, count=loops)


def work(task):
    import endurance_science as science

    tag, *args = task
    begin, cpu = CLOCK(), time.process_time()
    if tag in ("filler", "sentinel"):
        result = sentinel(*args)
    else:
        result = getattr(science, tag)(*args)
    return dict(pid=os.getpid(), started_mono=begin, ended_mono=CLOCK(),
                worker_cpu_s=time.process_time() - cpu, result=result)


def read_samples(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def val(row, key):
    try:
        return float(row[key])
    except (ValueError, TypeError, KeyError):
        return math.nan


def pilot_quality(samples, idle_secs, pilot_secs):
    idle = [r for r in samples if r.get("stage") == "idle" and val(r, "package_w") > 0]
    loaded = [r for r in samples if r.get("stage") == "pilot"]
    if not idle or not loaded:
        raise RuntimeError("Missing idle or loaded pilot telemetry")
    tail = val(loaded[-1], "monotonic_s") - min(300, pilot_secs * .75)
    steady = [r for r in loaded if val(r, "monotonic_s") >= tail]
    power = [val(r, "package_w") for r in steady if val(r, "package_w") > 0]
    cpu = [val(r, "cpu_pct") for r in steady if math.isfinite(val(r, "cpu_pct"))]
    if not power or not cpu:
        raise RuntimeError("Missing loaded pilot CPU or package power")
    watts = statistics.median(power)
    idle_w = statistics.median(val(r, "package_w") for r in idle)
    valid = sum(val(r, "package_w") > 0 and math.isfinite(val(r, "energy_pwh")) for r in loaded)
    # The first interval at either stage boundary may be only partially sampled.
    span = max(pilot_secs, val(loaded[-1], "monotonic_s") - val(loaded[0], "monotonic_s"))
    coverage = min(1., valid / max(1., span - 2))
    checks = dict(cpu=statistics.mean(cpu) >= 95., power=watts > idle_w + 2.,
                  coverage=coverage >= .99, idle_samples=len(idle) >= idle_secs * .9)
    return dict(pass_all=all(checks.values()), checks=checks, coverage=coverage,
                idle_median_w=idle_w, loaded_median_w=watts, steady_mean_cpu_pct=statistics.mean(cpu))


class Controller:
    def __init__(self, args):
        self.args = args
        self.root = Path(args.run_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "controller.started.json").open("x", encoding="utf-8") as f:
            json.dump(dict(utc=utc(), pid=os.getpid(), host=platform.node()), f)
        (self.root / "workers").mkdir()
        self.stage, self.batch = "initial", ""
        self.stage_start = CLOCK()
        self.last_write = 0
        self.formal_start = None
        self.next_check = None
        self.meter = self.pool = None
        self.finished_reps = []
        self.completed = collections.Counter()
        self.sentinel_reference = None
        self.started = CLOCK()
        self.last_disk = 0
        self.error = None
        self.audit_rates = []
        self.prep_time = collections.defaultdict(list)
        self.last_telemetry_warning = 0
        self.status(force=True)

    def event(self, name, **extra):
        self.append("events.jsonl", dict(utc=utc(), monotonic_s=CLOCK(), stage=self.stage,
                                         batch=self.batch, event=name, **extra))

    def append(self, name, record):
        with (self.root / name).open("a", encoding="utf-8") as out:
            out.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")

    def status(self, force=False):
        now = CLOCK()
        if not force and now - self.last_write < 3:
            return
        self.last_write = now
        pids = sorted(int(p.name) for p in (self.root / "workers").iterdir())
        atomic(self.root / "status.json", dict(utc=utc(), pid=os.getpid(), stage=self.stage,
               batch=self.batch, stage_elapsed_s=now-self.stage_start, worker_pids=pids,
               formal_elapsed_s=(now-self.formal_start if self.formal_start is not None else None),
               completed=dict(self.completed), completed_reps=self.finished_reps, error=self.error))

    def set_stage(self, stage, batch):
        if self.stage != stage:
            self.stage_start = CLOCK()
        self.stage, self.batch = stage, batch
        self.status(True)
        self.event("phase")

    def tick(self):
        self.status()
        if self.meter is not None and self.meter.poll() is not None:
            raise RuntimeError("Package-power recorder exited during the experiment")
        now = CLOCK()
        if now - self.last_disk > 15:
            self.last_disk = now
            if shutil.disk_usage(self.root).free < 3 * 1024**3:
                raise RuntimeError("Less than 3 GiB free in output directory")
            path = self.root / "telemetry.csv"
            if now-self.started > 120 and (not path.exists() or time.time()-path.stat().st_mtime > 120):
                # Windows can delay the mtime of an open file. Check the actual sample's UTC.
                rows = read_samples(path) if path.exists() else []
                stamp = datetime.fromisoformat(rows[-1]["utc"].replace("Z","+00:00")) if rows else None
                if stamp is None or (datetime.now(timezone.utc)-stamp).total_seconds() > 120:
                    raise RuntimeError("No fresh CPU package samples for 120 seconds")

    def record(self, task, payload):
        tag, *args = task
        self.completed[tag] += 1
        if tag == "filler":
            return
        if tag == "audit_block":
            r = payload["result"]
            if r["max_flux_gap"] > 1e-8 or not math.isfinite(r["max_flux_gap"]):
                raise ArithmeticError("Independent flux reference disagrees with full solution")
            if any(row["false_accept"] for row in r["records"]):
                self.event("false_accept", args=args, result=r)
        if tag.startswith("prepare_") and self.stage == "pilot":
            self.prep_time[tag].append(payload["ended_mono"]-payload["started_mono"])
        self.append(self.stage+"-records.jsonl", dict(task=tag, args=args, **payload))

    def batch_work(self, jobs, on_result=None, until=None, filler=False):
        """Dispatch each real task once; finish in-flight durable blocks before returning."""
        jobs = iter(jobs)
        live = {}
        exhausted = False
        while True:
            self.tick()
            if until is not None and CLOCK() >= until:
                exhausted = True
            while not exhausted and len(live) < self.args.workers:
                task = next(jobs, None)
                if task is None:
                    exhausted = True
                    break
                live[self.pool.submit(work, task)] = task
            has_real = any(task[0] != "filler" for task in live.values())
            if filler and has_real:
                while len(live) < self.args.workers:
                    t = ("filler", 64)
                    live[self.pool.submit(work,t)] = t
            if not live:
                return
            done, _ = futures.wait(live, timeout=1, return_when=futures.FIRST_COMPLETED)
            for future in done:
                task = live.pop(future)
                data = future.result()
                self.record(task, data)
                if on_result and task[0] != "filler":
                    on_result(task, data)

    def fixed_batch(self):
        self.next_check += 3600
        old = self.batch
        self.set_stage(self.stage, "fixed-input")
        before = CLOCK()
        results = []
        self.batch_work([("sentinel", 512)] * self.args.workers,
                        lambda t, d: results.append(d["result"]["checksum"]))
        if self.sentinel_reference is None:
            self.sentinel_reference = results[0]
        if not all(math.isclose(x, self.sentinel_reference, rel_tol=1e-12, abs_tol=1e-10) for x in results):
            raise ArithmeticError("Hourly fixed-input checksum changed")
        self.event("fixed_complete", wall_s=CLOCK()-before, tasks=len(results), checksum=results[0])
        self.set_stage(self.stage, old)

    def start_meter(self):
        script = HERE / "endurance_meter.ps1"
        ps = ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script),
              "-RunDir", str(self.root), "-ParentPid", str(os.getpid())]
        with (self.root/"meter-console.log").open("ab") as log:
            self.meter = subprocess.Popen(ps, stdout=log, stderr=subprocess.STDOUT,
                                          creationflags=subprocess.CREATE_NO_WINDOW)
        until = CLOCK()+60
        while CLOCK() < until:
            self.tick()
            path = self.root / "telemetry.csv"
            if path.exists() and sum(val(r,"package_w")>0 for r in read_samples(path)) >= 2:
                return
            time.sleep(.5)
        raise RuntimeError("CPU package telemetry failed to return two live readings")

    def pilot(self):
        self.set_stage("idle", "power-baseline")
        self.start_meter()
        until = CLOCK() + self.args.idle_seconds
        while CLOCK() < until:
            self.tick()
            time.sleep(.5)
        self.set_stage("pilot","prepare")
        pilot_dir = str(self.root / "pilot-data")
        Path(pilot_dir).mkdir()
        rep = 900000
        deadline = CLOCK()+self.args.pilot_seconds
        self.batch_work([("prepare_shared",pilot_dir)], filler=True)
        self.batch_work([("prepare_rep",pilot_dir,rep,m) for m in ("uniform","adaptive")], filler=True)
        self.set_stage("pilot","verify-online")
        self.online_rates = {}
        def save_rate(task, data):
            r = data["result"]
            self.online_rates[task[4]].append(r["count"] / max(.0001,r["elapsed_s"]))
        jobs = []
        for m in METHODS:
            self.online_rates[m] = []
            jobs.extend(("online_block",pilot_dir,rep,16384,m,start,128) for start in range(0,3072,128))
        self.batch_work(jobs,save_rate)
        self.set_stage("pilot","audit")
        audits = (("audit_block",pilot_dir,rep,n,layer,start,128)
                  for start in itertools.count(0,128) for n in GRIDS for layer in range(3))
        def save_audit_rate(task, data):
            self.audit_rates.append(data["ended_mono"]-data["started_mono"])
        self.batch_work(audits,save_audit_rate,until=deadline)
        if not self.audit_rates:
            raise RuntimeError("Representative audit did not fit in loaded pilot; check calibration")
        samples = read_samples(self.root/"telemetry.csv")
        gate = pilot_quality(samples,self.args.idle_seconds,self.args.pilot_seconds)
        gate.update(online_queries_per_worker_s={m:statistics.median(r) for m,r in self.online_rates.items()},
                    median_audit_block_worker_s=statistics.median(self.audit_rates))
        atomic(self.root/"pilot-quality.json",gate)
        if not gate["pass_all"]:
            raise RuntimeError("Pilot telemetry gate failed: "+str(gate["checks"]))

    def isolated(self, task_name, method, cycle, jobs, deadline, **fields):
        self.set_stage(self.stage, f"{task_name}-{cycle}-{method}")
        start = CLOCK()
        totals = dict(completed_blocks=0, queries=0)
        def count_block(task, data):
            totals["completed_blocks"] += 1
            if task[0] == "online_block":
                totals["queries"] += data["result"]["count"]
        self.event("isolated_start", kind=task_name, method=method, cycle=cycle, **fields)
        self.batch_work(jobs, count_block, until=deadline)
        self.event("isolated_end", kind=task_name, method=method, cycle=cycle, **fields,
                   wall_s=CLOCK()-start, complete=(totals["completed_blocks"]==fields["expected_blocks"]),
                   **totals)
        return totals["completed_blocks"]

    def science(self, deadline):
        stage_dir = str(self.root/"science-data")
        Path(stage_dir).mkdir()
        self.set_stage("science","prepare-shared")
        self.batch_work([("prepare_shared",stage_dir)],filler=True)
        self.fixed_batch()
        for wave in itertools.count():
            if CLOCK() >= deadline:
                break
            start_rep = wave*self.args.workers
            reps = list(range(start_rep,start_rep+self.args.workers))
            # Isolate the two strategies in time to permit package-energy measurement.
            # Reverse training order each wave. A wave has one independent fit per worker.
            order = ("uniform","adaptive") if wave%2==0 else ("adaptive","uniform")
            for method in order:
                trained = self.isolated("prepare_rep",method,wave,
                        [("prepare_rep",stage_dir,r,method) for r in reps],deadline,
                        expected_blocks=len(reps), first_rep=start_rep)
                if trained != len(reps):
                    return
                if CLOCK() >= self.next_check and CLOCK() < deadline:
                    self.fixed_batch()
            for rep in reps:
                if CLOCK()>=deadline:
                    return
                self.set_stage("science",f"audit-rep{rep}")
                block = self.args.audit_block
                tasks = [("audit_block",stage_dir,rep,n,s,start,min(block,self.args.points-start))
                         for start in range(0,self.args.points,block) for s in range(3) for n in GRIDS]
                # Same points on all grids; allocation order frozen independently of outcomes.
                random.Random(20261210+rep).shuffle(tasks)
                hashes = {}
                seen = set()
                def audit_done(task, data):
                    r = data["result"]
                    n,s,start,count = task[-4:]
                    if (n,s,start) in seen or (n,s,start,count)!=(r["n"],r["stratum"],r["start"],r["count"]):
                        raise RuntimeError("Unexpected or duplicate returned audit identifiers")
                    seen.add((n,s,start))
                    if hashes.setdefault((s,start),r["points_sha256"])!=r["points_sha256"]:
                        raise RuntimeError("The three grids did not use identical query manifests")
                queue = iter(tasks)
                while len(seen)<len(tasks) and CLOCK()<deadline:
                    if CLOCK()>=self.next_check:
                        self.fixed_batch()
                    self.batch_work(itertools.islice(queue,self.args.workers*16),audit_done,until=deadline)
                if len(seen)!=len(tasks):
                    self.event("rep_partial",rep=rep,blocks=len(seen),expected_blocks=len(tasks))
                    return
                atomic(Path(stage_dir)/f"rep{rep}-complete.json",dict(rep=rep,blocks=len(tasks),
                       point_count_per_stratum=self.args.points,grids=GRIDS,utc=utc(),
                       manifest_block_hashes={f"{s}:{i}":h for (s,i),h in sorted(hashes.items())}))
                self.finished_reps.append(rep)
                self.event("rep_complete",rep=rep,blocks=len(tasks))
                self.status(True)

    def online(self, deadline):
        if len(self.finished_reps)<self.args.core_reps:
            raise RuntimeError(f"Only {len(self.finished_reps)} complete repetitions before online phase")
        stage_dir = str(self.root/"science-data")
        self.set_stage("online","begin")
        for method in ("adaptive","uniform"):
            # Repeat identical fit sets to give the one-second meter a long energy window.
            reps = list(range(self.args.workers)) * 12
            self.isolated("prepare_primary",method,0,
                          [("prepare_primary",stage_dir,rep,method) for rep in reps],deadline,
                          expected_blocks=len(reps), first_rep=0, unique_reps=self.args.workers,
                          repeats_per_rep=12)
        # Equal query counts across strategies, sized using the fastest pilot method.
        workers = self.args.workers
        block = 512
        fastest = max(statistics.median(v) for v in self.online_rates.values())
        waves = max(2,min(1000,math.ceil(fastest*45/block)))
        blocks = waves*workers
        for cycle in itertools.count():
            rep = self.finished_reps[cycle%self.args.core_reps]
            # Four balanced sequences vary the preceding treatment as well as position.
            order = tuple(METHODS[(j+cycle)%len(METHODS)] for j in (0,1,3,2))
            for method in order:
                if CLOCK()>=deadline:
                    return
                if CLOCK()>=self.next_check:
                    self.fixed_batch()
                first = cycle*blocks*block
                jobs = (("online_block",stage_dir,rep,16384,method,first+i*block,block)
                        for i in range(blocks))
                got = self.isolated("online_block",method,cycle,jobs,deadline,rep=rep,
                                    expected_blocks=blocks,expected_queries=blocks*block)
                if got<blocks:
                    return
            self.event("online_cycle_complete",cycle=cycle,rep=rep,queries_per_method=blocks*block)

    def run(self):
        a = self.args
        protocol = dict(seed=20261210, workers=a.workers, idle_seconds=a.idle_seconds,
            pilot_seconds=a.pilot_seconds, target_seconds=a.science_seconds+a.online_seconds,
            science_seconds=a.science_seconds, online_seconds=a.online_seconds, core_reps=a.core_reps,
            points_per_stratum=a.points, grids=GRIDS, holdout_strata=[0,.5,.75,.9],
            offline_budgets=[8,24,48], rank=[4,8], modes=8, tau=1e-4, primary_budget=24,
            audit_block=a.audit_block, cpu_target_pct=95, power_coverage=.99,
            seed_scheme="PCG64 SeedSequence [20261210,rep,stream,stratum]; see frozen source",
            formal_reps="0,1,...; first 8 core; compare only fully audited repetitions",
            source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (HERE/"endurance.py",HERE/"endurance_science.py",HERE/"endurance_meter.ps1")})
        atomic(self.root/"protocol.json",protocol)
        try:
            self.pool = futures.ProcessPoolExecutor(a.workers,mp_context=mp.get_context("spawn"),
                                                     initializer=worker_init,initargs=(str(self.root),))
            self.pilot()
            self.formal_start = CLOCK()
            self.next_check = self.formal_start
            self.event("formal_start",target_seconds=protocol["target_seconds"])
            self.science(self.formal_start+a.science_seconds)
            self.online(self.formal_start+protocol["target_seconds"])
            self.event("formal_end",target_seconds=protocol["target_seconds"])
            self.set_stage("complete","finalize")
        except BaseException as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.event("error", detail=self.error, traceback=traceback.format_exc())
            self.set_stage("failed","stopped")
            raise
        finally:
            (self.root/"meter.stop").touch()
            if self.meter is not None and self.meter.poll() is None:
                try:
                    self.meter.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.meter.terminate()
                    self.meter.wait(timeout=10)
            if self.pool is not None:
                if self.error:
                    for child in mp.active_children():
                        child.terminate()
                self.pool.shutdown(wait=True,cancel_futures=True)
            summary_script = HERE/"endurance_summary.py"
            if summary_script.exists() and (self.root/"telemetry.csv").exists():
                report = subprocess.run([sys.executable,"-B",str(summary_script),str(self.root)],
                    capture_output=True,text=True,errors="replace")
                self.event("summary_exit",returncode=report.returncode,output=report.stdout[-2000:],
                           stderr=report.stderr[-2000:])
            self.status(True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    args=parser.parse_args()
    # The CLI deliberately exposes only the output location for this frozen experiment.
    args.workers=24
    args.idle_seconds=300
    args.pilot_seconds=1200
    args.science_seconds=9*3600
    args.online_seconds=3*3600
    args.core_reps=8
    args.points=8192
    args.audit_block=128
    Controller(args).run()


if __name__=="__main__":
    mp.freeze_support()
    main()
