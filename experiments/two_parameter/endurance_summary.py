"""Summarize native package energy, stability and paired scientific outcomes."""

import argparse
import bisect
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
from zipfile import BadZipFile
from uuid import uuid4


def timestamp(record):
    return datetime.fromisoformat(record["utc"].replace("Z", "+00:00")).timestamp()


def number(row, name):
    try:
        x = float(row[name])
        return x if math.isfinite(x) else None
    except (KeyError, TypeError, ValueError):
        return None


def records(path):
    if path.exists():
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def document(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}


def write(path, data):
    tmp = path.with_name(f".{path.name}-{uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as out:
            if path.suffix == ".json":
                json.dump(data, out, indent=2, allow_nan=False)
                out.write("\n")
            elif data:
                writer = csv.DictWriter(out, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class Timeline:
    """Time-integrate valid, adjacent observations; split boundary intervals linearly."""

    def __init__(self, rows):
        self.segments = []
        self.clock_discontinuities = 0
        for left, right in itertools.pairwise(rows):
            start, end = timestamp(left), timestamp(right)
            dt = end-start
            mono_dt = float(right["monotonic_s"])-float(left["monotonic_s"])
            if dt <= 0 or mono_dt <= 0 or abs(dt-mono_dt) > .25:
                self.clock_discontinuities += 1
                continue
            if dt > 1.6 or right["meter_session"] != left["meter_session"]:
                continue
            joules = None
            if number(right,"package_w") is not None and float(right["package_w"]) > 0:
                a, b = left["energy_pwh"], right["energy_pwh"]
                if a and b and int(b) > int(a) and "meter_gap" not in right["flags"]:
                    joules = (int(b)-int(a))*3.6e-9
            cpu = number(right,"cpu_pct")
            worker = None
            w0, w1 = (number(r,"worker_cpu_s") for r in (left,right))
            if w0 is not None and w1 is not None and w1 >= w0:
                worker = w1-w0
            self.segments.append((start,end,joules,cpu,worker))
        # All UTC windows after a backward clock jump are ambiguous.
        self.segments.sort(key=lambda v:v[0])
        self.ends = [p[1] for p in self.segments]
        if any(a>b for a,b in itertools.pairwise(self.ends)):
            self.segments.clear()
            self.ends.clear()

    def window(self, begin, end):
        duration = end-begin
        if duration <= 0:
            raise ValueError("Nonpositive measurement window")
        e_time = cpu_time = worker_time = joules = weighted_cpu = worker_cpu = 0.
        largest_gap, covered_until = 0., begin
        for index in range(bisect.bisect_right(self.ends, begin), len(self.segments)):
            a,b,energy,cpu,worker = self.segments[index]
            if a >= end:
                break
            lo, hi = max(a,begin), min(b,end)
            overlap = hi-lo
            if overlap <= 0:
                continue
            if energy is not None:
                largest_gap = max(largest_gap, lo-covered_until)
                covered_until = hi
                e_time += overlap
                joules += energy * overlap/(b-a)
            if cpu is not None:
                cpu_time += overlap
                weighted_cpu += cpu*overlap
            if worker is not None:
                worker_time += overlap
                worker_cpu += worker*overlap/(b-a)
        return dict(wall_s=duration, covered_s=e_time, coverage=min(1.,e_time/duration),
                    max_gap_s=max(largest_gap,end-covered_until),
                    observed_j=joules if e_time else None, mean_w=joules/e_time if e_time else None,
                    mean_cpu_pct=weighted_cpu/cpu_time if cpu_time else None,
                    cpu_coverage=min(1.,cpu_time/duration), worker_cpu_s=worker_cpu if worker_time else None)


def isolated_windows(events, timeline):
    starts, result = {}, []
    for e in events:
        if e["event"] not in ("isolated_start","isolated_end"):
            continue
        key = (e["stage"],e["kind"],e["method"],e["cycle"])
        if e["event"] == "isolated_start":
            starts[key] = e
            continue
        begin = starts.pop(key, None)
        if begin is None:
            raise ValueError(f"Missing start for {key}")
        measurement = timeline.window(timestamp(begin),timestamp(e))
        q = e.get("queries",0)
        # Report partial energy on gappy windows but never price a complete job with it.
        usable = (e["complete"] and measurement["coverage"] >= .999999 and not timeline.clock_discontinuities)
        result.append(dict(stage=e["stage"],kind=e["kind"],method=e["method"],cycle=e["cycle"],
                           complete=e["complete"],rep=e.get("rep"),blocks=e["completed_blocks"],queries=q,
                           joules_per_query=measurement["observed_j"]/q if usable and q else None,
                           seconds_per_query=measurement["wall_s"]/q if e["complete"] and q else None,
                           usable_for_energy=usable, **measurement))
    return result


def matched_costs(windows):
    cycles = defaultdict(dict)
    for w in windows:
        if w["kind"] == "online_block":
            cycles[w["cycle"]][w["method"]] = w
    complete = [c for c in cycles.values() if set(c)=={"fom","baseline","uniform","adaptive"}
                and all(w["usable_for_energy"] for w in c.values())
                and len({w["queries"] for w in c.values()}) == 1]
    costs = {}
    for method in ("fom","baseline","uniform","adaptive"):
        group = [c[method] for c in complete]
        queries = sum(w["queries"] for w in group)
        if queries:
            costs[method] = dict(queries=queries, paired_cycles=len(group),
                                 j_per_query=sum(w["observed_j"] for w in group)/queries,
                                 s_per_query=sum(w["wall_s"] for w in group)/queries)
    prep = {}
    for method in ("uniform","adaptive"):
        rows = [w for w in windows if w["method"]==method and w["kind"]=="prepare_primary"
                and w["usable_for_energy"] and w["blocks"]>0]
        n = sum(w["blocks"] for w in rows)
        if n:
            prep[method] = dict(models=n,j_per_model=sum(w["observed_j"] for w in rows)/n,
                                s_per_model=sum(w["wall_s"] for w in rows)/n)
    crossover = {}
    if all(m in costs and m in prep for m in ("uniform","adaptive")):
        for unit in ("s","j"):
            extra = prep["adaptive"][unit+"_per_model"]-prep["uniform"][unit+"_per_model"]
            saving = costs["uniform"][unit+"_per_query"]-costs["adaptive"][unit+"_per_query"]
            crossover[unit] = dict(extra_offline=extra, saving_per_query=saving,
                                   queries_to_recover_extra=max(0,math.ceil(extra/saving)) if saving>0 else None)
    return dict(matched_online=costs,isolated_primary_offline=prep,
                adaptive_vs_uniform_crossover=crossover)


def fixed_batches(events, timeline):
    fixed = []
    for e in events:
        if e["event"] != "fixed_complete":
            continue
        elapsed = e["wall_s"]
        measurement = timeline.window(timestamp(e)-elapsed,timestamp(e))
        fixed.append(dict(utc=e["utc"],tasks=e["tasks"],tasks_per_s=e["tasks"]/elapsed,
                          checksum=e["checksum"],**measurement))
    # First formal fixed batch follows the warm pilot and supplies the frozen reference.
    for f in fixed:
        f["throughput_ratio_to_first"] = f["tasks_per_s"]/fixed[0]["tasks_per_s"]
    return fixed


def verify_pointwise(directory, r):
    import numpy as np

    filename = directory/"pointwise"/f"rep{r['rep']}"/f"s{r['stratum']}_{r['start']}_{r['count']}.npz"
    if r["pointwise"] != filename.relative_to(directory).as_posix():
        raise ValueError("Unexpected pointwise filename")
    digest = hashlib.sha256()
    with np.load(filename, allow_pickle=False) as arrays:
        for key in ("points","error","bound","flux_gap"):
            raw = arrays[key].tobytes(order="C")
            digest.update(raw)
            if key=="points" and hashlib.sha256(raw).hexdigest()!=r["points_sha256"]:
                raise ValueError("Held-out parameter digest mismatch")
        if digest.hexdigest()!=r["numerical_sha256"]:
            raise ValueError("Pointwise numerical digest mismatch")


def scientific(root, protocol, events, verify_archives):
    complete = {e["rep"] for e in events if e["event"]=="rep_complete"}
    expected_reps = set(range(protocol["core_reps"]))
    expected_starts = range(0,protocol["points_per_stratum"],protocol["audit_block"])
    expected_ids = {(n,s,i) for n in protocol["grids"] for s in range(3) for i in expected_starts}
    seen = defaultdict(set)
    block_hashes = defaultdict(dict)
    verified = 0
    counts, endpoints = defaultdict(Counter), defaultdict(Counter)
    issues = []
    keys = ("accepted","within_tolerance","necessary_fallback","conservative_fallback",
            "false_accept","violations_gt_1e_12")
    for entry in records(root/"science-records.jsonl"):
        if entry["task"] != "audit_block":
            continue
        r = entry["result"]
        rep = r["rep"]
        if rep not in complete:
            continue
        block = r["n"], r["stratum"], r["start"]
        if block in seen[rep]:
            issues.append(f"Duplicate block {rep}: {block}")
            continue
        seen[rep].add(block)
        s,i = block[1:]
        expected_count = min(protocol["audit_block"],protocol["points_per_stratum"]-i)
        if r["count"] != expected_count:
            issues.append(f"Block size changed in {rep}: {block}")
        if block_hashes[rep].setdefault(f"{s}:{i}",r["points_sha256"])!=r["points_sha256"]:
            issues.append(f"Parameter IDs differ across grids in {rep}: {block}")
        if verify_archives and r["n"]==max(protocol["grids"]):
            try:
                verify_pointwise(root/"science-data",r)
                verified += 1
            except (ValueError, OSError, KeyError, EOFError, BadZipFile) as exc:
                issues.append(f"Unreadable or inconsistent pointwise data in {rep}: {block}: {exc}")
        by_model = {}
        for row in r["records"]:
            if row["within_tolerance"]+row["necessary_fallback"]+row["false_accept"] != r["count"] or (
                row["accepted"]-row["false_accept"]+row["conservative_fallback"] != row["within_tolerance"]
            ):
                issues.append(f"Inconsistent decision counts in {rep}: {block}")
            group = (r["n"],r["stratum"],row["method"],row["budget"],row["k"])
            by_model[group[2:]] = row["accepted"]
            agg = counts[group]
            agg.update({k:row[k] for k in keys})
            agg["queries"] += r["count"]
            agg["max_bound_violation"] = max(agg["max_bound_violation"],row["max_bound_violation"])
            agg["max_error"] = max(agg["max_error"],row["max_error"])
        if r["n"]==16384 and r["stratum"]==2:
            if (by_model.get(("adaptive",24,4),-1)-by_model.get(("uniform",24,4),-1)
                != r["paired"]["adaptive_only"]-r["paired"]["uniform_only"]):
                issues.append(f"Inconsistent paired counts in {rep}: {block}")
            endpoints[rep].update(r["paired"])
            endpoints[rep]["queries"] += r["count"]
    for rep in complete:
        if seen[rep] != expected_ids:
            issues.append(f"Incomplete audit record IDs for repetition {rep}")
        marker = document(root/"science-data"/f"rep{rep}-complete.json")
        if marker.get("manifest_block_hashes") != block_hashes[rep]:
            issues.append(f"Missing or inconsistent completion manifest for repetition {rep}")
    rows = [dict(grid=n,stratum=s,method=m,budget=b,rank=k,**v)
            for (n,s,m,b,k),v in sorted(counts.items())]
    reps = [dict(rep=rep,**v,delta_acceptance_pp=100*(v["adaptive_only"]-v["uniform_only"])/v["queries"])
            for rep,v in sorted(endpoints.items())]
    values = [r["delta_acceptance_pp"] for r in reps if r["rep"] in expected_reps]
    primary = dict(core_repetitions=len(values),mean_delta_pp=statistics.mean(values) if values else None,
                   ci95_pp=None)
    if len(values)>=2 and not issues and expected_reps.issubset(complete):
        from scipy.stats import t
        half_width = t.ppf(.975,len(values)-1)*statistics.stdev(values)/math.sqrt(len(values))
        primary["ci95_pp"] = [primary["mean_delta_pp"]-half_width,primary["mean_delta_pp"]+half_width]
    write(root/"science-counts.csv",rows)
    write(root/"paired-repetitions.csv",reps)
    return dict(core_complete=expected_reps.issubset(complete) and not issues,
                complete_reps=sorted(complete),issues=issues,primary=primary,pointwise_archives_verified=verified,
                false_accept_decisions=sum(r["false_accept"] for r in rows))


def summarize(root):
    protocol = document(root/"protocol.json")
    events = list(records(root/"events.jsonl"))
    host = document(root/"host-finish.json")
    rows = []
    if (root/"telemetry.csv").exists():
        with (root/"telemetry.csv").open(encoding="utf-8-sig",newline="") as f:
            rows = list(csv.DictReader(f))
    timeline = Timeline(rows)
    windows = isolated_windows(events,timeline)
    write(root/"energy-windows.csv",windows)
    fixed = fixed_batches(events,timeline)
    write(root/"fixed-batches.csv",fixed)
    metrics = scientific(root,protocol,events,verify_archives=bool(host))
    start = next((e for e in events if e["event"]=="formal_start"),None)
    end = next((e for e in events if e["event"]=="formal_end"),None)
    checks = dict(clean_controller_exit=(host.get("exit_code")==0 if host else None),
                  clean_system_events=(not host["system_events"] if host and not host["event_query_error"] else None),
                  core_complete=metrics["core_complete"],formal_completed=bool(end))
    measurements, minutes = {}, []
    if start and rows:
        a = timestamp(start)
        b = timestamp(end) if end else timestamp(rows[-1])
        target = protocol["target_seconds"]
        if b>a:
            stop = min(a+target,b)
            measure = timeline.window(a,stop)
            for i in range(int((stop-a)/60)):
                p = timeline.window(a+60*i,a+60*(i+1))
                p["minute"] = i+1
                p["worker_busy_pct"] = 100*p["worker_cpu_s"]/(60*protocol["workers"]) if p["worker_cpu_s"] is not None else None
                minutes.append(p)
            full = sum(r["mean_cpu_pct"] is not None and r["mean_cpu_pct"]>=95 and r["cpu_coverage"]>=.95 for r in minutes)
            fraction = full/(target//60) if target>=60 else None
            valid_samples = sum(a<float(timestamp(r))<=stop and (number(r,"package_w") or 0)>0
                                and "meter_gap" not in r["flags"] for r in rows)
            measurements = dict(**measure,cpu_full_window_fraction=fraction,valid_power_samples=valid_samples,
                                power_sample_coverage=min(1.,valid_samples/target),
                                covered_package_wh=measure["observed_j"]/3600 if measure["observed_j"] is not None else None,
                                tail_s=max(0,b-a-target),clock_discontinuities=timeline.clock_discontinuities)
            checks.update(duration=bool(end) and end["monotonic_s"]-start["monotonic_s"]>=target-.01,
                          full_load=fraction is not None and fraction>=.95,
                          power_coverage=measure["coverage"]>=.99 and valid_samples/target>=.99,
                          clock_continuity=timeline.clock_discontinuities==0)
    write(root/"minute-series.csv",minutes)
    checks["fixed_input"] = bool(fixed) and all(math.isclose(f["checksum"],fixed[0]["checksum"],rel_tol=1e-12,abs_tol=1e-10) for f in fixed)
    drift = [f["throughput_ratio_to_first"]<.90 for f in fixed]
    stability_checks = {k:v for k,v in checks.items() if k!="core_complete"}
    def verdict(values):
        if not host:
            return "incomplete"
        if any(v is False for v in values):
            return "fail"
        return "pass" if all(v is True for v in values) else "incomplete"
    report = dict(status=verdict(checks.values()),stability_status=verdict(stability_checks.values()),
                  checks=checks,formal=measurements,fixed_batches=len(fixed),
                  consecutive_fixed_slowdown=any(a and b for a,b in itertools.pairwise(drift)),
                  controller_errors=[e.get("detail") for e in events if e["event"]=="error"],
                  counter_scope="CPU package; interval energy from RAPL_Package0_PKG pWh deltas; boundaries prorated",
                  system_event_count=len(host.get("system_events") or []),science=metrics,**matched_costs(windows))
    write(root/"acceptance.json",report)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory",type=Path)
    args=parser.parse_args()
    report=summarize(args.run_directory)
    print(json.dumps({"status":report["status"],"checks":report["checks"]}))
