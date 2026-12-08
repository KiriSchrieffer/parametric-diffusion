"""Make both reports' source tables from validated outputs of the frozen campaign."""

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import model
import numpy as np

OUT = model.ROOT/"results/two_parameter"
PROTOCOL = json.loads((HERE/"protocol.json").read_text())


def save_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def science():
    count = max(PROTOCOL["counts"])
    reference = (OUT/f"reference_{count}.txt").read_text().strip()
    raw = np.load(OUT/"runs"/reference/"pointwise.npy",mmap_mode="r")
    points = model.parameters(count)
    inside = points.sum(axis=1) <= 0.5
    if int(inside.sum()) != count//2 or not np.all(inside[::2]):
        raise ValueError("Invalid holdout split")
    rows, audit = [], []
    for g,n in enumerate(model.GRIDS):
        array = raw[g]
        np.savez_compressed(OUT/f"pointwise_N{n}.npz", parameters=points, pod_rank=model.RANKS,
                            fields=model.FIELDS, values=array)
        for ki,k in enumerate(model.RANKS):
            audit.append(dict(N=n,k=k,maximum_flux_gap=float(array[:,ki,-1].max()),
                              maximum_residual_gap=float(array[:,ki,-2].max()),
                              minimum_error=float(array[:,ki,0].min()),
                              maximum_error=float(array[:,ki,0].max())))
            for split,mask in [("all",slice(None)),("in",inside),("out",~inside)]:
                entry = array[mask,ki,:]
                error, analytic = entry[:,0],entry[:,2]
                for j in range(2,10):
                    bound = entry[:,j]
                    effective = np.minimum(analytic,bound)
                    eligible = error > 1e-12
                    ratios = effective[eligible] / error[eligible]
                    excess = error-bound
                    for tau in model.TAUS:
                        initial = analytic > tau
                        fallback = effective > tau
                        necessary = error > tau
                        conservative = initial & ~necessary
                        avoided = int(np.count_nonzero(conservative & ~fallback))
                        remaining = int(np.count_nonzero(fallback & ~necessary))
                        if avoided + remaining != int(conservative.sum()):
                            raise ValueError("Recovery count identity failed")
                        rows.append(dict(N=n,k=k,split=split,tau=tau,method=model.FIELDS[j],
                            cases=len(error),necessary=int(necessary.sum()),initial_fallback=int(initial.sum()),
                            initial_conservative=int(conservative.sum()),fallback=int(fallback.sum()),
                            avoided=avoided,remaining_conservative=remaining,
                            false_accept=int(np.count_nonzero(~fallback & necessary)),
                            raw_violations=int(np.count_nonzero(excess>0)),
                            violations_gt_1e_12=int(np.count_nonzero(excess>1e-12)),
                            max_positive_violation=float(max(0,excess.max())),
                            effectivity_eligible=int(eligible.sum()),
                            median_effective_ratio=float(np.median(ratios)),
                            p90_effective_ratio=float(np.quantile(ratios,0.9))))
    save_rows(OUT/"scientific_counts.csv",rows)
    save_rows(OUT/"numerical_audit.csv",audit)


def performance():
    rows = []
    cross_size = []
    full = max(PROTOCOL["counts"])
    full_dir = OUT/"runs"/(OUT/f"reference_{full}.txt").read_text().strip()
    full_array = np.load(full_dir/"pointwise.npy",mmap_mode="r")
    for size in PROTOCOL["counts"]:
        label = (OUT/f"reference_{size}.txt").read_text().strip()
        nested = np.load(OUT/"runs"/label/"pointwise.npy",mmap_mode="r")
        cross_size.append(dict(count=size,
            max_absolute_gap=float(np.max(np.abs(full_array[:,:size]-nested))),
            identical=bool(np.array_equal(full_array[:,:size],nested))))
        for repeat in range(1,PROTOCOL["repeats"]+1):
            for mode in ("A","B","AB"):
                path = OUT/"runs"/f"run-{size}-{repeat:02d}-{mode}"
                meta = json.loads((path/"job.json").read_text())
                timing = json.loads((path/"timing.json").read_text())
                compare = json.loads((path/"comparison.json").read_text())
                chunks = meta["chunks"]
                if sum(c["hi"]-c["lo"] for c in chunks) != len(model.GRIDS)*size:
                    raise ValueError(f"Task count mismatch for {path.name}")
                row = dict(count=size, repeat=repeat, mode=mode, elapsed_s=timing["elapsed_s"],
                    setup_s=meta["setup_s"], dispatch_s=meta["dispatch_s"], write_verify_s=meta["write_verify_s"],
                    throughput=size/timing["elapsed_s"], chunks=len(chunks),
                    tx_bytes=meta["transport"].get("application_tx_bytes",0),
                    rx_bytes=meta["transport"].get("application_rx_bytes",0),
                    mismatched_decisions=compare["mismatched_decisions"], identical=compare["identical_floats"],
                    max_abs_gap=max(compare["max_absolute_gaps"]), raw_sha256=meta["integrity"]["raw_sha256"])
                last = max(c["received_s"] for c in chunks)
                for node in ("A","B"):
                    owned = [c for c in chunks if c["node"]==node]
                    resources = meta["resources"].get(node,{})
                    for n in model.GRIDS:
                        row[f"{node}_{n}_cases"] = sum(c["hi"]-c["lo"] for c in owned if c["n"]==n)
                    row[f"{node}_worker_cpu_s"] = sum(c["cpu_s"] for c in owned)
                    row[f"{node}_last_arrival_gap_s"] = last-max(c["received_s"] for c in owned) if owned else None
                    row[f"{node}_mean_system_cpu_pct"] = resources.get("mean_system_cpu_pct")
                    row[f"{node}_min_available_bytes"] = resources.get("min_available_bytes")
                rows.append(row)
    save_rows(OUT/"timing_trials.csv",rows)
    save_rows(OUT/"nested_check.csv",cross_size)
    summary = []
    for size in PROTOCOL["counts"]:
        group = [r for r in rows if r["count"]==size]
        times = {m:np.array([r["elapsed_s"] for r in group if r["mode"]==m]) for m in ("A","B","AB")}
        med = {m:float(np.median(v)) for m,v in times.items()}
        fastest = min(med["A"],med["B"])
        record = dict(count=size)
        for m,v in times.items():
            record[f"{m}_median_s"] = med[m]
            record[f"{m}_q25_s"],record[f"{m}_q75_s"] = np.quantile(v,[0.25,0.75])
        record.update(speed_vs_A=med["A"]/med["AB"],speed_vs_B=med["B"]/med["AB"],
                      speed_vs_best=fastest/med["AB"],saving_fraction=1-med["AB"]/fastest,
                      throughput_fraction_of_solo_sum=(1/med["AB"])/(1/med["A"]+1/med["B"]),
                      paired_wins=int(np.count_nonzero(times["AB"]<np.minimum(times["A"],times["B"]))))
        summary.append(record)
    save_rows(OUT/"performance_summary.csv",summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part",choices=("science","performance","all"),default="all",nargs="?")
    part = parser.parse_args().part
    if part in ("science","all"):
        science()
    if part in ("performance","all"):
        performance()
