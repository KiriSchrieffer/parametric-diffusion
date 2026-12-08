"""Verify completed jobs and package the raw batch records without host account paths."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model
import numpy as np
from summarize import OUT, PROTOCOL, save_rows


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def host_records():
    calibration = []
    for node in ("A","B"):
        data = read(OUT/f"pilot_{node}.json")
        for trial in data["trials"]:
            calibration.append(dict(node=node, workers=trial["workers"], seconds=trial["seconds"],
                triplets=trial["samples"], triplets_per_s=trial["parameters_per_s"],
                peak_worker_rss_bytes=trial["max_worker_rss"], min_available_bytes=trial["min_available_bytes"],
                **{f"worker_seconds_N{n}":s for n,s in zip(model.GRIDS,trial["worker_grid_seconds"])}))
    save_rows(OUT/"calibration.csv",calibration)
    link = read(OUT/"link.json")
    save_rows(OUT/"link_measurement.csv",[dict(bytes=link["bytes"],up_s=link["upload_seconds"],
        down_s=link["download_seconds"],up_MBps=link["bytes"]/1e6/link["upload_seconds"],
        down_MBps=link["bytes"]/1e6/link["download_seconds"],sha256=link["sha256"])])


def examine(path, do_hash):
    prefix, count, repeat, mode = path.name.split("-")
    size = int(count)
    meta = read(path/"job.json")
    timing = read(path/"timing.json")
    comparison = read(path/"comparison.json")
    reference = OUT/"runs"/(OUT/f"reference_{size}.txt").read_text().strip()
    original = read(reference/"job.json")["integrity"]
    integrity = meta["integrity"]
    if timing["count"]!=size or timing["mode"]!=mode or integrity["grid_parameters"]!=3*size:
        raise ValueError(f"Invalid metadata {path.name}")
    if original["manifest_sha256"] != integrity["manifest_sha256"] or comparison["reference"]!=reference.name:
        raise ValueError(f"Parameter manifest or reference mismatch {path.name}")
    if do_hash:
        data = np.load(path/"pointwise.npy",mmap_mode="r")
        if data.shape != (3,size,2,len(model.FIELDS)):
            raise ValueError(f"Invalid raw shape {path.name}")
        actual = hashlib.sha256(memoryview(data).cast("B")).hexdigest()
        if integrity["raw_sha256"]!=actual:
            raise ValueError(f"Raw result hash mismatch {path.name}")
    chunks = meta["chunks"]
    visits = np.zeros((len(model.GRIDS),size),dtype=np.int16)
    for c in chunks:
        if not 0<=c["lo"]<c["hi"]<=size:
            raise ValueError(f"Out-of-range task {path.name}")
        visits[model.GRIDS.index(c["n"]), c["lo"]:c["hi"]] += 1
    if not np.all(visits==1):
        raise ValueError(f"Missing or overlapping task IDs {path.name}")
    meta.pop("host",None)
    for resource in meta["resources"].values():
        resource.pop("host",None)
    record = dict(timing=timing,job=meta,comparison=comparison)
    row = dict(cohort=prefix,count=size,repeat=int(repeat),mode=mode,elapsed_s=timing["elapsed_s"],
               same_raw=integrity["raw_sha256"]==original["raw_sha256"],
               same_decisions=integrity["decision_sha256"]==original["decision_sha256"],
               mismatches=comparison["mismatched_decisions"])
    detail = {}
    if mode=="AB":
        resource_cost = dict(zip(model.GRIDS,PROTOCOL["seconds_per_case"]))
        weighted = {node:sum((c["hi"]-c["lo"])*resource_cost[c["n"]] for c in chunks if c["node"]==node)
                    for node in ("A","B")}
        first = {node:min(c["received_s"] for c in chunks if c["node"]==node) for node in ("A","B")}
        last = {node:max(c["received_s"] for c in chunks if c["node"]==node) for node in ("A","B")}
        detail = dict(cohort=prefix,count=size,repeat=int(repeat),setup_s=meta["setup_s"],
            total_s=timing["elapsed_s"],first_A_s=first["A"],first_B_s=first["B"],
            B_weighted_fraction=weighted["B"]/sum(weighted.values()),tail_gap_s=abs(last["A"]-last["B"]),
            B_blocks=sum(c["node"]=="B" for c in chunks),
            tx_bytes=meta["transport"]["application_tx_bytes"],rx_bytes=meta["transport"]["application_rx_bytes"])
        phases = meta["transport"].get("phases",{})
        for key in ("ssh_spawn_s","state_sent_at_s","ready_ack_at_s","peer_state_receive_s","first_result_at_s"):
            detail[key]=phases.get(key)
    return record,row,detail


def main(final, verify_raw):
    host_records()
    paths = sorted(p.parent for p in (OUT/"runs").glob("*/comparison.json")
                   if p.parent.name.startswith(("run-","order-")))
    manifest, trace = [], []
    with gzip.open(OUT/"batch_records.jsonl.gz","wt",encoding="utf-8",compresslevel=6) as output:
        for path in paths:
            record,row,detail = examine(path,verify_raw)
            output.write(json.dumps(record,separators=(",",":"))+"\n")
            manifest.append(row)
            if detail:
                trace.append(detail)
    if len([r for r in manifest if r["cohort"]=="run"])!=45:
        raise ValueError("The five-round main comparison is incomplete")
    if final and len([r for r in manifest if r["cohort"]=="order"])!=18:
        raise ValueError("The additional two order rotations are incomplete")
    if final:
        for count in PROTOCOL["counts"]:
            for node in ("A","B","AB"):
                for cohort,expected in [("run",5),("order",2)]:
                    repeats = sorted(r["repeat"] for r in manifest if (r["count"],r["mode"],r["cohort"])==(count,node,cohort))
                    if repeats!=list(range(1,expected+1)):
                        raise ValueError("Incomplete benchmark cell")
    save_rows(OUT/"run_integrity.csv",manifest)
    save_rows(OUT/"dual_dispatch.csv",trace)
    supplementary=[r for r in manifest if r["cohort"]=="order"]
    if supplementary:
        save_rows(OUT/"order_check.csv",supplementary)
    for n in model.GRIDS:
        size=max(PROTOCOL["counts"])
        canonical=(OUT/f"reference_{size}.txt").read_text().strip()
        raw=np.load(OUT/"runs"/canonical/"pointwise.npy",mmap_mode="r")
        with np.load(OUT/f"pointwise_N{n}.npz") as data:
            if not np.array_equal(data["values"],raw[model.GRIDS.index(n)]):
                raise ValueError(f"Published science results differ from canonical run N={n}")
            if hashlib.sha256(data["parameters"].tobytes()).hexdigest()!=PROTOCOL["manifest_sha256"]:
                raise ValueError("Published parameter IDs differ from the frozen manifest")
    print("Verified",len(manifest),"jobs with",sum(r["mismatches"] for r in manifest),"decision mismatches")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--final",action="store_true")
    parser.add_argument("--verify-raw",action="store_true")
    args=parser.parse_args()
    main(args.final,args.verify_raw)
