"""Measure the benchmark's exact state handshake with both compute pools idle."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import job
import model
from summarize import OUT, save_rows


def main():
    protocol = json.loads(job.PROTOCOL.read_text())
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp)/"state.npz"
        model.make_state(state)
        size = max(protocol["counts"])
        digest = hashlib.sha256(model.parameters(size).tobytes()).hexdigest()
        for repeat in range(1,4):
            resources = {}
            def unexpected_result(*args):
                raise RuntimeError("The idle transport probe received a compute result")
            transfer = job.remote_run(state,size,protocol["workers"]["B"],digest,[],
                                      lambda:None,unexpected_result,resources)
            rows.append(dict(repeat=repeat,state_bytes=state.stat().st_size,
                             tx_bytes=transfer["application_tx_bytes"],
                             rx_bytes=transfer["application_rx_bytes"],**transfer["phases"]))
    save_rows(OUT/"idle_transport.csv",rows)


if __name__=="__main__":
    main()
