"""Fix sizes, process counts and chunk cost estimates before timed experiments."""
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model
import numpy as np

if __name__ == "__main__":
    output = model.ROOT / "results/two_parameter"
    paths = [output/f"pilot_{node}.json" for node in ("A", "B")]
    best = [max(json.loads(p.read_text())["trials"], key=lambda r:r["parameters_per_s"]) for p in paths]
    full = 1024 * math.ceil(300 * max(r["parameters_per_s"] for r in best)/1024)
    protocol = dict(seed=model.SEED, grids=model.GRIDS, pod_ranks=model.RANKS, modes=model.MODES,
                    tolerances=model.TAUS, counts=[full//16,full//4,full], repeats=5,
                    workers={n:r["workers"] for n,r in zip(("A","B"),best)},
                    seconds_per_case=np.mean([r["worker_grid_seconds"] for r in best],axis=0).tolist(),
                    pilot_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
                    manifest_sha256=hashlib.sha256(model.parameters(full).tobytes()).hexdigest())
    path = Path(__file__).with_name("protocol.json")
    text = json.dumps(protocol,indent=2)+"\n"
    if path.exists() and path.read_text() != text:
        raise RuntimeError("A different frozen protocol already exists")
    path.write_text(text,encoding="utf-8")
    print(text)
