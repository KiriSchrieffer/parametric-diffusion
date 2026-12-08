"""Host-local clock enclosing startup, complete verified outputs, and child exit."""

import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    mode, count, run_id = sys.argv[1:]
    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    start = time.perf_counter()
    subprocess.run([sys.executable, str(here/"job.py"), mode, count, run_id], check=True)
    elapsed = time.perf_counter()-start
    timing = dict(mode=mode, count=int(count), run_id=run_id, started_utc=started_utc,
                  elapsed_s=elapsed)
    out = here.parents[1]/"results/two_parameter/runs"/run_id
    (out/"timing.json").write_text(json.dumps(timing,indent=2),encoding="utf-8")
    print(f"{run_id} {elapsed:.3f} s",flush=True)
