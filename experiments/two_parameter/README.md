# Two-parameter diffusion and the wired two-host study

The [numerical report](../../output/pdf/two_parameter_error_bounds.pdf) covers the residual bounds and single-core online costs. The [performance report](../../output/pdf/two_host_efficiency.pdf) compares complete, CPU-only audit jobs on a 270K Plus, a 285HX, and their combined workers. Both use the same [archived measurements](../../results/two_parameter/).

## Workload

Each parameter specifies two sine coefficients of the one-dimensional diffusion operator. Their sum is at most 0.9. The original problem is the axis with second coefficient zero. Training uses 66 points on a triangular grid of spacing 0.05 up to sum 0.5. The 55 anchors use spacing 0.1 up to sum 0.9. The holdout is area-uniform within each of the two strata, with equal numbers inside and outside the training triangle. An even prefix preserves this mixture. The random seed, grid sizes, ranks, tolerances, selected workers and full parameter hash are in [protocol.json](protocol.json).

One task computes a contiguous parameter block on one grid. Each case solves a banded system, checks it independently by integrating the discrete flux, and computes the lowest 17 eigenpairs with SciPy's symmetric tridiagonal solver. The retained spectra and full-order solution are shared by all model ranks and tolerance decisions for that case. The two-host coordinator sends the common grid state once, partitions blocks dynamically after one initial block per worker, records replies by parameter ID, and verifies complete, unique coverage before finishing.

The full manifest has 102,400 parameter pairs. The smaller sizes use prefixes of 6,400 and 25,600. Each configuration ran five times. Within each size those first five runs had one fixed mode order. Two additional rotations exercise the other two cyclic orders at each size. Extra clock readings in the rotations locate the remote initialization and first block. The original five rounds and the two supplemental rounds are identified separately.

## Inspect the results

- `pointwise_N1024.npz`, `pointwise_N4096.npz`, and `pointwise_N16384.npz` contain `parameters[point, coordinate]`, `pod_rank`, `fields`, and `values[point, rank, field]`. Error, residual and bound units match the discrete norm in the numerical report. A two-stage policy accepts when the minimum of the analytic and candidate bound is at most the tolerance.
- `scientific_counts.csv` contains counts, raw bound violations, violations above an absolute slack of 1e-12, false acceptances with no tolerance slack, and effectivities for cases with error above 1e-12. `numerical_audit.csv`, `regression.json` and `online_timing.csv` contain the independent flux/residual checks, the 600-case legacy comparison and the separate online timings.
- `calibration.csv`, `host_A.json`, `host_B.json`, and `link_measurement.csv` describe the measured setup. `timing_trials.csv` and `performance_summary.csv` describe the 45 primary runs. `order_check.csv` contains the 18 supplementary timings. `dual_dispatch.csv` contains per-run load sharing and milestones.
- `batch_records.jsonl.gz` preserves each trial's local wall clock, elapsed phases, block assignments, work and CPU times, host resource summaries, checksums and numerical comparisons. `run_integrity.csv` and `nested_check.csv` verify the repeated outputs and nested workload sizes. Each initiating host also wrote an uncompressed, ID-ordered NumPy result file for every trial.

The finest-grid recovery count can be read directly from the repository root.

```python
import numpy as np

with np.load("results/two_parameter/pointwise_N16384.npz") as data:
    field = {name: i for i, name in enumerate(data["fields"])}
    rank = list(data["pod_rank"]).index(4)
    rows = data["values"][:, rank, :]
    tau = 1e-4
    conservative = (rows[:, field["analytic"]] > tau) & (rows[:, field["error"]] <= tau)
    recovered = conservative & (rows[:, field["reuse8"]] <= tau)
    print(conservative.sum(), recovered.sum())  # 40017, 23773
```

## Reproduction on Windows

Use the same x64 Python and wheel builds on both machines. The benchmark used Python 3.12.10 and the versions in this directory's `requirements.txt`. Worker processes set the numerical libraries to one thread before importing NumPy. A standalone report environment additionally needs Matplotlib, Playwright, a local Chromium/Edge installation and a Chinese font. Set `PD_BROWSER` to override the browser executable.

1. Start from the source tree containing these scripts. The preceding single-parameter source commit is `5f82eb3e0b579079eeb22344665ab77e838dd80b`. From the root, run `python experiments/two_parameter/calibrate.py regression results/two_parameter/regression.json` on A.
2. For new hardware, run `python experiments/two_parameter/calibrate.py calibrate results/two_parameter/pilot_A.json` locally and the equivalent command producing `pilot_B.json` on B. Bring the latter to A. The committed protocol replays the published size and worker settings. For a new calibration, work in a separate experiment copy with its own output directory and protocol, then run `freeze.py`. It derives the full size from five minutes at the highest single-host sustained rate, rounded up to a multiple of 1,024.
3. On B, place the matching interpreter at `runtime-31210/python.exe` under a dedicated study directory in the SSH account's home. Deploy the same `parametric_diffusion/` and `experiments/two_parameter/` sources there, including the frozen protocol. On A, set `PD_B_DIRECTORY` to that directory name, `PD_B_SSH` to the user and wired IP, `PD_A_BIND` to A's wired IP, and `PD_B_KEY` to the authorized identity file. The client verifies the existing host key and uses batch authentication.
4. Run `python experiments/two_parameter/campaign.py --smoke`, `python experiments/two_parameter/campaign.py`, and `python experiments/two_parameter/campaign.py --order-check`. The controller checks each retrieved array against its same-size reference and recognizes completed comparisons when restarted. Single-B outputs are copied to A after B's local timer stops. Dual-host result transfer is inside the timer.
5. Run `python experiments/two_parameter/summarize.py` to create pointwise archives and tables. Run `python experiments/two_parameter/online.py` for the additional single-core timings. Run `python experiments/two_parameter/archive.py --final --verify-raw` to validate the complete campaign and write shareable detailed records. The two JSON pilot files and the SCP transfer measurement from the original machines remain in the local working copy. On a new pair, supply that run's measured link file with byte count, upload/download seconds and verified SHA-256.
6. Render from the archived tables and numerical arrays with `python experiments/two_parameter/science_report.py` and `python experiments/two_parameter/performance_report.py`. Outputs are written to `output/pdf/`. The separate online timer measures returned solution vectors and required fallbacks, with two warm-ups and nine measured passes over 2,048 parameters.

Once the timed workers have finished, `python experiments/two_parameter/transport_probe.py` measures three empty-queue handshakes through the benchmark's SSH stream. These send the full shared state, verify the same manifest on B and write `idle_transport.csv` without running any grid cases.

## 285HX endurance experiment

The Windows endurance controller uses 24 single-threaded workers on B. After a five-minute idle baseline and a twenty-minute loaded pilot, it schedules nine hours of paired snapshot-selection audits and three hours of online cost measurements. The primary comparison uses 24 added snapshots, rank 4, eight reused modes, N = 16,384 and tolerance 1e-4. The outer holdout stratum has 0.75 < μ₁ + μ₂ ≤ 0.9. Power measurements use B's Windows RAPL package energy counter, sampled every second.

Deploy the endurance scripts alongside the matching model sources in B's study directory with its existing `runtime-31210` interpreter. From that directory run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File experiments/two_parameter/start_endurance.ps1 -RunId <unique-id>`. The on-demand Windows task runs independently of SSH. It writes the protocol, calibration, raw telemetry, selections, pointwise scientific results and progress under `results/endurance/runs/<unique-id>/`. The controller records interrupted experiments as separate runs.

On A, configure the four existing SSH settings described above and run `python experiments/two_parameter/endurance_collect.py <unique-id> --watch` with Matplotlib available. The collector mirrors completed data and live logs, retries connection failures and draws the final load, power and throughput curves. Inspect `status.json` for the current stage, `pilot-quality.json` for the transition to the formal workload and `acceptance.json` for the numerical checks, stability criteria, energy costs and paired scientific result.
