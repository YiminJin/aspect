"""Check the final four-rank granite output and plot midpoint rates and step timings."""
import csv
import importlib
import re
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
case = importlib.import_module("continue")
sys.path.insert(0, str(case.ROOT / "benchmarks/granite_fault_growth/amr"))
from granite_history import compact

run = case.PRODUCTION
output = run / "output"
log = (run / "launcher.stdout").read_text()
assert (run / "launcher.exit").read_text().strip() == "0"
assert "Termination requested by criterion: end time" in log
assert "retrying cold" not in log and "Repeating the current time step" not in log
steps = list(range(2584, 3319))
assert list(map(int, re.findall(r"^\*\*\* Timestep (\d+):", log, re.M))) == steps
assert len(re.findall(r"Granite history\s+accepted strip rates, slips and phase", log)) == len(steps)
assert log.count("First midpoint phase working set: previous accepted step") == len(steps) - 1

with (run / "observations.csv").open() as stream:
    original = list(csv.DictReader(stream))
rows = {int(row["step"]): row for row in original}
assert len(rows) == len(original)
missing = sorted(set(steps) - rows.keys())
for step in missing:
    rows[step] = case.observe(output, step, 4)

with (output / "granite-strips-2583.csv").open() as stream:
    times = [float(next(csv.DictReader(stream))["time_s"])]
rates = []
for step in steps:
    time, strips, cells = compact(output, step, 4)
    row = rows[step]
    assert time > times[-1] and time == float(row["endpoint_s"])
    assert (time + times[-1]) / 2 == float(row["midpoint_s"])
    np.testing.assert_array_equal(strips["section"], np.arange(48))
    assert strips["V"][35] == float(row["strip35_signed_m_s"])
    assert strips["formed"][36] == int(row["strip36_formed"])
    assert float(row["ahead_phi_abs_bound"]) == 0
    times.append(time)
    rates.append(np.where(strips["formed"], strips["V"], np.nan))

assert times[-1] == 0.10030
generation = int((output / "restart/last_good_checkpoint.txt").read_text())
checkpoint = output / f"restart/{generation:02}"
for name in ("mesh", "mesh.info", "mesh_fixed.data", "resume.z", "metadata.txt"):
    assert (checkpoint / name).stat().st_size > 0
assert "timestep_number 3319" in (checkpoint / "metadata.txt").read_text()
with (HERE / "observations-complete.csv").open("w") as stream:
    writer = csv.DictWriter(stream, fieldnames=original[0])
    writer.writeheader()
    writer.writerows(rows[s] for s in steps)

with (run / "events.csv").open() as stream:
    events = list(csv.DictReader(stream))
assert events[-1]["event"] == "process exit"
times_wall = [float(r["wall_s"]) for r in events if r["event"].startswith("*** Timestep")]
wall = np.diff(times_wall + [float(events[-1]["wall_s"])])
assert len(wall) == len(steps)

fig, (ax, timer) = plt.subplots(2, 1, figsize=(9, 6.3), layout="constrained",
                                gridspec_kw={"height_ratios": [1.9, 1]})
x = strips["xi"]
dx = np.diff(x)
np.testing.assert_allclose(dx, dx[0])
edges = np.r_[x - dx[0]/2, x[-1] + dx[0]/2]
mesh = ax.pcolormesh(np.array(times)*1000, edges, np.asarray(rates).T,
                     norm=LogNorm(1e-5, 1), cmap="viridis", rasterized=True)
fig.colorbar(mesh, ax=ax, label="Signed slip rate (m/s)", extend="both")
ax.axhline(1.125, color="black", ls="--", lw=1)
ax.text(times[3]*1000, 1.15, "Original seed tip", va="bottom")
ax.set(xlabel="Physical time (ms)", ylabel="Strip position (m)", ylim=(0, 1.32))
timer.plot(steps, wall, lw=.85, color="#265778")
timer.axhline(statistics.median(wall[1:]), color="#aa5234", ls="--",
              label=f"Warm median {statistics.median(wall[1:]):.2f} s")
timer.set(yscale="log", xlabel="Accepted step", ylabel="Whole-step time (s)")
timer.legend(frameon=False)
fig.savefig(HERE / "completion.png", dpi=160)
print(f"{len(steps)} accepted steps, final time {times[-1]} s, generation {generation:02}")
print(f"Recovered observation rows {missing}, warm median {np.median(wall[1:]):.3f} s, mean {np.mean(wall[1:]):.3f} s")
