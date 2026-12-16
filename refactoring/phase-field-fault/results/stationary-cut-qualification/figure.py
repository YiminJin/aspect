"""Plot collected measurements. No simulation or interpolation required."""
import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
data = Path(sys.argv[1]) if len(sys.argv) > 1 else here/"data"
output = Path(sys.argv[2]) if len(sys.argv) > 2 else here/"resolution.png"


def read(name):
    with (data/f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def column(rows, name):
    return np.array([float(row[name]) for row in rows])


runs, phases, profiles = map(read, ["runs", "phases", "profiles"])
blue, rust, green = "#265779", "#bc4a27", "#087863"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlelocation": "left", "axes.titleweight": "bold", "legend.frameon": False})
fig, ((time, mesh), (phase, space)) = plt.subplots(2, 2, figsize=(10, 6.6), layout="constrained")
for axis in fig.axes:
    axis.grid(axis="y", color="#dce3e6", linewidth=.7)
    axis.set_axisbelow(True)
    axis.tick_params(length=3)
for n, order, color in [(16, 8, blue), (32, 4, rust)]:
    group = [row for row in runs if int(row["n"]) == n and int(row["order"]) == order and row["clock"].isdigit()]
    time.plot(column(group, "clock"), column(group, "work"), "o-", color=color, label=f"N = {n}")
time.set_xscale("log", base=2)
ticks = 2**np.arange(8)
time.set_xticks(ticks, ticks)
time.set(title="A    Time refinement on fixed meshes", xlabel="Uniform steps per D", ylabel="Total work (J/m)")
time.legend(loc="lower right")
for clock, color, marker in [("32", green, "o"), ("8", blue, "+"), ("serial", rust, "s")]:
    group = [r for r in runs if r["clock"] == clock and r["order"] == ("8" if clock == "serial" else "4")]
    mesh.plot(column(group, "n"), column(group, "work"), marker+"-", color=color,
              label="Stage 14 times" if clock == "serial" else "D/"+clock)
mesh.set(title="B    Mesh refinement on fixed clocks", xlabel="Cells per side N", ylabel="Total work (J/m)")
mesh.set_xticks([16, 24, 32, 40, 48, 56, 64, 80])
mesh.legend(loc="upper right")
for panel in (time, mesh):
    panel.set_ylim(2.85, 3.39)

labels = ["serial", "N16-D1", "4", "N16-D4", "8", "32"]
for i, (ends, label, color) in enumerate([([4, 8], "Ramp", blue), ([9], "Hold", green), ([13], "Unload", rust)]):
    def work(clock):
        return sum(float(r["work"]) for r in phases if r["clock"] == clock and int(r["n"]) == 16
                   and r["order"] == "8" and int(r["end_D"]) in ends)
    phase.bar(np.arange(len(labels))+.24*(i-1), [work("128")-work(clock) for clock in labels], width=.24,
              color=color, label=label)
phase.axhline(0, color="#565656", lw=.7)
phase.set_xticks(np.arange(6), ["14", "0.10", "D/4", "Both", "D/8", "D/32"])
phase.set(title="C    Work deficit by phase at N = 16", ylabel="D/128 minus measured (J/m)", xlabel="Clock")
phase.legend()
for n, color in [(16, blue), (32, rust), (80, green)]:
    group = [r for r in profiles if int(r["n"]) == n and abs(float(r["s"])) <= .13]
    space.plot(column(group, "s"), column(group, "slip_um"), ".-", color=color, label=f"N = {n}", ms=3)
space.set(title="D    Final slip at fixed positions, D/32", xlabel="Distance along band s (m)", ylabel="Slip (µm)")
space.legend(loc="upper left")
fig.savefig(output, dpi=175)
