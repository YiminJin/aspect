"""Plot one-rank physical errors and changes due to transport alone."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent


def read(name):
    with (here/name).open() as stream:
        return list(csv.DictReader(stream))


fig, (stress, energy) = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
for offset, key, label, color in [(-.18, "dg64", "DG", "#944525"), (.18, "ov64", "Overlap", "#086c80")]:
    case = next(r for r in read("cases.csv") if r["case"] == key+"-1")
    ledger = next(r for r in read("storage.csv") if r["method"] == key)
    peaks = [float(case[t+" maximum Pa"]) for t in ("arriving", "rigid stage", "recovered", "published")]
    bars = stress.bar(np.arange(4)+offset, peaks, width=.34, color=color, label=label)
    stress.bar_label(bars, fmt="%.1f", fontsize=9, padding=2)
    for i, leg in enumerate(("incoming", "outgoing")):
        # Subtract net inlet work to isolate the numerical change.
        surface = float(ledger["fracture_in"])
        ds = surface-float(ledger["fracture0"]) if i == 0 else float(ledger["fracture1"])-surface
        flow = float(ledger[f"inlet{i+1}"])-float(ledger[f"outlet{i+1}"])
        mechanical = float(ledger[leg])-ds-flow
        energy.bar(np.arange(2)+i*2+offset, 1000*np.array([mechanical, ds]), width=.34, color=color)
stress.axhline(600, color="#4d5662", lw=1, ls="--", label="Peak limit")
stress.set(xticks=range(4), xticklabels=["Arriving", "Rigid", "Recovered", "Published"],
           ylabel="Peak stress error (Pa)", ylim=(0, 900), title="Coupled step  •  64 × 32  •  10 ms")
stress.legend(frameon=False, ncols=3, fontsize=9, loc="upper right")
energy.axhline(0, color="#4d5662", lw=1)
energy.set(xticks=range(4), xticklabels=["Stored\nleg 1", "Surface\nleg 1", "Stored\nleg 2", "Surface\nleg 2"],
           ylabel="Change after boundary flux (mJ/m)", title="Transport alone  •  mechanical and surface")
for ax in (stress, energy):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.18)
fig.savefig(here/"legs.png", dpi=144)
