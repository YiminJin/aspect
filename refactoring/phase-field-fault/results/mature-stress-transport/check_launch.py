"""Verify the installed BP3 field schedule and time each transport actually executed."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import re
import sys
from zipfile import ZipFile

RESULTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RESULTS/'mature-newton'))
from check_package import effective_values
from history import read_statistics

NAMES = ("fault_stress_xx", "fault_stress_yy", "fault_stress_xy", "phase_field")
METHODS = ("mature fault stress", "mature fault stress", "mature fault stress", "static")
LAYOUT = ("Compositional fields", "Compositional field methods")
MATERIAL = ("Material model", "Phase field fault")
EXTERIOR = (*MATERIAL, "Exterior parent stress", "Function expression")
TRANSPORT_OFF_SHA = "8b153a2cf3216cc4e184e43aae7b153316f3fc77969015943eff36223aa4a023"


def check_inputs(old_zip, new_zip, old_json, new_json):
    if hashlib.sha256(old_zip.read_bytes()).hexdigest() != TRANSPORT_OFF_SHA:
        raise ValueError("Expected the preceding qualified BP3 archive")
    with ZipFile(old_zip) as old, ZipFile(new_zip) as new:
        if set(old.namelist()) != set(new.namelist()):
            raise ValueError("Archive layout changed")
        for name in old.namelist():
            if name not in ("bp3/README.md", "bp3/production.prm", "bp3/tools/startup.py"):
                if old.read(name) != new.read(name):
                    raise ValueError(f"Changed historical input, plugin or launcher: {name}")
    old, new = (effective_values(path) for path in (old_json,new_json))
    if old[LAYOUT] != "static" or tuple(k.strip() for k in new[LAYOUT].split(",")) != METHODS:
        raise ValueError("Unexpected stress field schedule")
    if (tuple(k.strip() for k in new["Compositional fields","Names of fields"].split(",")) != NAMES
        or [float(v) for v in new[EXTERIOR].split(';')] != [0.,0.,0.]):
        raise ValueError("Incorrect named fields or exterior perturbation stress")
    different = {k:(old.get(k),new.get(k)) for k in old.keys() | new.keys() if old.get(k)!=new.get(k)}
    for key, values in different.items():
        if key == LAYOUT or key == EXTERIOR:
            continue
        if key[-1] == "Advect physical stress" and values == ("false", ""):
            continue
        raise ValueError(f"Unexpected change to an effective parameter: {key}: {values}")
    for key, values in different.items():
        print(" / ".join(key), repr(values[0]), "->", repr(values[1]))


def check_logs(crop, out):
    records = list(read_statistics(crop/"historical-output/statistics"))
    samples = []
    for segment in ("step-1", "step-3", "production"):
        log = (crop/f"{segment}.log").read_text()
        for marker in ("Nonlinear method: coupled Newton.", "Physical stress transport: on.",
                       "Nonlinear solver scheme: single Advection, iterated Newton Stokes."):
            if marker not in log:
                raise ValueError(f"{segment}: missing {marker}")
        for step, part in re.findall(r"^\*\*\* Timestep (\d+):(.*?)(?=^\*\*\* Timestep|\Z)",log,re.M|re.S):
            i = int(step)
            timings = re.findall(r"DG physical stress transport: (\d+) SSPRK3 substeps, wall time ([\d.eE+-]+) s\.",part)
            if len(timings) != (i>0):
                raise ValueError(f"{segment}: {len(timings)} tensor advances at step {i}")
            substeps, seconds = (int(timings[0][0]),float(timings[0][1])) if timings else (0,0.)
            if i and (substeps<1 or not math.isfinite(seconds) or seconds<=0.):
                raise ValueError(f"Invalid SSPRK substep count or wall time at step {i}")
            record = records[i]
            corrections = [int(n) for n in re.findall(r"Coupled fault Newton (\d+):",part)]
            count = int(record["Number of nonlinear iterations"])
            if corrections != list(range(count+1)):
                raise ValueError(f"{segment}: Newton log and accepted corrections disagree")
            samples.append((i,record["BP3 clock (s)"],count,substeps,seconds))
    if [r[0] for r in samples] != list(range(5)):
        raise ValueError("Expected initialization and four accepted steps across two restarts")
    with out.open('x') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(("step","time_s","newton_corrections","transport_substeps","transport_wall_s"))
        writer.writerows(samples)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("old_zip", "new_zip", "old_json", "new_json", "crop", "new_csv"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    check_inputs(a.old_zip,a.new_zip,a.old_json,a.new_json)
    check_logs(a.crop,a.new_csv)
