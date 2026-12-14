"""Post-solve comparisons only. No solver imports the companion or this file."""
import csv
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np

from intact import close, save
from section import Section, W0, W1


def table(folder,name):
    with (folder/(name+".csv")).open() as stream:
        return list(csv.DictReader(stream))


def main(reference,folder):
    spec = spec_from_file_location("reference",reference)
    companion = module_from_spec(spec)
    spec.loader.exec_module(companion)
    differences = []
    for row in table(folder,"time"):
        n = int(row["steps"])
        d,remainder = companion.uniform(n)
        differences.append([float(row["d"])-d,float(row["remainder"])-remainder])
    close(differences,0.,atol=1.e-10)
    print("Max absolute phase and remainder differences",np.max(np.abs(differences),axis=0))

    checks = []
    for row in table(folder,"frozen"):
        n,law,delta = int(row["n"]),row["law"],float(row["delta_Pa"])
        if int(row["sign"])<0 or n>128:
            continue
        wall = W1 if delta else W0
        reference = companion.weak_section(n,delta,wall,law)
        # Compare integration orders before testing agreement at identical order.
        raw = [float(row[key]) for key in ("V","Y_Pa","stress_rms_Pa")]
        section = Section(n,10)
        trial = section.evaluate(section.old,delta,law=law)
        target = 400+delta*np.clip(8*section.z-1,0.,1.)
        matched = [trial["V"],trial["Y"][section.plateau].mean(),
                   np.sqrt(section.w@(trial["t"]-target)**2)]
        close(matched,reference,atol=1.e-10,rtol=1.e-9)
        checks.append(dict(n=n,law=law,delta_Pa=delta,
                           **dict(zip(["dV8","dY8","dRMS8"],np.subtract(raw,reference))),
                           **dict(zip(["dV10","dY10","dRMS10"],np.subtract(matched,reference)))))
    assert len(checks)==20
    save(folder,"matched",checks)

    # Continuous P1 values are rounded in the companion's stdout. Different
    # spaces and parent representations preclude a same-grid equality test.
    lines = (folder/"companion.txt").read_text().splitlines()
    rows = table(folder,"released")
    comparison = []
    for j,line in enumerate(lines):
        if line.startswith("Step in shear"):
            delta = float(line.split()[3])
        if line.startswith("Cells  endpoint"):
            for values in lines[j+1:j+6]:
                n,d,v,kkt = values.split()
                row, = [r for r in rows if r["n"]==n and r["order"]=="8"
                        and float(r["delta_Pa"])==delta and r["sign"]=="1"]
                comparison.append(dict(n=n,delta_Pa=delta,P1_wall=d,P1_V=v,P1_kkt=kkt,
                                       wall_difference=float(row["wall_phase"])-float(d),
                                       V_difference=float(row["V"])-float(v)))
    assert len(comparison)==10
    save(folder,"spaces",comparison)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
