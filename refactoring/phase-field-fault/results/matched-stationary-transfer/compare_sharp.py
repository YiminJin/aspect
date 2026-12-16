"""Compare fresh ASPECT controls, restart suffixes and native exports."""
import csv
import hashlib
from pathlib import Path
import re
import sys
import numpy as np


def compare(build, output):
    records = []
    for plugin, path, log in (("reviewed","output-stationary-cuts","run"),
                              ("reviewed","continued","continued"),
                              ("plugin","output-stationary-cuts","run"),
                              ("plugin","continued","continued"),
                              ("plugin","legacy","legacy")):
        directory = build/plugin
        original = "continued" if path=="legacy" else path
        table = directory/path/"band.txt"
        assert table.read_bytes() == (build/"reviewed"/original/"band.txt").read_bytes()
        steps = np.loadtxt(table)
        text = (directory/(log+".log")).read_text()
        full = log=="run"
        assert len(steps)==(16 if full else 8) and steps[-1,1]==.0126953125
        assert abs(steps[-1,6]-3.14104075132)<1.e-10
        repeats = text.count("Repeating the current time step")
        assert repeats==1
        factorizations = sum(map(int,re.findall(r"UMFPACK factorizations (\d+)",text)))
        records.append(dict(version=plugin,run=log,steps=len(steps),repeats=repeats,
                            accepted_corrections=int(sum(steps[:,9])),factorizations=factorizations,
                            max_midpoint=max(steps[:,7]),max_endpoint=max(steps[:,8]),
                            max_work_defect=max(abs(steps[:,10])),max_energy_defect=max(abs(steps[:,11])),
                            work_J_m=steps[-1,6],sha256=hashlib.sha256(table.read_bytes()).hexdigest()))

    files = sorted((build/"reviewed/inspect").glob("*.csv"))
    assert len(files)==7
    for path in files:
        assert path.read_bytes()==(build/"plugin/inspect"/path.name).read_bytes(), path
    for step in (0,1):
        points = np.loadtxt(build/f"plugin/inspect/points-{step:04}-r0.csv",delimiter=",",skiprows=1,usecols=[4,5,7,8])
        assert len(points)==5184 and len(np.unique(points[:,1]))==352
        assert np.all(points[:,2]==.25) and np.all(points[:,0]>0)
        if step==0:
            assert np.all(points[:,3]==95.e6)
    with (output/"sharp.csv").open("w") as stream:
        writer = csv.DictWriter(stream,fieldnames=records[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print("Sharp benchmark, continuation, previous checkpoint and seven exports agree.")


if __name__ == "__main__":
    compare(*map(Path,sys.argv[1:]))
