"""Separate slip resolution from the elapsed time ceiling at 55 MPa."""
import gzip
import io
import csv
from pathlib import Path
import pickle
import sys
import numpy as np

from section import Model, multiplier, maximum
from steps import experiment
from integrate import table


def study(out):
    m = Model(55,True)
    with open(out/"55-station-fine.pickle","rb") as stream:
        solutions = pickle.load(stream)
    records, proposals = [], []
    for count, cap in ((32,.25), (128,.25), (512,.25), (1024,.25), (32,.1), (512,.1)):
        case = f"ceiling{count}-{cap:g}"
        row = experiment(m, case, count, out, proposals, cap, True)
        archive = np.load(out/f"{case}.npz")
        t = archive["t"]
        f = np.hstack([s.sol(t[(t>s.t[0])&(t<=s.t[-1])])[:m.size] for s in solutions])
        error = archive["U"]-m.L[:,None]*multiplier(t)+m.S@f
        i, j = np.unravel_index(abs(error).argmax(), error.shape)
        records.append(dict(**row,ceiling_s=.5/count,cap_Dc=cap,x_peak=m.x[i],t_peak=t[j],
                            peak_U_um=maximum(error),before_um=maximum(error[:,t<=.25]),
                            after_um=maximum(error[:,t>.25]),final_um=maximum(error[:,-1])))
        table(out/"ceiling.csv",records)
    with gzip.GzipFile(str(out/"ceiling_proposals.csv.gz"),"wb",mtime=0) as stream:
        with io.TextIOWrapper(stream) as text:
            writer=csv.DictWriter(text,fieldnames=proposals[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(proposals)


if __name__=="__main__":
    study(Path(sys.argv[1]))
