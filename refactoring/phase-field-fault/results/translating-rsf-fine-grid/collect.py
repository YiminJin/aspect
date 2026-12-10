"""Collect independent gate outcomes and compare MPI violations by physical identity."""
import argparse
import csv
from pathlib import Path
import re
import numpy as np


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(dest, name, data):
    with (dest/name).open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def coarse_violations(root):
    tables = []
    for ranks in (1,2):
        values = {}
        for path in (root/f"moving-64-r{ranks}/output").glob("points-0001-r*.csv"):
            with path.open() as stream:
                for row in csv.DictReader(stream):
                    key = row["cell"],int(row["q"])
                    assert key not in values
                    values[key] = float(row["tauzz"]),float(row["tauxy"])
        tables.append(values)
    one,two = tables
    assert one.keys()==two.keys()
    keys = sorted(one)
    outside = ~np.isclose([one[k] for k in keys],[two[k] for k in keys],rtol=3e-11,atol=1e-8)
    return {(keys[i][0],keys[i][1],("tauzz","tauxy")[j]) for i,j in zip(*np.nonzero(outside))}


def collect(work, archive, dest):
    # Distinguish solver success, physical failures and unavailable accepted output.
    final = work/"final"
    gates, mpi, nodes, runs = [], [], [], []
    resources = {r["case"]:r for r in rows(final/"resources.csv")}
    codes = [dict(line.split() for line in path.read_text().splitlines())
             for path in (final/"solve-status", final/"measures/check-status", final/"measures/mpi-status")]
    for nx in (64,128):
        for ranks in (1,2):
            name = f"moving-{nx}-r{ranks}"
            folder = final/"measures"/name
            for r in rows(folder/f"{name}-metrics.csv"):
                gates.append(dict(case=name,**r))
            if ranks==2:
                for r in rows(folder/"rank-comparison.csv"):
                    mpi.append(dict(nx=nx,**r))
            for r in rows(final/name/"output/nodes-1.csv"):
                nodes.append(dict(case=name,**r))
            run = rows(folder/f"{name}-run.csv")[0]
            log = (final/name/"log").read_text()
            residual = re.findall(r'Growing FGMRES iterations \d+, prescribed solves 1, maximum true relative residual (\S+)',log)
            assert len(residual)==1 and float(residual[0]) <= 8e-13
            assert int(run["corrections"])==1 and int(run["retries"])==0
            assert (final/name/"output/balance-0001.csv").exists()
            runs.append(dict(case=name,accepted_s=.010,solver_exit=codes[0][name],physical_exit=codes[1][name],
                             mpi_exit=codes[2].get(name,""),true_relative=residual[0],
                             iterations=run["krylov_iterations"],corrections=run["corrections"],retries=run["retries"],
                             wall_s=resources[name]["wall_s"],summed_RSS_KiB=resources[name]["summed_RSS_KiB"],
                             work_J_m=run["bulk_work_J_m"]))
    for name,table in [("gates.csv",gates),("mpi.csv",mpi),("nodes.csv",nodes),("accepted.csv",runs)]:
        write(dest,name,table)
    old,new = coarse_violations(archive),coarse_violations(final)
    write(dest,"coarse-published-mpi.csv",
          [dict(cell=k[0],q=k[1],field=k[2],status="reproduced" if k in old&new else
                "resolved" if k in old else "new") for k in sorted(old|new)])
    passes = []
    for case in ("base-coarse1","base-coarse2","matched-baseline","base-fine2","matched-wide","inner-fine1"):
        for line in (work/case/"log").read_bytes().decode(errors="replace").splitlines():
            if line.startswith("TEST pass"):
                keys = "solve pass restart iterations estimated true velocity pressure phase seconds max_rank_peak_KiB".split()
                passes.append(dict(case=case,**dict(zip(keys,line.split()[2:],strict=True))))
    write(dest,"arnoldi.csv",passes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("work","archive","dest"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    collect(args.work,args.archive,args.dest)
