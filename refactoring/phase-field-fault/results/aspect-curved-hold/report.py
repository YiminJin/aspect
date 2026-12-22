"""Rebuild the numerical review from the designated histories and the frozen 20C.9 archive."""
import argparse
import gzip
from pathlib import Path

from hold_fe import root
from campaign import histories, plan
from contrast import report
from inspect_records import collect
from trajectory import analyze, shifted_passage
from traction import inspect as inspect_traction
from refinement import reduction
from sensitivity import compute
from hold_controls import verify
from totals import costs, accuracy, decisions


def tables(location,output):
    paths,preparation,tests = plan()
    collect(location,histories(),output)
    verify(location,paths,output)
    for name,blocks in paths.items():
        analyze(location,name,name,blocks,output/name)
    shifted_passage(location,tests,output)
    inspect_traction(location,output)
    report(location,tests,output)
    compute(location,paths,output,[("coarse","fine"),("mesh48","time48"),("native","coarse")])
    ramp = {k:[location/p for p in chain
               if int(p.split("/")[1][:2])>=5 and (location/p/"history.npz").exists()]
            for k,chain in preparation.items()}
    reduction(location,paths,ramp,output)
    costs(output,paths,preparation)
    accuracy(location,tests,output)
    decisions(output)


def review(location,output):
    from campaign import specimens
    from hold_witness import audit
    from hold_figure import render
    audit(location,specimens(),output/"witness.csv")
    render(location,output,output.parent/"hold.png")


def compare(first,second):
    def files(folder):
        return sorted(p.relative_to(folder) for p in folder.rglob("*") if p.is_file())
    def content(path):
        return gzip.decompress(path.read_bytes()) if path.suffix==".gz" else path.read_bytes()
    paths = files(first)
    assert paths and paths==files(second)
    for p in paths:
        assert content(first/p)==content(second/p),p
    print("Identical decoded tables",len(paths))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input",type=Path,default=root)
    p.add_argument("--output",type=Path,default=root/"measure")
    p.add_argument("--review",action="store_true")
    p.add_argument("--compare",type=Path)
    a = p.parse_args()
    tables(a.input,a.output)
    if a.review:
        review(a.input,a.output)
    if a.compare:
        compare(a.compare,a.output)
