"""Preserve the older accuracy tables, failure records and failed native low/high test."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile

from hold_fe import root, ActivationPlane
from hold_witness import check_failed_match
from trials import archive


def original(location):
    base = archive.parent
    # The full 20C.10 evidence remains pinned. Keep the original adverse
    # rows close at hand, in the same directory layout as at that commit.
    paths = [*sorted((base/"summary").glob("*.csv*")),
             *sorted(archive.rglob("failure.txt")),
             archive/"native/coarse15/comparison.csv.gz",base/"checksums.sha256"]
    for f in paths:
        dest = location/f.relative_to(base)
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True,parents=True)
            copyfile(f,dest)
        assert f.read_bytes()==dest.read_bytes()
    print(len(paths),"prior tables, failure files and manifest checked byte for byte",flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--output",type=Path,default=root/"original")
    a = p.parse_args()
    original(a.output)
    result = root/"prior_rows.csv"
    check_failed_match(ActivationPlane(),archive,result)
    assert result.read_bytes()==(a.output/"summary/failed_rows.csv").read_bytes()
