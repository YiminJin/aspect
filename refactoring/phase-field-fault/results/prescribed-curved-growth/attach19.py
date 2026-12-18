"""Link only completed, unambiguous array runs into a *new* analysis directory."""
import argparse
from pathlib import Path
from chart import table, loading
from propagate import case
from mirror19 import mirror


def attach(source,dest):
    groups = {}
    for path in sorted((source.resolve()).glob("*/job")):
        index,name = path.read_text().split()
        folder = path.parent/"work"/name
        if not (folder/"passages.csv").is_file():
            continue
        if not all((folder/(field+".csv")).is_file() for field in ("release","samples","profiles")):
            continue
        s,mask,times = loading.restore(case(name),sorted(folder.glob("step*.npz"))[-1])
        assert not times and abs(s.time-44.e-6)<1.e-16 and not mask.any()
        assert not (folder/"failed.npz").exists()
        assert name not in groups,("choose a single completed run",name)
        assert len(table(folder/"audit.csv"))==2*len(list(folder.glob("step*.npz")))
        groups[name] = folder
    if not groups:
        raise ValueError("No complete 44 µs runs")
    dest.mkdir(parents=True)
    (dest/"work").mkdir()
    (dest/"data").mkdir()
    for name,folder in groups.items():
        (dest/"work"/name).symlink_to(folder,target_is_directory=True)
        print(name,folder,flush=True)
    for name in groups:
        mesh,bend,beta,*suffix = name.split("_")
        if bend=="p" or (bend=="f" and beta=="1"):
            pair = "_".join([mesh,"m" if bend=="p" else "f",str(-int(beta)),*suffix])
            if pair in groups:
                mirror(dest,name,pair)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("dest",type=Path)
    attach(**vars(parser.parse_args()))
