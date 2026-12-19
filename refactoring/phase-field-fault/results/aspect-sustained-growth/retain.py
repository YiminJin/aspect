"""Keep portable evidence small and identify the native archives unambiguously."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
from report import archive


def fingerprint(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def manifest(paths,root,file):
    with file.open("w") as stream:
        for path in sorted(paths):
            if path.is_file() and path!=file:
                print(fingerprint(path),"",path.relative_to(root),file=stream)


def retain(root,raw,data):
    # A portable comparison needs the checks and log records only.
    # A full physical reconstruction also uses the native archives.
    dest = data/"logs"
    for log in ("A0","A1","A2","C0","C2","C3","B2","A-sleep","B-sleep","C-sleep","old","cut","clean",
                "incompatible","wrong-law","wrong-schedule","wrong-wall","old-resume",
                "ending","opening","preentry","stream","stream-sleep","limited","starting",
                "check-full-A","check-full-B","check-full-C","check-parallel","check-cap","old-check",
                "subdivide-A","subdivide-B","subdivide-A0","subdivide-C0","subdivide-C3","subdivide-C",
                "check-combined","combined-build","archives","check-first-hold",
                "shift-A","shift-B","shift-early","strip-final","frozen-final","ramp","pivotA","pivotC"):
        path = root/"logs"/log
        if path.exists():
            archive(path,dest)
    for path in sorted((root/"logs/final").glob("*")):
        archive(path,dest/"final")
    for path in sorted((raw/"combined-tests/logs").glob("*")):
        archive(path,dest/"combined-tests")
    for name in ("preentry","ending","opening"):
        for record in ("fields","signed","fd"):
            shutil.copyfile(raw/name/(record+".txt"),data/(name+"-"+record+".txt"))
    for name in ("early","clock","controls-final","baselines","test-status","validation","unit-final",
                 "correction","identities","compare-ramp","controls-current","clock-current"):
        lines = (root/"logs"/name).read_text().splitlines()
        (dest/(name+".txt")).write_text("\n".join(line.rstrip() for line in lines).rstrip()+"\n")
    for run in ("A","B","A0","C0","C3","C"):
        for path in (root/"checks"/("subdivide-"+run)).glob("*.csv"):
            shutil.copyfile(path,data/("pilot-"+run+"-"+path.name))
    for mask in ("shift-*.csv","direct-*.csv"):
        for path in sorted((root/"checks").glob(mask)):
            shutil.copyfile(path,data/path.name)
    for folder in ("native","parents","sleep-recovery"):
        manifest((root/folder).rglob("*"),root,data/(folder+".sha256"))
    builds = [root/"build/aspect",root/"case/libfinite_seed.release.so",root/"probe/libseed_audit.release.so"]
    manifest(builds,root,data/"build.sha256")
    pilots = ("before-linear-fix","before-clock-fix","before-final-direction","before-combined")
    manifest([raw/name for name in pilots],raw,data/"pilots.sha256")
    for name in ("A","B","C","cap","corner","pending","krylov","tail","pivotA","pivotC","ramp",
                 "A0","A1","A2","B2","C0","C2","C3","A-sleep","B-sleep","C-sleep"):
        for key in ("prm","validate"):
            path = root/("case" if key=="prm" else "logs")/(name+"."+key)
            if path.exists():
                archive(path,dest)


if __name__=="__main__":
    retain(*map(Path,sys.argv[1:]))
