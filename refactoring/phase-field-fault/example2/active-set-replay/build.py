"""Rebuild the recorder revision privately with the existing ASPECT Release flags."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORK = ROOT / os.environ.get("GRANITE_REPLAY_DIR", "build-granite-active-set")
SRC = WORK / "src"
BASE = ROOT / "build-6b/release"
RECORDER = ROOT / "build-granite-pulse/recorder/aspect-release"
REVISION = "5cff4b419"


def unpack_source():
    if SRC.exists():
        return
    SRC.mkdir(parents=True)
    with subprocess.Popen(["git", "archive", REVISION, "include", "source", "unit_tests"],
                          stdout=subprocess.PIPE, cwd=ROOT) as archive:
        subprocess.run(["tar", "-x", "-C", SRC], stdin=archive.stdout, check=True)
        assert archive.wait() == 0
    revision = (BASE/"include/aspect/revision.h").read_text()
    commit = subprocess.check_output(["git", "rev-parse", REVISION], cwd=ROOT, text=True).strip()
    header = re.sub(r'(#define ASPECT_GIT_(SHORTREV|REVISION) )"[^"]+"',
                    lambda m: m[1]+'"'+(REVISION if m[2]=="SHORTREV" else commit)+'"', revision)
    (SRC/"include/aspect/revision.h").write_text(header)


def apply_prototype():
    source = SRC/"source/simulator/solver/midpoint_fault.cc"
    recorder_include = '#include "'+str(HERE.parent/"granite-pulse/returned_stage.inc")+'"'
    if recorder_include in source.read_text():
        return
    subprocess.run(["patch", "-p1", "--forward", "-i", HERE/"prototype.patch"], cwd=SRC, check=True)
    anchor = "    finish_assembly(evaluation.residual);"
    original = source.read_text()
    assert original.count(anchor) == 1
    source.write_text(original.replace(anchor, anchor+"\n"+recorder_include))


def compile_one(command):
    print("Compiling", command[-1], flush=True)
    subprocess.run(command, cwd=BASE, check=True)


def build(phase):
    unpack_source()
    if phase == "solver":
        apply_prototype()
    db = json.loads((BASE/"compile_commands.json").read_text())
    link = shlex.split((BASE/"CMakeFiles/aspect.exe.release.dir/link.txt").read_text())
    diff = subprocess.check_output(["git", "diff", REVISION, "--name-only", "--",
                                    "include", "source", "unit_tests"], cwd=ROOT, text=True)
    changed = {str(ROOT/f) for f in diff.splitlines()}
    jobs = []
    for entry in db:
        if entry.get("output") not in link:
            continue
        obj = BASE/entry["output"]
        unity = Path(entry["file"])
        includes = unity.read_text()
        solver = "midpoint_krylov.cc" in includes
        depfile = Path(str(obj)+".d")
        deps = depfile.read_text().replace("\\\n"," ").split() if depfile.exists() else []
        # Keep old unmodified objects. All replacements go into the private link.
        if not (solver or obj.stat().st_mtime > RECORDER.stat().st_mtime or changed.intersection(deps)):
            continue
        private = WORK/obj.name
        link[link.index(entry["output"])] = str(private)
        if solver != (phase=="solver"):
            continue
        source = WORK/unity.name
        for folder in ("source", "unit_tests"):
            includes = includes.replace(str(ROOT/folder)+"/", str(SRC/folder)+"/")
        source.write_text(includes)
        command = shlex.split(entry["command"])
        command[command.index("-o")+1] = str(private)
        command[command.index("-c")+1] = str(source)
        command.insert(1, "-I"+str(SRC/"include"))
        jobs.append(command)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(compile_one, jobs))
    if phase == "solver":
        link[link.index("-o")+1] = str(WORK/"aspect-release")
        subprocess.run([a for a in link if not a.startswith("-Wl,--dependency-file=")], cwd=BASE, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["base", "solver"])
    build(parser.parse_args().phase)
