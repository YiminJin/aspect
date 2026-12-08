"""Measure the eager and physical-only point returns using an ASPECT CMake Release build."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile

BASELINE = "00bfcfc7944d1f2e32e5d9867caf2945449ccf0a"
FILES = (
    "include/aspect/material_model/rheology/cohesive_maxwell.h",
    "include/aspect/material_model/rheology/fault_maxwell.h",
    "include/aspect/phase_field/degradation.h",
    "source/material_model/rheology/cohesive_maxwell.cc",
    "source/phase_field/degradation.cc",
)
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]


def compile_probe(build, work, version, cpu):
    commands = json.loads((build / "compile_commands.json").read_text())
    entry = next(c for c in commands if "aspect.exe.release" in c["command"] and c["file"].endswith(".cxx")
                 and "cmake_pch" not in c["file"])
    flags = shlex.split(entry["command"])
    # The probe supplies its own includes and separate translation units.
    flags = flags[:flags.index("-include")] if "-include" in flags else flags[:flags.index("-o")]
    linker = shlex.split((build / "CMakeFiles/aspect.exe.release.dir/link.txt").read_text())
    libraries = linker[linker.index("-o") + 2:]
    for name in FILES:
        dest = work / version / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if version == "eager":
            dest.write_bytes(subprocess.check_output(["git", "show", f"{BASELINE}:{name}"], cwd=REPO))
        else:
            dest.write_bytes((REPO / name).read_bytes())
    compiler = ["taskset", "-c", str(cpu), flags[0]]
    options = ["-I" + str(work / version / "include"), *flags[1:]]
    if version == "eager":
        options.append("-DEAGER_RETURN")
    objects = []
    for source in [work / version / name for name in FILES if name.endswith(".cc")] + [HERE / "bench.cc"]:
        obj = work / version / (source.stem + ".o")
        objects.append(obj)
        subprocess.run([*compiler, *options, "-c", source, "-o", obj], cwd=build, check=True)
    subprocess.run([*compiler, "-fuse-ld=gold", "-Wl,--as-needed", *objects,
                    "-o", work / version / "bench", *libraries], cwd=build, check=True)


def measure(work, cpu):
    def run(version, *args):
        return subprocess.check_output(["taskset", "-c", str(cpu), work / version / "bench", *args])

    eager, physical = (run(version, "values") for version in ("eager", "physical"))
    if eager != physical or len(eager) != 4096 * 17 * 8:
        raise RuntimeError("The physical components differ or the probe is incomplete.")
    print(f"{len(eager)} identical physical bytes, SHA-256 {hashlib.sha256(eager).hexdigest()}", file=sys.stderr)
    for version in ("eager", "physical"):
        run(version)

    samples = []
    for pair in range(8):
        order = ("eager", "physical") if pair % 2 == 0 else ("physical", "eager")
        for version in order:
            seconds, checksum = map(float, run(version).split())
            points = 4096 * 512
            samples.append(dict(pair=pair + 1, version=version, cpu=cpu, points=points,
                                seconds=seconds, ns_per_point=seconds * 1.e9 / points, checksum=checksum))
    if len({row["checksum"] for row in samples}) != 1:
        raise RuntimeError("The measured physical sums differ.")
    for version in ("eager", "physical"):
        times = [row["ns_per_point"] for row in samples if row["version"] == version]
        print(f"{version} median {statistics.median(times):.3f} ns/point "
              f"(min {min(times):.3f}, max {max(times):.3f})", file=sys.stderr)
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="ASPECT Release CMake directory with compile_commands.json")
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)), help="logical CPU for both probes")
    args = parser.parse_args()
    build = args.build.resolve()
    with tempfile.TemporaryDirectory(dir=build, prefix="point-return-") as directory:
        work = Path(directory)
        for version in ("eager", "physical"):
            compile_probe(build, work, version, args.cpu)
        samples = measure(work, args.cpu)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(samples[0]))
    writer.writeheader()
    writer.writerows(samples)
