"""Build test-only objects using the private merged Release compile and link lines."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

root = Path.cwd()
here = Path(__file__).resolve().parent
out = Path(os.environ["z"]).resolve()
build = out/"build"
private = out/"src"
obj = out/"entry"
obj.mkdir(exist_ok=True)
target = Path("CMakeFiles/aspect.exe.release.dir")
flags = {}
for line in (build/target/"flags.make").read_text().splitlines():
    if line.startswith("CXX_"):
        key, values = line.split(" = ", 1)
        flags[key] = shlex.split(values)
link = shlex.split((build/target/"link.txt").read_text())


def compile_unit(src, name):
    command = [link[0], *flags["CXX_DEFINES"], *flags["CXX_INCLUDES"], *flags["CXX_FLAGS"],
               "-I", str(here), "-I", str(obj), "-include", str(build/target/"cmake_pch.hxx"),
               "-c", str(src), "-o", str(obj/name)]
    print("Compiling", src, flush=True)
    subprocess.run(command, cwd=build, check=True)


def executable(name, replacements):
    command = [replacements.get(x, x) for x in link if not x.startswith("-Wl,--dependency-file=")]
    assert set(replacements) <= set(link)
    command[command.index("-o")+1] = str(obj/name)
    command.insert(1, str(obj/"geometry.o"))
    subprocess.run(command, cwd=build, check=True)


def units():
    # Keep ASPECT core, release headers, PCH and all unaffected objects intact.
    changes = sorted(private.rglob("*.cc"))
    assert len(changes) == 5
    replaced = set()
    for unit in (build/target/"Unity").glob("*.cxx"):
        original = text = unit.read_text()
        for change in changes:
            path = str(root/change.relative_to(private))
            if path in text:
                text = text.replace(path, str(change))
                replaced.add(change)
        if text != original:
            yield unit, text
    assert len(replaced) == 5


if __name__ == "__main__":
    for action in sys.argv[1:]:
        if action == "geometry":
            compile_unit(here/"geometry.cc", "geometry.o")
        elif action == "test":
            link = [x for x in link if "/Unity/" not in x]
            compile_unit(root/"source/reconstructed_fault/stationary_cuts.cc", "straight.o")
            link.insert(1, str(obj/"straight.o"))
            compile_unit(here/"support.cc", "support.o")
            executable("support", {str(target/"source/main.cc.o"): str(obj/"support.o")})
        elif action == "patch":
            private.mkdir()
            for path in ("material_model/phase_field_fault", "simulator/solver"):
                (private/"source"/path).mkdir(parents=True)
            for line in (here/"entry.patch").read_text().splitlines():
                if line.startswith("--- a/"):
                    path = line[6:]
                    shutil.copyfile(root/path, private/path)
            subprocess.run(["patch", "-d", str(private), "-p1", "-i", str(here/"entry.patch")],
                           check=True)
        else:
            assert action in ("compile", "material", "solver", "link")
            example = (root/"benchmarks/growing_fault/finite_seed/loading.cc").read_text()
            writer = example[example.index("    void write_pair"):].split("\n    }\n", 1)[0]+"\n    }\n"
            writer = writer.replace("      std::ofstream out", """      if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD))
        return;
      std::ofstream out""")
            (obj/"dump.h").write_text(writer)
            replacements = {}
            for unit, text in units():
                dest = obj/unit.name
                if action in ("compile", "solver" if "solver/stationary_growth.cc" in text else "material"):
                    dest.write_text(text)
                    compile_unit(dest, unit.name+".o")
                replacements[str(unit.relative_to(build))+".o"] = str(dest)+".o"
            if action == "link":
                executable("aspect", replacements)
