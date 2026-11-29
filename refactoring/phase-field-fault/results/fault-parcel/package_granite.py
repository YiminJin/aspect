"""Write the standalone transport-on Example 2 package from the maintained benchmark."""
import argparse
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[4]
HERE = ROOT / "benchmarks/granite_fault_growth"


def expand_input(path):
    """Inline ASPECT includes in declaration order, resolving them relative to their source."""
    return re.sub(r"^include\s+([^\s#]+)\s*$", lambda m: expand_input(path.parent / m[1]),
                  path.read_text(), flags=re.MULTILINE)


def write_package(destination):
    startup = expand_input(HERE / "granite_krylov_startup.prm")
    common = startup + "\nset Resume computation = false\n"
    survey = common + """
# Survey output at 0.25 ms intervals. All times are in seconds.
set End time = 0.025
set Output directory = output-granite-growth
subsection Checkpointing
  set Steps between checkpoint = 250
  set Additional checkpoint times = 0.002, 0.010
end
subsection Postprocess
  set List of postprocessors = visualization
  subsection Visualization
    set Time between graphical output = 0.00025
  end
end
"""
    observed = survey + """
set Output directory = output-granite-observed
set Additional shared libraries = ./plugins/build/libgranite_history.release.so
subsection Postprocess
  set List of postprocessors = visualization, compact granite history
end
"""
    files = {
        "README.md": (HERE / "PACKAGE.md").read_bytes(),
        "granite_startup.prm": (common + "set Output directory = output-granite-startup\n").encode(),
        "granite_growth.prm": survey.encode(),
        "granite_observed.prm": observed.encode(),
    }
    for name in ("CMakeLists.txt", "granite_history.cc"):
        files["plugins/compact_history/" + name] = (HERE / "compact_history" / name).read_bytes()
    files["plugins/compact_history/LICENSE"] = (ROOT / "LICENSE").read_bytes()
    with ZipFile(destination, "x") as archive:
        for name, contents in sorted(files.items()):
            entry = ZipInfo("example2_granite/" + name)
            entry.external_attr = 0o100644 << 16
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, contents)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New ZIP path")
    write_package(parser.parse_args().destination)
