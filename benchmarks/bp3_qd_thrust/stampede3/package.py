"""Assemble the standalone deployment from the scientific inputs. Refuse to replace an archive."""
import argparse
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
SCIENCE = HERE.parent


def merged_input(bottom_patch=False, balanced=False):
    """Overlay the production keys on the common keys, writing each subsection once."""
    table = {}
    inputs = [SCIENCE/"bp3-common.prm", SCIENCE/"production.prm"]
    if bottom_patch:
        inputs.append(HERE/"bottom-patch.prm")
    for name in inputs:
        stack = [table]
        for line in name.read_text().splitlines():
            line = line.partition("#")[0].strip()
            if line.startswith("set "):
                key, value = line[4:].split("=", 1)
                stack[-1][key.strip()] = value.strip()
            elif line.startswith("subsection "):
                stack.append(stack[-1].setdefault(line[11:], {}))
            elif line == "end":
                stack.pop()
            elif line and line != "include bp3-common.prm":
                raise ValueError(f"Unsupported input in {name}: {line}")
        if len(stack) != 1:
            raise ValueError(f"Unclosed subsection in {name}")
    table["Additional shared libraries"] = "./plugins/libbp3_qd.so"

    if balanced:
        del table["End time"]
        table["Termination criteria"]["Termination criteria"] = "user request"
        walls = table["Boundary velocity model"]
        key = "Prescribed velocity boundary indicators"
        walls[key] = walls[key].replace("BP3 integrated loading", "BP3 balanced loading")

    def lines(section, indent):
        for key, value in section.items():
            if isinstance(value, dict):
                yield indent + "subsection " + key
                yield from lines(value, indent + "  ")
                yield indent + "end"
            else:
                yield f"{indent}set {key} = {value}"
    return "# Historical 60-degree BP3-QD thrust. SI units throughout.\n" + "\n".join(lines(table, "")) + "\n"


def package(path, core_revision=None, core_patch=None, balanced=False):
    files = {"production.prm": merged_input(core_patch is not None, balanced).encode()}
    for directory, prefix, names in [
            (SCIENCE, "", ["historical-vertices.txt"]),
            (SCIENCE, "plugins/", ["CMakeLists.txt", "bp3_qd.cc", "historical_profile.cc",
                                   "event_profiles.cc", "first_event.h", "startup_cuts.cc"]),
            (SCIENCE, "tools/", ["history.py", "check_historical.py", "native_frames.py"]),
            (HERE, "", ["README.md", "submit.sh"]),
            (HERE, "tools/", ["startup.py", "run.py", "tractions.py"])]:
        for name in names:
            files[prefix + name] = (directory / name).read_bytes()
    if core_patch is not None:
        if not core_revision:
            raise ValueError("The core patch needs its base commit")
        files["CORE.patch"] = core_patch.read_bytes()
        files["crop.prm"] = (HERE/"crop.prm").read_bytes()
        files["crop-vertices.txt"] = subprocess.check_output(
            [sys.executable, SCIENCE/"make_historical_vertices.py", "--height", "125"])
        guide = files["README.md"].decode()
        # The baseline instructions build the unpatched revision. Retain its
        # physics and launcher sections, replacing the deployment recipe.
        start = guide.index("## Build the matching software")
        end = guide.index("## Time and output controls", start)
        files["README.md"] = (HERE/"bottom-patch.md").read_bytes() + b"\n" + (guide[:start] + guide[end:]).encode()
    if balanced:
        if core_patch is None:
            raise ValueError("The balanced deployment requires its matching core patch")
        files["README.md"] = (HERE/"balanced.md").read_bytes()
    if core_revision is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", core_revision):
            raise ValueError("Pass the full Git commit of the matching transport and fault solver")
        files["CORE_REVISION"] = (core_revision + "\n").encode()
    with ZipFile(path, "x") as archive:
        for name, content in sorted(files.items()):
            entry = ZipInfo("bp3/" + name)
            entry.create_system = 3
            entry.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            archive.writestr(entry, content, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_zip", type=Path)
    parser.add_argument("--core-revision", help="Stamp a deployment with the matching core Git commit")
    parser.add_argument("--core-patch", type=Path, help="Build the bottom-patch deployment with this patch against --core-revision")
    parser.add_argument("--balanced", action="store_true", help="Deploy the continuous reference lift for one allocation")
    args = parser.parse_args()
    package(args.new_zip, args.core_revision, args.core_patch, args.balanced)
