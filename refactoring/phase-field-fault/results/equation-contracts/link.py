"""Recompile affected Release unity units in scratch and retain the original SDK."""
import json
from pathlib import Path
import shlex
import subprocess
import sys


def relink(build, out, sources):
    out.mkdir(parents=True)
    commands = json.loads((build/"compile_commands.json").read_text())
    link = (build/"CMakeFiles/aspect.exe.release.dir/link.txt").read_text()
    paths = {str(Path(key).resolve()): value for key, value in sources.items()}
    found = set()
    for entry in commands:
        if "aspect.exe.release.dir/Unity/" not in entry["file"]:
            continue
        unity = Path(entry["file"])
        text = unity.read_text()
        selected = [path for path in paths if path in text]
        if not selected:
            continue
        for path in selected:
            found.add(path)
            if paths[path]:
                copy = out/Path(path).name
                copy.write_text(paths[path](Path(path).read_text()))
                text = text.replace(path, str(copy))
        (out/unity.name).write_text(text)
        obj = out/unity.with_suffix(".o").name
        command = entry["command"].replace(entry["file"], str(out/unity.name)).replace(entry["output"], str(obj))
        subprocess.run(shlex.split(command), cwd=build, check=True)
        link = link.replace(entry["output"], str(obj))
    assert found == paths.keys()
    link = link.replace(" -o aspect-release ", f" -o {out}/aspect-release ")
    link = link.replace("CMakeFiles/aspect.exe.release.dir/link.d", str(out/"link.d"))
    subprocess.run(shlex.split(link), cwd=build, check=True)


if __name__ == "__main__":
    relink(*[Path(x).resolve() for x in sys.argv[1:]], {"unit_tests/fixed_fault.cc": None})
