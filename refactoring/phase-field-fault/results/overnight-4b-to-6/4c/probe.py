"""Replace one Release unity object for a private observation of the 4C build."""
import json
from pathlib import Path
import shlex
import subprocess


def build(sdk, candidate, output, source, modify):
    output.mkdir(parents=True)
    original = Path(source).resolve()
    changed = output/original.name
    changed.write_text(modify(original.read_text()))
    directory = sdk/"CMakeFiles/aspect.exe.release.dir"
    link = (directory/"link.txt").read_text()
    replacements = {p.name: p for p in candidate.glob("unity_*_cxx.o")}
    assert len(replacements) == 4
    for entry in json.loads((sdk/"compile_commands.json").read_text()):
        unity = Path(entry["file"])
        if unity.parent != directory/"Unity":
            continue
        name = unity.with_suffix(".o").name
        if str(original) in unity.read_text():
            private = output/unity.name
            private.write_text(unity.read_text().replace(str(original), str(changed)))
            replacements[name] = output/name
            command = entry["command"].replace(str(unity), str(private)).replace(entry["output"], str(output/name))
            subprocess.run(shlex.split(command), cwd=sdk, check=True)
        if name in replacements:
            assert entry["output"] in link
            link = link.replace(entry["output"], str(replacements.pop(name)))
    assert not replacements and len(list(output.glob("*.o"))) == 1
    link = link.replace(" -o aspect-release ", f" -o {output}/aspect-release ")
    link = link.replace("CMakeFiles/aspect.exe.release.dir/link.d", str(output/"link.d"))
    subprocess.run(shlex.split(link), cwd=sdk, check=True)
