"""Negative controls through ASPECT's ordinary prescribed sharp benchmark."""
from pathlib import Path
import subprocess
import sys


def check(build):
    baseline = (build/"plugin/stationary.prm").read_text()
    for case, setting, message in (
        ("width", "Half width = 0.08", "c * compression * b"),
        ("boundary", "Half width = 0.55", "strictly inside"),
        ("intact", "Band phase = 0", "positive stiffness"),
        ("zero", "Direct effect = 0", "RSF requires positive"),
    ):
        folder = build/case
        folder.mkdir()
        text = baseline.replace("./libstationary", str(build/"plugin/libstationary"))
        text = text.replace("Direct effect = 0.0137","Direct effect = 0.009")
        key = setting.split(" = ")[0]
        line, = [line for line in text.splitlines() if line.strip().startswith("set "+key+" =")]
        (folder/"invalid.prm").write_text(text.replace(line, " set "+setting))
        result = subprocess.run([build/"build/aspect-release","invalid.prm"],cwd=folder,
                                text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
        (folder/"run.log").write_text(result.stdout)
        assert result.returncode and message in " ".join(result.stdout.split()), case
        print(case, message)


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
