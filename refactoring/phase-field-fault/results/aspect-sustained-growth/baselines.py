"""Compare the numerical differences left by CTest with archived release controls."""
from pathlib import Path
import re
import sys


def differences(root,logs,directory):
    reports = {}
    for log in logs:
        text = (root/"logs"/log).read_text()
        for name in re.findall(r"\d+ - (\S+) \(Failed\)",text):
            path, = (root/directory/("output-"+name)).glob("*.diff.failed")
            reports[name] = path.read_text().split("+++  File")[0]
    assert len(reports)==6 and all(reports.values())
    return reports


if __name__=="__main__":
    prior,actual = map(Path,sys.argv[1:])
    original = differences(prior,["prior"],"prior")
    before = differences(prior,["current"],"current")
    after = differences(actual,["scope","ordinary","off"],"ctest")
    for name in original:
        print(name,len(original[name]),original[name]==before[name]==after[name])
    assert original==before==after
