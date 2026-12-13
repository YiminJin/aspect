"""Compare the same MPI layouts, physical exports and solver decisions."""
from pathlib import Path
import re
import sys

reference, result = map(Path, sys.argv[1:])
groups = ("prescribed", "newton", "frozen", "patch", "stage", "pressure", "pressure2",
          "closure", "contact", "lifecycle", "continuation", "region")
decisions = re.compile(r"^\s*(?:\*\*\* Timestep |Coupled fault Newton |Relative nonlinear residual |"
                       r"Solving Stokes system|Repeating the current time step|Fault contact closure |"
                       r"Fault trial requires |Filtered trial requires |Mature probe .*completion:)")


def files(root):
    for group in groups:
        for item in (root/group).rglob("*"):
            if item.is_file() and (item.suffix == ".csv" or item.name in {"log", "bp3-compression.txt", "recoveries"}
                                   or item.match("fault-*.txt") or item.match("fields[01]")):
                yield item.relative_to(root)


names = set(files(reference))
assert names and names == set(files(result)), names ^ set(files(result))
logs = lines = 0
for name in sorted(names):
    before, after = reference/name, result/name
    if name.name == "log":
        def trace(file):
            return [line for line in file.read_text(errors="replace").splitlines() if decisions.match(line)]
        old, new = trace(before), trace(after)
        assert old == new, (name, old[:4], new[:4])
        logs += 1
        lines += len(old)
    else:
        assert before.read_bytes() == after.read_bytes(), name
print(len(names)-logs, "identical physical records,", logs, "logs,", lines, "identical solver lines")
for name in ("statistics.notime", "statistics.diff.failed"):
    def pressure(root):
        path = root/"ctest/output-pressure_constraint"/name
        return path.read_text().replace(str(root), "RUN")
    assert pressure(result) == pressure(reference), name
print("Pressure comparison unchanged")
for method in ("newton", "picard"):
    def counts(root):
        log = (root/"count"/method/"log").read_text()
        return re.search(r"^counts (.*)$", log, re.M)[1]
    assert counts(reference) == counts(result)
    print(method, "sampling calls, RSF midpoint calls, MPI_Allreduce calls", counts(result))
