"""Check the exact FE inputs used here, including the retained 20C.10 library hashes."""
from hashlib import sha256
from pathlib import Path
import os
import subprocess

base = "dab77b871ec49893bb1ee7956c43b94a3416d750"
here = Path(__file__).resolve().parent
results = here.parent
hold = results/"aspect-curved-hold"
spread = results/"aspect-curved-spread"
root = Path(os.environ["t"])
labels = ("coarse", "fine")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs():
    for path in (hold, spread, results/"aspect-curved-activation"):
        yield path/"checksums.sha256"
    yield hold/"data/private.sha256"
    for name in ("prepare.py", "hold_fe.py", "hold.patch", "env.sh", "METHODS.md", "RUN.md", "RESULTS.md"):
        yield hold/name
    yield results/"aspect-curved-activation/data/inputs.hex"
    for level in range(4):
        for name in ("history.npz", "start.npz", "targets.txt"):
            yield hold/"data/cornerWindow"/f"even{level}"/name
    for label in labels:
        yield hold/"data"/label/"01/phase.npz"
        yield spread/"data/states"/label/"45/end.npz"
        for file in ("history.npz", "ledger.npz", "stages.csv.gz"):
            yield spread/"data/blocks"/label/"45"/file
        for block in range(1, 24):
            folder = hold/"data"/label/f"{block:02}"
            for file in ("history.npz", "ledger.npz", "start.npz", "stages.csv.gz", "targets.txt"):
                yield folder/file
            if (folder/"events.csv").exists():
                yield folder/"events.csv"


def verify():
    # Check imported FE dependencies that predate the hold and its manifests, too.
    subtree = str(results.relative_to(Path.cwd()))
    subprocess.run(["git", "diff", "--exit-code", base, "--", subtree,
                    ":(exclude)"+str(here.relative_to(Path.cwd()))], check=True)
    files = {}
    for folder in (hold, spread, results/"aspect-curved-activation"):
        for line in (folder/"checksums.sha256").read_text().splitlines():
            checksum, name = line.split(maxsplit=1)
            files[folder/name] = checksum
    rows = []
    for path in inputs():
        value = digest(path)
        name = str(path.relative_to(results))
        if path.name == "checksums.sha256":
            assert value == sha256(subprocess.check_output(["git", "show", f"{base}:{path.relative_to(Path.cwd())}"])).hexdigest()
        else:
            assert files[path] == value, name
        rows.append(f"{value}  {name}")
    (root/"inputs.sha256").write_text("\n".join(rows)+"\n")
    print(len(rows), "input hashes verified", digest(root/"inputs.sha256"))


def library():
    expected = {}
    for line in (hold/"data/private.sha256").read_text().splitlines():
        value, name = line.split()
        if name.startswith("lib/"):
            expected[name[4:]] = value
    assert len(expected) == 7
    rows = []
    for folder in sorted(results.iterdir()):
        if not folder.is_dir() or folder in (here, hold):
            continue
        for path in sorted(folder.glob("*.py")):
            name = str(path.relative_to(results))
            value = digest(root/"lib"/name)
            assert value == expected.get(name, digest(path)), name
            if name in expected:
                rows.append(f"{value}  lib/{name}")
    assert len(rows) == len(expected)
    (root/"patched.sha256").write_text("\n".join(rows)+"\n")
    print(len(rows), "patched modules match 20C.10")


if __name__ == "__main__":
    verify()
    library()
