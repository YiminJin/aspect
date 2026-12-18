"""Verify contact independently on either side of each localized release."""
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from experiment import case, root, native, loading
from birth_observers import folder
sys.path.insert(0, str(native.prior))
from checks import variations
from native import save, table
from entries import refine_contact


class RetainedUnit(loading.Case):
    """Read old checkpoint identities with the original implicit 1 s input."""
    def plane(self):
        op = super().plane()
        op.birth_age = 1.
        return op


def verify(path):
    key, _, age = path.parent.name.split("_")
    spec = case(key, age[5:])
    source = folder(spec)
    start = time.process_time()
    retained = (root/"controls"/spec.name).exists()
    if retained:
        assert spec.birth_age == 1.
    rows = list(variations(source, RetainedUnit(**vars(spec.control)) if retained else spec))
    # Read retained data only under the identity which wrote the file.
    original = table(path.parent/"brackets.csv")
    assert len(rows) == len(original)
    for check, row in zip(rows, original):
        for k in ("step","row","column","raw","exact","direct"):
            assert float(check[k]) == float(row[k])
        assert check["side"] == row["side"] and check["born"] == 8
        check["case"] = spec.name
    save(path.parent/"probes.csv", rows)
    cost = dict(cpu=time.process_time()-start, peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(path.parent/"probe_cost.csv", [cost])
    print(spec.name, len(rows), cost, flush=True)


def contact():
    """Repeat the one-sided derivative in the 6 × 6, grid 3 high proposal."""
    spec = case("8-3-82-6-1-6-6", .1)
    # The prior fixed-state probe takes a geometry key and two input files.
    # It never advances a clock or writes a checkpoint.
    with TemporaryDirectory(dir=root) as scratch:
        view = Path(scratch)/"work"/spec.control.name
        view.mkdir(parents=True)
        (view/"rows.csv").symlink_to(root/"checks"/spec.name/"probes.csv")
        (view/"high280.npz").symlink_to(folder(spec)/"high280.npz")
        rows = list(refine_contact(Path(scratch), spec.control.name, 280, "hi"))
    for row in rows:
        row["case"] = spec.name
    save(root/"data/contact.csv", rows)


if __name__ == "__main__":
    if sys.argv[2:] == ["contact"]:
        contact()
        sys.exit()
    for path in sorted((root/"checks").glob("*/audit.csv")):
        if len(sys.argv) > 2 and not path.parent.name.startswith(sys.argv[2]):
            continue
        if not (path.parent/"probe_cost.csv").exists():
            verify(path)
