"""Stationary 18F solver, with a persistent reference coefficient on new surfaces."""
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys

import numpy as np

here = Path(__file__).resolve().parent
previous = here.parent/"section-birth-age"
root = Path(sys.argv[1]).resolve()
driver = root/"driver"
keys = {"3":"8", "4":"8-4", "4s":"8-4-82-6-1-6-4-2", "3h":"8-3-82-6-2",
        "5":"8-5", "4h":"8-4-82-6-2", "w3":"8-3-82-6-1-8-4", "w4":"8-4-82-6-1-8-4"}


def prepare():
    """Extend the count-checked private copies, never the historical sources."""
    subprocess.run([sys.executable, previous/"experiment.py", root, "prepare"], check=True)
    for file, substitutions in (
        ("coupled.py", [
            ("scale(theta)", "scale(theta, mu)", 3),
            (".75+b*np.log(theta)", "mu+b*np.log(theta)", 1),
            ("def resistance(N, V, theta):", "def resistance(N, V, theta, mu):", 1),
            ("resistance(N, v, theta)", "resistance(N, v, theta, mu)", 1),
            ("def balance(N, initial, h, c, drive):", "def balance(N, initial, h, c, drive, mu):", 1),
            ("scale(initial+h)", "scale(initial+h, mu)", 1),
            ("h, c, inventory-parent.slip)", "h, c, inventory-parent.slip, o.mu)", 1),
            ("np.ones_like(f), f)[0]", "np.ones_like(f), f, o.mu)[0]", 1)]),
        ("verify_history.py", [
            ("np.exp(.75/a)", "np.exp((.75+b*np.log(10.)*o.z*(state.birth[on] > 0))/a)", 1)])):
        path = driver/file
        text = path.read_text()
        for old, new, count in substitutions:
            assert text.count(old) == count, old
            text = text.replace(old, new)
        path.write_text(text)


if __name__ == "__main__" and sys.argv[2:] == ["prepare"]:
    prepare()
    sys.exit()

sys.path.insert(0, str(previous))
from experiment import Experiment, coupled, loading, native
assert "mu" in coupled.balance.__code__.co_varnames
from control_paths import equal, digest
sys.path.insert(0, str(here))


@dataclass(frozen=True)
class Hypothesis(Experiment):
    mode: str = "P"
    z: float = 0.

    @property
    def name(self):
        return f"{super().name}_{self.mode}_z{self.z!r}"

    def plane(self):
        assert self.mode in ("I", "P") and np.isfinite(self.z)
        assert self.z == 0 if self.mode == "I" else self.birth_age == 1
        o = super().plane()
        # Station labels never move. A non-seed row consumes its coefficient
        # only if the ordinary column mask gives it positive capacity.
        seed = np.repeat(o.initial, 8)
        o.z = self.z
        o.mu = np.where(seed, .75, .75+coupled.b*np.log(10.)*self.z)
        return o


def case(grid, mode, value):
    settings = vars(loading.Case.parse(keys[grid]))
    if mode == "I":
        return Hypothesis(**settings, mode=mode, birth_age=float(value))
    assert mode == "P"
    return Hypothesis(**settings, mode=mode, z=float(value))


def archive():
    return Path((root/"archive").read_text().strip())


def history(spec):
    """Return native path and exact identity under which it was written."""
    if spec.mode == "I" and (root/"archive").exists():
        old = Experiment(**vars(spec.control), birth_age=spec.birth_age)
        link = archive()/"controls"/old.name
        if link.exists():
            assert spec.birth_age == 1.
            return link.resolve(), spec.control
        return loading.history(archive(), old), old
    return loading.history(root, spec), spec


def offsets():
    rows = native.table(root/"data/frozen.csv")
    return {float(r["k"]):float(r["z"]) for r in rows}


if __name__ == "__main__":
    assert __debug__
    grid, mode, value = sys.argv[2:5]
    z = offsets()[float(value)] if mode == "matched" else float(value)
    spec = case(grid, "P" if mode == "matched" else mode, z)
    print(spec.name, spec.identity, flush=True)
    loading.main(root/"work", spec)
