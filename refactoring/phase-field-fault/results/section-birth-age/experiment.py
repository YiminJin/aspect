"""Private 18D solver with a distinct initial age for newly formed stations."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
seed_driver = here.parent/"finite-seed-entry"
prior = here.parent/"front-and-walls"


def prepare(folder):
    """Generate two minimal, count-checked changes without modifying earlier drivers."""
    folder.mkdir()
    for file, old, new, count in (
        ("coupled.py", "np.where(parent.theta > 0, parent.theta, 1.)",
         "np.where(parent.theta > 0, parent.theta, o.birth_age)", 2),
        ("verify_history.py", "np.where(old.theta == 0, 1., old.theta)",
         "np.where(old.theta == 0, o.birth_age, old.theta)", 1)):
        source = (seed_driver/file).read_text()
        assert source.count(old) == count
        (folder/file).write_text(source.replace(old, new))


# The historical solver imports modules by basename. Load just the two
# private copies first. All other imports resolve to their original owners.
root = Path(sys.argv[1]).resolve()
copies = root/"driver"
if __name__ == "__main__" and sys.argv[2:] == ["prepare"]:
    prepare(copies)
    sys.exit()
sys.path.insert(0, str(seed_driver))
import slab
sys.path.insert(0, str(copies))
import coupled
sys.path.insert(0, str(seed_driver))
sys.path.insert(0, str(copies))
import verify_history
sys.path.insert(0, str(prior))
import native
import loading
assert loading.Bordered.evaluate is coupled.System.evaluate
assert loading.Bordered.trial is coupled.System.trial
assert loading.audit.__globals__["check_stage"] is verify_history.check_stage
assert all(Path(module.__file__).parent == copies for module in (coupled, verify_history))
sys.path.insert(0, str(here))


@dataclass(frozen=True)
class Experiment(loading.Case):
    seed_age: float = 1.
    birth_age: float = 1.

    @property
    def name(self):
        return f"{self.control.name}_seed{self.seed_age:g}_birth{self.birth_age:g}"

    @property
    def control(self):
        return loading.Case(**{k: getattr(self, k) for k in loading.Case.__annotations__})

    def plane(self):
        assert self.seed_age == 1 and self.birth_age in (.1, 1, 10)
        o = super().plane()
        o.birth_age = self.birth_age
        assert np.array_equal(coupled.State.initial(o).theta, np.repeat(o.initial, 8))
        return o


def case(key, age):
    return Experiment(**vars(loading.Case.parse(key)), birth_age=float(age))


if __name__ == "__main__":
    assert __debug__
    spec = case(*sys.argv[2:4])
    loading.main(root/"work", spec, *sys.argv[4:])
