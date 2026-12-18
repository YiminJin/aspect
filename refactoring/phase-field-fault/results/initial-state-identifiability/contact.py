"""Refine the positive energy perturbation at three ambiguous P bracket sides."""
from pathlib import Path
from tempfile import TemporaryDirectory

from hypotheses import root, case, history, offsets, native
from entries import refine_contact


def sweep(grid,k,step,side):
    spec = case(grid,"P",offsets()[k])
    source,_ = history(spec)
    # Only a frozen field and the geometry enter this AT1 derivative.
    with TemporaryDirectory(dir=root) as folder:
        view = Path(folder)/"work"/spec.control.name
        view.mkdir(parents=True)
        (view/"rows.csv").symlink_to(root/"checks"/spec.name/"brackets.csv")
        file = f"step{step:04d}.npz" if side=="lo" else f"high{step}.npz"
        (view/file).symlink_to(source/file)
        for row in refine_contact(Path(folder),spec.control.name,step,side):
            yield dict(row,case=spec.name)


if __name__ == "__main__":
    cases = [("3",.1,88,"hi"),("3h",10.,249,"hi"),("4s",10.,141,"lo")]
    native.save(root/"data/contact.csv",[r for args in cases for r in sweep(*args)])
