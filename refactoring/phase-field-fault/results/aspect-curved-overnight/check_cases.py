"""Request diagnostic clocks only after the independent paths finish."""
import sys

from fe_stream import ActivationPlane, base
from observe_time import solve_clocks
from intervals import save_results
from run_receipts import paths


def cases(source):
    return sorted(path.name for path in base.glob(source+"_*") if
                  (path/"done.csv").exists() and not path.name.endswith(("a512", "q512")))


def compare(source, runs):
    a, b = source+"_a512", source+"_q512"
    paths([a, b]+runs, source+"_test")
    save_results(source, [a, b], runs, "test")


def observe(source, plane, names, tag, letters="aq"):
    for letter in letters:
        ref = source+"_"+letter+"512"
        targets = []
        for name in names:
            case = name.split("_", 1)[1]
            full = case in ("32a_c2", "32a_p4", "32a_c4", "64a_c4") or (
                letter == "a" and case in ("64a_p4", "64x_c4", "old64a", "64a_g4", "64a_u4"))
            if tag == "all" and case not in ("a256", "v256"):
                full = True
            targets.append(("+" if full else "")+name)
        if tag == "tight":
            targets = [s for s in targets if s.endswith(("32a_c2", "64a_p2", "64a_c2", "64a_p4", "64a_c4", "64a_g4", "old64a", "128a_p4", "128a_c4"))]
        solve_clocks(plane, ref, targets, tag == "tight")


if __name__ == "__main__":
    mode, *sources = sys.argv[1:]
    if mode == "compare":
        for source in sources:
            compare(source, cases(source))
    else:
        plane = ActivationPlane()
        for source in sources:
            if mode == "all":
                name, letter = source.split("_")
                assert letter in ("a", "q")
                observe(name, plane, cases(name), mode, letter)
            else:
                observe(source, plane, cases(source), mode)
