"""Ordinary stationary_cuts inputs and Stage 14 pre-acceptance observer."""
from pathlib import Path
import shutil
import subprocess
import sys
import time

here = Path(__file__).resolve().parent
runner = here.parent/"stationary-cut-integration/run.py"
D = .5/512
output = "output-stationary-cuts"
effects = {"strong": .0137, "equal": .01, "weak": .009}
unsupported = dict(outside="c * compression * b", wide="c * compression * b",
                   transported="Transported signed curve RSF requires rate strengthening",
                   neutral_curve="Transported signed curve RSF requires rate strengthening",
                   zero="RSF requires positive", original="Signed curve RSF requires rate strengthening")


def replace(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def run(root, name):
    folder = root/name
    folder.mkdir()
    exe = root/("pre-guard" if name == "original" else "build/aspect-release")
    ranks = 2 if name in ("pair", "resume") else 1
    library = root/"plugin/libstationary_cuts.release.so"
    prm = (root/"plugin/stationary.prm").read_text()
    positive = name not in unsupported
    if positive:
        library = f"{library}, {root}/audit/libcut_audit.release.so"
        prm = replace(prm, "fault RSF, shear band loading", "fault RSF, shear band loading, cut audit")
    prm = replace(prm, "./libstationary_cuts.release.so", str(library))
    prm = replace(prm, "Direct effect = 0.0137", f"Direct effect = {effects.get(name, .009)}")
    if ranks == 2:
        # Keep the entire hold and the first checkpoint, before rapid sliding.
        prm = replace(prm, "End time = 0.0126953125", f"End time = {9*D}")
        prm = replace(prm, "linear solver = direct", "linear solver = distributed Krylov")
        prm = replace(prm, "Steps between checkpoint = 9", "Steps between checkpoint = 7")
        prm = replace(prm, "Number of checkpoints to keep = 4", "Number of checkpoints to keep = 16")
    if name == "resume":
        saved = Path(output)/"restart/01"
        shutil.copytree(root/"pair"/saved, folder/saved)
        prm += "\nset Resume computation = true\nsubsection Checkpointing\n set Resume checkpoint = 1\nend\n"
    if name == "outside":
        # H = F/(1-F). Raise the actual pressure by 1e-8 relative to equality.
        G = 80.e9/3
        H = 2*G*60000/(85.e6)**2*.25*1.25/.75**2
        pressure = G*1.e-6/(H*.125*.01)
        prm = replace(prm, "compression = 70e6", f"compression = {pressure*(1+1.e-8):.17g}")
    if name == "wide":
        prm = replace(prm, "Half width = 0.0625", "Half width = 0.08")
    if name == "zero":
        prm = replace(prm, "Direct effect = 0.009", "Direct effect = 0")
    if name in ("transported", "neutral_curve"):
        prm = (root/"new-nodal/case.prm").read_text()
        prm = replace(prm, "Direct effect = .10", "Direct effect = "+(".010" if name == "neutral_curve" else ".009"))
        prm = replace(prm, "Evolution effect = .05", "Evolution effect = .010")
    (folder/"input.prm").write_text(prm)
    if positive:
        with (folder/"validate.log").open("w") as log:
            subprocess.run([exe, "--validate", "input.prm"], cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=90)
    command = [sys.executable, runner, "--measure", exe, "input.prm"]
    if ranks > 1:
        command = ["mpirun", "--bind-to", "none", "-np", str(ranks), *command]
    start = time.monotonic()
    with (folder/"log").open("w") as log:
        code = subprocess.run(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT, timeout=900).returncode
    elapsed = time.monotonic()-start
    (folder/"elapsed").write_text(str(elapsed))
    record = (folder/"log").read_text()
    print(name, code, elapsed, flush=True)
    if positive:
        assert code == 0, record[-1800:]
    else:
        assert code != 0 and unsupported[name] in record, record[-1800:]
        assert "Timestep 1:" not in record and "Growing Newton work:" not in record
        assert not (folder/output/"band.txt").exists()


if __name__ == "__main__":
    for case in sys.argv[2:]:
        run(Path(sys.argv[1]).resolve(), case)
