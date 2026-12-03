"""Prepare a fresh bounded run from the indicated material parent, copying its one valid generation."""
import argparse
import hashlib
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
WORK = ROOT / "build-granite-pulse-front"
OLD = ROOT / "build-granite-pulse"

def digest(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def setup(stage):
    for path, expected in (
        (ROOT/"build-6b/release/aspect-release","ad534121667ed0721c01783dfe55c523ebf20987f9f6973a21a1b4054d7a1a88"),
        (OLD/"recorder/aspect-release","c5039506296112cc10b46b78916977f035ce02af28392a22e163225a166c8724"),
        (ROOT/"build-granite-continuity/matrix/observer/libgranite_history.release.so","eadb9bcc9116c32d189227eb8fb4b8e37b95d7b5e03cf8a5a74e01db5e00c159"),
    ):
        if digest(path) != expected: raise ValueError(f"Wrong binary identity: {path}")
    if stage=="stage1":
        parent=OLD/"saves/01559"
        last=1559
        override="set End time = 0.10010\n"
    elif stage=="taper1":
        parent=OLD/"saves/01431"
        last=1431
        override="subsection Termination criteria\n  set Termination criteria = end step\n  set End step = 1437\nend\n"
    else:
        first=WORK/"stage1"
        if (first/"launcher.exit").read_text().strip()!="0":
            raise ValueError("First segment did not exit successfully")
        parent=first/"output"
        last=max(int(p.stem.split("-")[-1]) for p in parent.glob("granite-strips-*.csv"))
        with (parent/f"granite-strips-{last:04}.csv").open() as stream:
            next(stream)
            end=float(next(stream).split(",")[0])
        if abs(end-.10010)>1e-14: raise ValueError(f"Wrong endpoint {end}")
        override="set End time = 0.10030\n"
    d=WORK/stage
    pointer=parent/"restart/last_good_checkpoint.txt"
    generation=Path(f"{int(pointer.read_text()):02}")
    source=parent/"restart"/generation
    metadata=dict(line.split(maxsplit=1) for line in (source/"metadata.txt").read_text().splitlines())
    if int(metadata["timestep_number"])!=last+1:
        raise ValueError(f"Checkpoint does not contain expected accepted parent {last}")
    d.mkdir(parents=True,exist_ok=False)
    shutil.copytree(source,d/"output/restart"/generation)
    shutil.copy2(pointer,d/"output/restart")
    shutil.copy2(parent/f"granite-strips-{last:04}.csv",d/"output")
    for name in ("base.prm","to100.prm"):
        shutil.copy2(OLD/"production"/name,d)
    (d/"run.prm").write_text("include to100.prm\n"+override)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("stage1","taper1","stage2"))
    setup(p.parse_args().stage)
