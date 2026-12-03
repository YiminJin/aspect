"""Copy completed rotating checkpoints for one-step measurement replays."""
import shutil
import sys
import time
from pathlib import Path

output, saves = (Path(arg).resolve() for arg in sys.argv[1:])
saves.mkdir(exist_ok=True)
restart = output/"restart"
while not (saves/"stop").exists():
    # ASPECT publishes the pointer only after writing all rank data.
    pointer = (restart/"last_good_checkpoint.txt").read_text().strip()
    if not pointer:
        time.sleep(1)
        continue
    src = restart/f"{int(pointer):02}"
    meta = dict(line.split(maxsplit=1) for line in (src/"metadata.txt").read_text().splitlines())
    step = int(meta["timestep_number"])-1
    dest = saves/f"{step:05}"
    if not dest.exists():
        tmp = saves/f"copy-{step}"
        shutil.copytree(src, tmp/"restart"/src.name)
        (tmp/"restart/last_good_checkpoint.txt").write_text(pointer)
        shutil.copy2(output/f"granite-strips-{step:04}.csv", tmp)
        if pointer != (restart/"last_good_checkpoint.txt").read_text().strip():
            raise ValueError("Published generation changed while copying")
        tmp.rename(dest)
    time.sleep(2)
