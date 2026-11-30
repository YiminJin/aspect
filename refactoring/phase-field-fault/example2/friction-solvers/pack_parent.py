"""Pack the last accepted granite parent and its final observed strips for a continuation."""
import argparse
import csv
import io
import tarfile
from pathlib import Path


def pack(run, destination, checkpoint):
    restart = run / "output/restart"
    pointer = restart / "last_good_checkpoint.txt"
    generation_id = int(pointer.read_text()) if checkpoint is None else checkpoint
    generation = restart / f"{generation_id:02d}"
    metadata = dict(line.split(maxsplit=1) for line in (generation / "metadata.txt").read_text().splitlines())
    step = int(metadata["timestep_number"]) - 1
    strip_file = run / "output" / f"granite-strips-{step:04d}.csv"
    with strip_file.open() as stream:
        time = float(next(csv.DictReader(stream))["time_s"])
    if time >= float(metadata["time"]):
        raise ValueError(f"Observed endpoint {step} at {time} s does not match {metadata}")
    with tarfile.open(destination, "x:gz") as archive:
        selected = str(generation_id).encode()
        record = tarfile.TarInfo(str(Path(run.name) / pointer.relative_to(run)))
        record.size = len(selected)
        archive.addfile(record, io.BytesIO(selected))
        for path in (generation, strip_file):
            archive.add(path, arcname=Path(run.name) / path.relative_to(run))
    print(f"Saved accepted step {step} at {time} s; next step {metadata['timestep_number']} at {metadata['time']} s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--generation", type=int, help="Pack a retained generation instead of the latest.")
    args = parser.parse_args()
    pack(args.run, args.destination, args.generation)
