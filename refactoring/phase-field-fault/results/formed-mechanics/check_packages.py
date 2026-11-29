"""Check that the qualified source pin is the only change to either scientific package."""
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile


def check(previous, current, revision):
    with ZipFile(previous) as old, ZipFile(current) as new:
        if old.namelist() != new.namelist():
            raise ValueError(f'Package manifest changed in {current}')
        changes = [name for name in old.namelist() if old.read(name) != new.read(name)]
        expected = [name for name in new.namelist() if name.endswith('/README.md')]
        if len(expected) != 1 or changes != expected or revision.encode() not in new.read(expected[0]):
            raise ValueError(f'Expected updated core pin {revision} only in {expected}, found {changes}')
        print(current.name, len(new.namelist()), 'members, SHA-256', hashlib.sha256(current.read_bytes()).hexdigest())


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    for directory, archive in [('fault-parcel', 'example2_granite.zip'), ('unified-stress', 'bp3-stampede3.zip')]:
        check(here.parent / directory / archive, here / archive, sys.argv[1])
