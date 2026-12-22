"""Install the private FE patch in disk scratch, leaving the verified experiments intact."""
import os
from pathlib import Path
import shutil
import subprocess

here = Path(__file__).resolve().parent
lib = Path(os.environ["t"])/"lib"
lib.mkdir()
for folder in here.parent.iterdir():
    if not folder.is_dir() or folder == here:
        continue
    work = lib/folder.name
    if folder.name.startswith("aspect-curved-"):
        work.mkdir()
        for file in folder.glob("*.py"):
            shutil.copyfile(file,work/file.name)
        if (folder/"data").is_dir():
            (work/"data").symlink_to(folder/"data",target_is_directory=True)
    else:
        work.symlink_to(folder,target_is_directory=True)
subprocess.run(["patch","-d",lib,"-p1","-i",here/"hold.patch"],check=True)
