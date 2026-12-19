"""Invoke the ordinary executable on valid and deliberately unsupported decks."""
from pathlib import Path
import subprocess
import argparse
import shutil

def main(root):
    executable = root/"build/aspect"
    case = root/"case"
    directory = root/"guards"
    directory.mkdir()
    for index, (key,value,diagnostic) in enumerate([
            ("Fix cohesive phase","true","evolving stationary elastic cuts"),
            ("Cohesive integration","transported nodal","evolving stationary elastic cuts"),
            ("Crack geometry","CZM","requires AT1"),
            ("Function expression = 384.375*y;0","0;0","must prescribe the affine velocity"),
            ("Peak phase","0.19","layout, loading or physical parameters differ"),
            ("Initial section age","1.2","layout, loading or physical parameters differ"),
            ("Strike panel breaks","-0.09375","layout, loading or physical parameters differ"),
            ("Evolution effect","0.0157","layout, loading or physical parameters differ"),
            ("X repetitions","35","requires uniform square cells")]):
        text = (case/"seed.prm").read_text()
        folder = directory/str(index)
        folder.mkdir()
        matches = [line for line in text.splitlines() if "set "+key in line]
        assert len(matches)==1
        deck = text.replace(matches[0], " set "+key.split(" =")[0]+" = "+value)
        deck += f"\nset Output directory = {folder}\n"
        if key in ("Peak phase","Initial section age","Strike panel breaks","Evolution effect"):
            shutil.copytree(root/"direct2/restart/25",folder/"restart/25")
            deck += """set Resume computation = true
subsection Checkpointing
 set Number of checkpoints to keep = 32
 set Resume checkpoint = 25
end
"""
        path = folder/"invalid.prm"
        path.write_text(deck)
        with (folder/"log").open("w") as stream:
            result = subprocess.run([executable,path],cwd=case,stdout=stream,stderr=subprocess.STDOUT,timeout=40)
        assert result.returncode and diagnostic in (folder/"log").read_text(),(key,diagnostic,folder)
        print("Rejected",key,diagnostic,flush=True)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root.resolve())
