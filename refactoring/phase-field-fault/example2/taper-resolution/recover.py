"""Build the refined-run initial-guess fallback in a private Release unity object."""
import json
import shlex
from pathlib import Path
import subprocess
import sys
from margins import HERE, ROOT, WORK
from run import launch, prepare

FALLBACK=WORK/'fine-recorder'
RELEASE=ROOT/'build-granite-warm-release'
BUILD=RELEASE/'release-gcc12'
def build():
    FALLBACK.mkdir(exist_ok=True)
    original=RELEASE/'source/source/simulator/solver/midpoint_fault.cc'
    src=original.read_text()
    for anchor,name,retain in [('    finish_assembly(evaluation.residual);','stage.inc',True),
                               ('    system.restore_continuity(x);','initial_guess.inc',False)]:
        assert src.count(anchor)==1
        src=src.replace(anchor,(anchor+'\n' if retain else '')+'#include "'+str(HERE/name)+'"')
    private=FALLBACK/original.name
    private.write_text(src)
    entry,=[e for e in json.loads((BUILD/'compile_commands.json').read_text())
            if 'aspect.exe.release.dir/Unity/' in e['file'] and str(original) in Path(e['file']).read_text()]
    unit=Path(entry['file'])
    copy=FALLBACK/unit.name
    copy.write_text(unit.read_text().replace(str(original),str(private)))
    obj=FALLBACK/'stage.o'
    cmd=shlex.split(entry['command'])
    cmd[cmd.index(str(unit))]=str(copy)
    cmd[cmd.index('-o')+1]=str(obj)
    subprocess.run(cmd,cwd=BUILD,check=True)
    cmd=shlex.split((BUILD/'CMakeFiles/aspect.exe.release.dir/link.txt').read_text())
    cmd[cmd.index(entry['output'])]=str(obj)
    cmd[cmd.index('-o')+1]=str(FALLBACK/'aspect-release')
    subprocess.run([v for v in cmd if not v.startswith('-Wl,--dependency-file=')],cwd=BUILD,check=True)

if __name__=='__main__':
    for action in sys.argv[1:]:
        if action=='build':
            build()
        elif action in ('fine','fine-late'):
            if not (WORK/action).exists(): prepare(action)
            if action=='fine':
                with (WORK/action/'run.prm').open('a') as prm:
                    prm.write('\nsubsection Checkpointing\n set Additional checkpoint times = 0.000015, 0.0000225, 0.002, 0.010\nend\n')
            launch(action,FALLBACK/'aspect-release')
        else: raise ValueError(action)
