"""Private side traces and parent for signed stationary Simulator experiments."""
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

import numpy as np

here = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve()
work = root/"coupled"


def fixture():
    work.mkdir()
    text = (root/"sims/frozen.cc").read_text()
    text = text.replace("static const auto values = []()", "static const auto traces = []()")
    text = text.replace("std::vector<double> data(2*layers+1);",
                        "std::vector<double> data(4*(2*layers+1));")
    text = text.replace("const unsigned int k = layer(p[1]);", """
          const auto ordinal = this->get_timestep_number()==2 ? 1 : 0;
          const auto pair = this->get_timestep()<.2 ? 2 : 0;
          const double *values = traces.data()+(ordinal+pair)*(2*layers+1);
          const unsigned int k = layer(p[1]);""")
    text = text.replace("*(time<=.25 ? 1. : -1.)", "")
    text = text.replace('std::ofstream out("step-', '''std::ofstream state("ages-"+std::to_string(this->get_timestep_number())+"-"+std::to_string(rank)+".txt");
          for (const double value:material.friction().ages_in_seconds())
            state << std::setprecision(17) << value << '\\n';
          std::ofstream out("step-''')
    repeat = Path("benchmarks/growing_fault/nodal_friction/loaded.cc").read_text()
    repeat = repeat[repeat.index("#include <aspect/time_stepping/interface.h>", repeat.index("namespace aspect::TimeStepping")-70):]
    repeat = repeat.replace("RepeatNodalStep","RepeatSlab").replace("repeat nodal step","repeat slab")
    repeat = repeat.replace("return .01;", "return .25;").replace("this->get_timestep()};","this->get_timestep()/2.};")
    repeat = repeat.replace("identical duration","half duration")
    (work/"frozen.cc").write_text(text+repeat)
    shutil.copy(root/"sims/simulator.sh",work)
    subprocess.run(["bash",work/"simulator.sh",work,"build"],check=True)


def inputs(case, name, profile, audit):
    folder = root/f"{profile}-128"
    state = np.loadtxt(folder/"states",max_rows=256*13).reshape(256,13,3)
    phase = np.loadtxt(folder/"input",skiprows=1,max_rows=256)
    age = np.loadtxt(folder/"summary")[0,5]
    native = state[:,:8,2]
    x, weights = np.polynomial.legendre.leggauss(8)
    basis = np.polynomial.legendre.legvander(x,2)
    nodes = np.polynomial.legendre.legvander([-1.,0.,1.],2)
    dg = ((native@(weights[:,None]*basis/2))*[1,3,5])@nodes.T
    with (case/"parent.txt").open("w") as output:
        for array in (phase,dg,state[:,:8,1],np.zeros_like(native),np.zeros_like(native)):
            print(*array.ravel(),file=output)
    if name not in ("projection","transfer"):
        np.savetxt(case/"native", native)
    (case/"fixed").touch()
    if name not in ("projection","transfer","storage"):
        (case/"equilibrium").touch()
    if name not in ("projection","storage","recovery"):
        (case/"stations").touch()
    np.savetxt(case/"side.txt",np.vstack([np.loadtxt(path/"side")[:2] for path in
                                          [folder,root/"retry-1"]]))
    deck = (root/"sims/signed/twin/hold.prm").read_text()
    deck = deck.replace(str(root/"sims/signed/operator"),str(work/"operator"))
    deck = deck.replace((root/"sims/signed/age.txt").read_text().strip(),str(age))
    if audit:
        deck+="\nset Nonlinear solver tolerance = 1e-17\n"
    if name=="clean":
        deck=deck.replace("time step = .25","time step = .125")
    deck += """
set Maximum relative increase in time step = 0
subsection Termination criteria
  set Termination criteria = end step
  set End step = 2
end
"""
    if name=="reject":
        deck+="""
subsection Time stepping
  set List of model names = repeat slab
end
"""
    if name=="restart":
        shutil.copytree(work/("audit-both" if audit else "both")/"output/restart/02",case/"output/restart/02")
        deck+="""
set Resume computation = true
subsection Checkpointing
  set Resume checkpoint = 2
end
"""
    (case/"hold.prm").write_text(deck)


def run(name):
    case=work/name
    case.mkdir()
    audit=name.startswith("audit-")
    name=name.removeprefix("audit-")
    inputs(case,name,"reverse" if name=="reverse" else "signed",audit)
    ranks=2 if name=="pair" else 1
    start=time.monotonic()
    with (case/"run.log").open("w") as output:
        status=subprocess.run(["mpirun","-np",str(ranks),root/"combined/aspect-release","hold.prm"],
                              cwd=case,stdout=output,stderr=subprocess.STDOUT,timeout=300)
    duration=time.monotonic()-start
    print(name,ranks,duration,status.returncode,flush=True)
    peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    (case/"cost").write_text(f"{ranks} {duration} {status.returncode} {peak}\n")
    status.check_returncode()


for mode in sys.argv[2:]:
    if mode=="build":
        fixture()
    else:
        run(mode)
