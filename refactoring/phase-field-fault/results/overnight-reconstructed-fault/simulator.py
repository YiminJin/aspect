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


def fixture(cells=128, cycle=False):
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
    if cycle:
        text=text.replace("layers = 256", f"layers = {2*cells}")
        text=text.replace("4*(2*layers+1)", "6*(2*layers+1)")
        text=text.replace("this->get_timestep_number()==2 ? 1 : 0",
                          "std::max(1u,this->get_timestep_number())-1")
        text=text.replace("this->get_timestep()<.2 ? 2 : 0","0")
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


def inputs(case, name, profile, audit, cells):
    folder = root/f"{profile}-{cells}"
    layers=2*cells
    state = np.loadtxt(folder/"states",max_rows=layers*13).reshape(layers,13,3)
    phase = np.loadtxt(folder/"input",skiprows=1,max_rows=layers)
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
    side=np.loadtxt(folder/"side")
    if name!="cycle":
        side=np.vstack([side[:2],np.loadtxt(root/"retry-1"/"side")[:2]])
    np.savetxt(case/"side.txt",side)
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
    if name=="cycle":
        deck=deck.replace("Y repetitions = 256",f"Y repetitions = {layers}")
        deck=deck.replace("End time = .5","End time = 1.5").replace("End step = 2","End step = 6")
    (case/"hold.prm").write_text(deck)


def run(name,cells=128,control=None):
    case=work/(control or name)
    case.mkdir()
    audit=name.startswith("audit-")
    name=name.removeprefix("audit-")
    inputs(case,name,"reverse" if name=="reverse" else "signed",audit,cells)
    if control=="uniform":
        deck=case/"hold.prm"
        deck.write_text(deck.read_text().replace("X repetitions = 2","X repetitions = 4"))
    if control in ("distributed","lift"):
        deck=case/"hold.prm"
        deck.write_text(deck.read_text().replace("linear solver = direct","linear solver = distributed Krylov"))
    ranks=2 if name=="pair" else 1
    binary=root/(control if control in ("lift","direct-lift") else "combined")/"aspect-release"
    start=time.monotonic()
    with (case/"run.log").open("w") as output:
        status=subprocess.run(["mpirun","-np",str(ranks),binary,"hold.prm"],
                              cwd=case,stdout=output,stderr=subprocess.STDOUT,timeout=300)
    duration=time.monotonic()-start
    print(name,ranks,duration,status.returncode,flush=True)
    peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    (case/"cost").write_text(f"{ranks} {duration} {status.returncode} {peak}\n")
    status.check_returncode()


for mode in sys.argv[2:]:
    if mode.startswith("cycle-"):
        cells=int(mode.split("-")[-1])
        work=root/mode
        fixture(cells,True)
        run("audit-cycle",cells)
    elif mode.startswith(("distributed-","uniform-","lift-","direct-lift-")):
        cells=int(mode.split("-")[-1])
        work=root/f"cycle-{cells}"
        run("audit-cycle",cells,mode.rsplit("-",1)[0])
    elif mode=="build":
        fixture()
    else:
        run(mode)
