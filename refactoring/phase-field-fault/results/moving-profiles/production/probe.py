"""Add observers to two temporary unity objects. Reuse the handoff link recipe."""
import json
from pathlib import Path
import shlex
import subprocess
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]/"phase-handoff-and-history/history"))
from build import replace_once


def history(text):
    # Preserve both DG fields before the companion is replaced by its increment.
    anchor = "using NativeField = std::map<CellId,std::vector<NativeValues>>;"
    text = replace_once(text, anchor, anchor+"""
    Transport::CellStress saved_projection, recovered_stress;
    unsigned int leg_number = 0;""")
    anchor = "return Transport::advect_stress(simulator"
    text = replace_once(text, anchor, """saved_projection = mobile_strain.resolved;
        recovered_stress = projected_stress ? *projected_stress : Transport::CellStress();
        """+anchor)
    anchor = "double maximum_discarded = 0.;"
    text = replace_once(text, anchor, anchor+"""
        std::ofstream record("leg-"+std::to_string(++leg_number)+"-"+
                             std::to_string(Utilities::MPI::this_mpi_process(comm))+".bin",std::ios::binary);""")
    anchor = "maximum_discarded = std::max(maximum_discarded,discarded);"
    return replace_once(text, anchor, anchor+"\n"+(here/"record.inc").read_text())


def assembly(text):
    anchor = "transfer.sum(comm);"
    watch = """
    std::ofstream sums("sums-"+std::to_string(Utilities::MPI::this_mpi_process(comm))+".txt",std::ios::app);
    const auto observe = [&]()
    {
      sums << std::setprecision(17);
      for (const double entry : transfer.load)
        sums << entry << ' ';
      for (unsigned int i=0; i<transfer.mobility.m(); ++i)
        for (unsigned int j=0; j<transfer.mobility.n(); ++j)
          sums << transfer.mobility(i,j) << ' ';
      sums << '\\n';
    };
    observe();
    transfer.sum(comm);
    observe();"""
    return replace_once(text, anchor, watch.lstrip())


def build(directory, out):
    out.mkdir(parents=True)
    commands = json.loads((directory/"compile_commands.json").read_text())
    link = (directory/"CMakeFiles/aspect.exe.release.dir/link.txt").read_text()
    for name, instrument in [
        ("source/material_model/phase_field_fault/cohesive_curve_history.cc", history),
        ("source/simulator/solver/phase_field_fault_assembly.cc", assembly),
    ]:
        src = Path(name).resolve()
        (out/src.name).write_text("#include <fstream>\n"+instrument(src.read_text()))
        entry, = [e for e in commands if "/Unity/" in e["file"] and str(src) in Path(e["file"]).read_text()]
        unity = out/Path(entry["file"]).name
        unity.write_text(replace_once(Path(entry["file"]).read_text(), str(src), str(out/src.name)))
        obj = unity.with_suffix(".o")
        command = entry["command"].replace(entry["output"], str(obj)).replace(entry["file"], str(unity))
        subprocess.run(shlex.split(command), cwd=directory, check=True)
        link = replace_once(link, entry["output"], str(obj))
    link = replace_once(link, " -o aspect-release ", f" -o {out}/aspect-release ")
    link = link.replace("CMakeFiles/aspect.exe.release.dir/link.d", str(out/"link.d"))
    subprocess.run(shlex.split(link), cwd=directory, check=True)


if __name__ == "__main__":
    build(*[Path(arg).resolve() for arg in sys.argv[1:]])
