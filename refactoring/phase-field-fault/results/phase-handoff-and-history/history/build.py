"""Observe an extra incoming transport leg in a private Release unity build.

Run at the source root. The probe uses copies of accepted records. Its return
value is discarded. The normal incoming and outgoing paths still run.
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def instrument(text):
    # The extra leg uses the same three calls as the normal leg, including
    # the accepted velocity, physical inlet and characteristic MPI lookup.
    anchor = "auto mobile_strain = project_mobile_strain(stress_fields[0],accepted,"
    end = "parcel_fields,start+half_step,half_step);"
    leg = text[text.index(anchor):text.index(end) + len(end)]
    probe = leg.replace(",accepted,", ",fixture,").replace("parcel_parent = ", "")
    probe = replace_once(probe, "const auto stress =", "observer.projected = mobile_strain.resolved;\n        const auto stress =")
    setup = Path(__file__).with_name("fixtures.inc").read_text()
    text = replace_once(text, leg, leg+"\n"+replace_once(setup, "// RUN LEG", probe))
    start = "using NativeField = std::map<CellId,std::vector<NativeValues>>;"
    text = replace_once(text, start, start+"""
    struct
    {
      bool ramp;
      std::ofstream output;
      Transport::CellStress projected;
    } observer;
    """)
    # The ramp also supplies controlled source and receiver phases at
    # selected columns, independently of the DG phase equation.
    phase = "const auto phase = phase_on_rule(simulator,cell,rule,phase_field_index,fields);"
    assert text.count(phase) == 2
    text = text.replace(phase, phase.removeprefix("const ")+"""
              if (observer.output.is_open() && observer.ramp && cell->vertex(0)[0] == 1.)
                std::fill(phase.begin(),phase.end(),0.);""")
    arrival = "const auto arriving_phase = phase_on_rule(simulator,cell,rule,phase_field_index,arriving);"
    text = replace_once(text, arrival, arrival.removeprefix("const ")+"""
              if (observer.output.is_open() && observer.ramp)
                {
                  constexpr double damage[] = {.2,0.,1.e-12,.25,.2,1.-1.e-9,1.,.15};
                  std::fill(arriving_phase.begin(),arriving_phase.end(),damage[int(4*cell->vertex(0)[0])]);
                }""")
    sample = "maximum_discarded = std::max(maximum_discarded,discarded);"
    watch = Path(__file__).with_name("observe.inc").read_text()
    return "#include <fstream>\n"+replace_once(text, sample, sample+"\n"+watch)


def build_probe(build, out):
    out.mkdir(parents=True)
    src = Path("source/material_model/phase_field_fault/cohesive_curve_history.cc").resolve()
    (out/src.name).write_text(instrument(src.read_text()))
    entry, = [e for e in json.loads((build/"compile_commands.json").read_text())
              if "/Unity/" in e["file"] and str(src) in Path(e["file"]).read_text()]
    unity = out/Path(entry["file"]).name
    unity.write_text(replace_once(Path(entry["file"]).read_text(), str(src), str(out/src.name)))
    obj = unity.with_suffix(".o")
    command = entry["command"].replace(entry["output"], str(obj)).replace(entry["file"], str(unity))
    subprocess.run(shlex.split(command), cwd=build, check=True)
    link = (build/"CMakeFiles/aspect.exe.release.dir/link.txt").read_text()
    link = replace_once(link, entry["output"], str(obj))
    link = replace_once(link, " -o aspect-release ", f" -o {out}/aspect-release ")
    link = link.replace("CMakeFiles/aspect.exe.release.dir/link.d", str(out/"link.d"))
    subprocess.run(shlex.split(link), cwd=build, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build_probe(args.build.resolve(), args.out.resolve())
