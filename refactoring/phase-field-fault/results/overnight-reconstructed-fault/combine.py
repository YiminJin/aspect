"""Private Simulator build. Only the two affected unity units change."""
import json
from pathlib import Path
import shlex
import subprocess
import sys

from build import here, history, replace, sdk


def publish(text):
    text = history(text)
    text = replace(text, "namespace aspect::GrowingFault\n{", """
namespace aspect::GrowingFault::experiment { std::vector<double> &trial_rates(); }
namespace aspect::GrowingFault
{""")
    text = replace(text, "    trial.reset();\n    parcel_parent.clear();",
                   "    trial.reset();\n    experiment::trial_rates().clear();\n    parcel_parent.clear();")
    return replace(text, "const auto rates = resistance_law->curve_material_rates(trial->vertex_rates);",
                   """const auto rates = experiment::trial_rates().empty() ?
                             resistance_law->curve_material_rates(trial->vertex_rates) : experiment::trial_rates();""")


def recover(text):
    text = replace(text, "namespace aspect::GrowingFault\n{", f"""#include "{here}/recovery.h"
namespace aspect::GrowingFault
{{""")
    text = replace(text, "const bool recover = mode == EvaluationMode::endpoint_recovery;",
                   """const bool recover = mode == EvaluationMode::endpoint_recovery;
    const auto reconstruction = recover ? experiment::prepare(*this,trials,solution,slip_plane)
                                        : experiment::Recovery{};""")
    i = text.index("              // The converged midpoint lies")
    j = text.index("              AssertThrow(std::isfinite(accepted.signed_shear)",i)
    return text[:i]+"""              PointHistory endpoint_state;
              endpoint_state.signed_shear=old.signed_shear+2.*h*response.rate;
              endpoint_state.absolute_shear=old.absolute_shear+2.*h*std::abs(response.rate);
              if (reconstruction.equilibrate)
                {
                  const auto Z=old.stress/(2.*G)+old.cohesive_strain+2.*trial.strain_increment;
                  const auto d=maxwell.degradation(trial.phase);
                  const double strain=2.*(Z*slip_plane);
                  const double f=reconstruction.force;
                  endpoint_state.cohesive_strain=d.fraction()*(strain-f/G)*slip_plane;
                  endpoint_state.stress=2.*G*(Z-strain*slip_plane)
                                        +2.*(d.locked_fraction()*G*strain+d.fraction()*f)*slip_plane;
                }
              else
                {
                  using MaterialModel::Rheology::MaxwellStageCoefficients;
                  endpoint_state.stress=MaxwellStageCoefficients::endpoint(old.stress,response.stress);
                  endpoint_state.cohesive_strain=MaxwellStageCoefficients::endpoint(old.cohesive_strain,response.cohesive_strain);
                }
""" + text[j:]


def link(base, destination):
    destination.mkdir()
    target = sdk/"CMakeFiles/aspect.exe.release.dir"
    commands = json.loads((sdk/"compile_commands.json").read_text())
    command = (target/"link.txt").read_text()
    objects = {p.name:p for p in base.glob("unity_*_cxx.o")}
    assert len(objects) == 4
    changes = {"source/material_model/phase_field_fault/cohesive_curve_history.cc":publish,
               "source/simulator/solver/phase_field_fault_assembly.cc":recover}
    for item in commands:
        unit = Path(item["file"])
        if unit.parent != target/"Unity":
            continue
        name = unit.with_suffix(".o").name
        text = unit.read_text()
        for source, transform in changes.items():
            path = Path(source).resolve()
            if str(path) in text:
                changed = destination/path.name
                changed.write_text(transform(path.read_text()))
                copy = destination/unit.name
                copy.write_text(replace(text, str(path), str(changed)))
                obj = objects[name] = destination/name
                compile_command = item["command"].replace(str(unit), str(copy)).replace(item["output"],str(obj))
                subprocess.run(shlex.split(compile_command), cwd=sdk, check=True)
        if name in objects:
            command = command.replace(item["output"],str(objects.pop(name)))
    assert not objects and len(list(destination.glob("*.o"))) == 2
    command = replace(command, " -o aspect-release ", f" -o {destination}/aspect-release ")
    command = command.replace("CMakeFiles/aspect.exe.release.dir/link.d",str(destination/"link.d"))
    subprocess.run(shlex.split(command), cwd=sdk, check=True)


if __name__ == "__main__":
    link(*(Path(p).resolve() for p in sys.argv[1:]))
