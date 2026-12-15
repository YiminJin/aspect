"""Compile three changed unity units in scratch, reuse the pinned Stage 11 base."""
import json
from pathlib import Path
import shlex
import subprocess
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"overnight-reconstructed-fault"))
from build import replace, sdk


def history(text):
    text = replace(text, "namespace aspect::GrowingFault\n{", """
namespace aspect::GrowingFault::experiment { std::vector<double> &trial_rates(); }
namespace aspect::GrowingFault
{""")
    text = replace(text, "    trial.reset();\n    parcel_parent.clear();",
                   "    trial.reset();\n    experiment::trial_rates().clear();\n    parcel_parent.clear();")
    text = replace(text, "const auto rates = resistance_law->curve_material_rates(trial->vertex_rates);",
                   """const auto rates = experiment::trial_rates().empty() ?
                             resistance_law->curve_material_rates(trial->vertex_rates) : experiment::trial_rates();""")
    text = replace(text, "const QGauss<1> line(quadrature_order);",
                   "const QGauss<1> line(quadrature_order), normal(4);")
    for item in ("j<line.size()", "bottom+line.point(j)", "length*line.weight(j)"):
        text = replace(text, item, item.replace("line", "normal"))
    # No transport in this stationary experiment. Native histories stay at the
    # same physical points and the projected DG stress is output only.
    start = text.index("        const auto phase_boundary", text.index("::transport_accepted_to_midpoint("))
    end = text.index("\n      }\n  }", start)
    text = text[:start]+"""        parcel_fields.reinit(accepted_fields);
        parcel_fields = accepted_fields;
        for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              const auto id=cell->id();
              const auto phase=phase_on_rule(simulator,cell,native_quadrature(id),phase_field_index,accepted_fields);
              auto &incoming=parcel_parent[id];
              incoming.resize(phase.size());
              for (unsigned int q=0; q<phase.size(); ++q)
                {
                  static_cast<PointHistory &>(incoming[q])=accepted.cells.at(id).at(q);
                  incoming[q].phase=incoming[q].accepted_phase=phase[q];
                }
            }"""+text[end:]
    start = text.index("        const auto phase_boundary", text.index("::transport_trial_to_endpoint("))
    end = text.index("        const auto &dg",start)
    text = text[:start]+"""        endpoint_fields.reinit(stage_fields);
        endpoint_fields = stage_fields;
"""+text[end:]
    start = text.index("        double projection = 0.;", start)
    end = text.index("        MaterialModel::write_fault_stress_fields",start)
    text = text[:start]+"""        for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            recovered[cell->id()]=project_tensor(dg,native_quadrature(cell->id()),
                                                 trial->cells.at(cell->id()),&MaxwellState::stress);
"""+text[end:]
    return replace(text, "          return stress.at(cell->id());", "          return recovered.at(cell->id());")


def stations(text):
    # Hold the Q1 graph fixed while varying material spacing. The original
    # four Q8 panels are the default. Only fresh labelled experiments vary it.
    text = replace(text, "    const QGauss<1> line(8);", """    unsigned int panels=4;
    std::ifstream file("panels");
    if (file)
      file >> panels;
    AssertThrow(panels>0 && panels<=64,ExcInternalError());
    const QGauss<1> line(8);""")
    text = replace(text, "panel<4;", "panel<panels;")
    text = replace(text, "(panel+line.point(q)[0])/4.", "(panel+line.point(q)[0])/panels")
    return "#include <fstream>\n"+replace(text, "line.weight(q)/4.", "line.weight(q)/panels")


def build(root, mode):
    out = root/"experiment"
    out.mkdir(exist_ok=True)
    target = sdk/"CMakeFiles/aspect.exe.release.dir"
    objects = {p.name:p for p in (root/"base").glob("unity_*_cxx.o")}
    assert len(objects) == 4
    sources = {"stations":"source/material_model/rheology/rate_and_state_friction.cc",
               "history":"source/material_model/phase_field_fault/cohesive_curve_history.cc",
               "assembly":"source/simulator/solver/phase_field_fault_assembly.cc"}
    link = (target/"link.txt").read_text()
    for item in json.loads((sdk/"compile_commands.json").read_text()):
        unit = Path(item["file"])
        if unit.parent != target/"Unity":
            continue
        name = unit.with_suffix(".o").name
        text = unit.read_text()
        for label, source in sources.items():
            path = Path(source).resolve()
            if str(path) not in text:
                continue
            obj = objects[name] = out/name
            if mode == "all" or label == mode:
                changed = out/path.name
                transform = {"history":history, "assembly":assembly, "stations":stations}[label]
                changed.write_text(transform(path.read_text()))
                copy = out/unit.name
                copy.write_text(replace(text, str(path), str(changed)))
                command = item["command"].replace(str(unit), str(copy)).replace(item["output"],str(obj))
                subprocess.run(shlex.split(command),cwd=sdk,check=True)
        if name in objects:
            link = link.replace(item["output"],str(objects.pop(name)))
    if mode in ("history","stations"):
        return
    assert not objects and len(list(out.glob("*.o"))) == 3
    link = replace(link, " -o aspect-release ", f" -o {out}/aspect-release ")
    link = link.replace("CMakeFiles/aspect.exe.release.dir/link.d",str(out/"link.d"))
    subprocess.run(shlex.split(link),cwd=sdk,check=True)


def assembly(text):
    text = replace(text, "namespace aspect::GrowingFault\n{", f"""#include "{here}/normal_cut.h"
#include "{here}/diagnostics.h"
namespace aspect::GrowingFault
{{""")
    text = replace(text, "friction_dofs(m.history().vertex_rates.size())",
                   "friction_dofs(experiment::config().cuts ? experiment::config().size() : m.history().vertex_rates.size())")
    text = replace(text, "    const auto trials = gather_bulk_contributions", """    auto &columns=experiment::columns();
    columns.reset(dynamic_cast<const experiment::Law &>(material.friction()));
    const auto trials = gather_bulk_contributions""")
    text = replace(text, "    const auto solution = solve_curve_balance(curve, transfer);", """    CurveSolution solution;
    if (!experiment::config().cuts)
      solution=solve_curve_balance(curve,transfer);
    columns.balance(*this,curve,transfer,solution,mode==EvaluationMode::endpoint_recovery);""")
    text = replace(text, "    finish_residual(fields, evaluation);",
                   """    experiment::apply_load(*this,fields,evaluation);
    finish_residual(fields, evaluation);""")
    text = replace(text, "      finish_endpoint_recovery(fields, curve, transfer, solution, evaluation);", """      {
        experiment::record(*this,fields,evaluation,solution);
        finish_endpoint_recovery(fields,curve,transfer,solution,evaluation);
        if (experiment::config().differences)
          experiment::check_action(*this,fields);
      }""")
    text = replace(text, "          states.push_back(trial);", """          if (trial.foot.active)
            {
              auto &columns=experiment::columns();
              columns.add(columns.index(point.position,q),point.area,free.rate,free.fraction,G,h,
                          incoming.stress*slip_plane,2.*(incoming.cohesive_strain*slip_plane),
                          2.*(trial.strain_increment*slip_plane));
            }
          states.push_back(trial);""")
    text = replace(text, "          const double f = foot.active ? foot.interpolate(solution.tractions) : 0.;",
                   """          const auto &columns=experiment::columns();
          const unsigned int k=foot.active ? columns.index(point.position,q) : 0;
          const double f=foot.active ? columns.stage[k].force : 0.;""")
    start = text.index("              // The converged midpoint lies")
    end = text.index("              AssertThrow(std::isfinite(accepted.signed_shear)",start)
    text = text[:start]+"""              PointHistory endpoint_state;
              endpoint_state.signed_shear=old.signed_shear+2.*h*response.rate;
              endpoint_state.absolute_shear=old.absolute_shear+2.*h*std::abs(response.rate);
              const auto Z=old.stress/(2.*G)+old.cohesive_strain+2.*trial.strain_increment;
              const auto d=maxwell.degradation(trial.phase);
              const double strain=2.*(Z*slip_plane);
              const double end_force=foot.active ? columns.end_force[k] : 0.;
              endpoint_state.cohesive_strain=d.fraction()*(strain-end_force/G)*slip_plane;
              endpoint_state.stress=2.*G*(Z-strain*slip_plane)
                                    +2.*(d.locked_fraction()*G*strain+d.fraction()*end_force)*slip_plane;
"""+text[end:]
    text = replace(text, "              if (foot.active)\n                {", """              if (foot.active && columns.mesh.cuts)
                {
                  evaluation.jacobian[{row,n+k}]+=force_column;
                  evaluation.jacobian[{n+k,row}]-=columns.stage[k].derivative*point.area/columns.ds[k]*field_derivative.rate;
                }
              else if (foot.active)
                {""")
    text = replace(text, "    b.adjoint_defect -= b.friction_work;", """    if (Utilities::MPI::this_mpi_process(comm)==0)
      std::ofstream("work.txt",std::ios::app) << std::setprecision(17)
        << sim.get_time() << ' ' << h << ' ' << b.adjoint_defect << ' ' << b.friction_work << ' '
        << signed_work_roundoff << '\\n';
    b.adjoint_defect -= b.friction_work;""")
    text = replace(text, "          throw ExcNonlinearSolverNoConvergence();\n      }\n    return solution;",
                   """          {
            if (Utilities::MPI::this_mpi_process(comm)==0)
              {
                std::ofstream out("inner.txt",std::ios::app);
                dealii::Vector<double> residual(solution.rates.size());
                transfer.mass.vmult(residual,solution.rates);
                transfer.mobility.vmult_add(residual,solution.tractions);
                residual-=transfer.load;
                out << std::setprecision(17) << residual.linfty_norm() << ' ' << transfer.load.linfty_norm();
                for (unsigned int i=0; i<residual.size(); ++i)
                  out << ' ' << transfer.load[i] << ' ' << solution.rates[i] << ' ' << solution.tractions[i];
                out << '\\n';
              }
            throw ExcNonlinearSolverNoConvergence();
          }
      }
    return solution;""")
    return replace(text, "b.friction_work=2.*h*(solution.tractions*moments);",
                   "b.friction_work=experiment::config().cuts ? experiment::columns().work : 2.*h*(solution.tractions*moments);")


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv)>2 else "all")
