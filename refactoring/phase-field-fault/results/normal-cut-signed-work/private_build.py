"""Build only scratch unity units. Inherit the frozen Stage 12 transformations."""
from capture import here, prior, prepare, stage, replace, Path, sys

old_history = stage.history
old_assembly = stage.assembly


def history(source):
    text = f'#include "{here}/tails.h"\n'+old_history(source)
    text = replace(text, "    experiment::trial_rates().clear();",
                   "    experiment::trial_rates().clear();\n    precision::pending.clear();")
    text = replace(text, "        accepted = std::move(*trial);",
                   "        accepted = std::move(*trial);\n        precision::accepted.swap(precision::pending);")
    text = replace(text,"            ar >> points;", """            ar >> points;
            precision::Tails tails;
            ar >> tails;
            precision::accepted.clear();""")
    text = replace(text,"                  history = saved;", """                  history = saved;
                  const auto key=cell->id().to_string();
                  if (tails.count(key))
                    precision::accepted.emplace(key,tails.at(key));""")
    text = replace(text,"    auto parts = Utilities::MPI::gather(simulator.get_mpi_communicator(), local);",
                   """    auto parts = Utilities::MPI::gather(simulator.get_mpi_communicator(), local);
    auto extras = Utilities::MPI::gather(simulator.get_mpi_communicator(), precision::accepted);""")
    return replace(text,"          ar << all;", """          ar << all;
          precision::Tails tails;
          for (auto &part:extras)
            tails.merge(part);
          ar << tails;""")


if __name__=="__main__" and sys.argv[3]=="history":
    prepare(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),[22])
    stage.history = history
    stage.build(Path(sys.argv[2]).resolve(),"history")


def assembly(source):
    text=old_assembly(source)
    header=(prior/"normal_cut.h").read_text().replace("#pragma once","")
    header=replace(header,"      work=0.;","""      work=0.;
      if (mesh.cuts)
        precision::sections().reset(mesh.size());""")
    header=replace(header,"        Utilities::MPI::sum(*v,s.comm,*v);","""        Utilities::MPI::sum(*v,s.comm,*v);
      if (mesh.cuts)
        precision::sections().reduce(s,recover);""")
    header=replace(header,"              stage[k]=solve(law,s.material.curve_compression(),s.h,age[k],load[k],capacity[k]);",
                   """              const auto legacy=solve(law,s.material.curve_compression(),s.h,age[k],load[k],capacity[k]);
              auto &wide=precision::sections();
              wide.solve(k,age[k],s.h,ds[k],legacy.rate,legacy.force);
              load[k]=wide.moments[k].b;
              capacity[k]=wide.moments[k].C;
              const auto &value=wide.stage[k];
              stage[k]={double(value.speed),double(value.force),double(value.slope)};""")
    header=replace(header,"""              end_force[k]=(end_load[k]-2.*stage[k].rate)/capacity[k];
              work+=2.*s.h*ds[k]*stage[k].force*stage[k].rate;""",
                   """              end_force[k]=wide.endpoint[k];
              work=double(wide.line);""")
    header=replace(header,"solve(law,s.material.curve_compression(),s.h,parent,b,C).rate",
                   "double(precision::balance(b,C,parent,s.h).speed)")
    text=replace(text,f'#include "{prior}/normal_cut.h"',f'#include "{here}/precision.h"\n'+header)
    text=replace(text,"              columns.add(columns.index(point.position,q),",
                 """              if (columns.mesh.cuts)
                {
                  const auto k=columns.index(point.position,q);
                  precision::sections().add(k,id,q,cell.points.size(),columns.ds[k],point,incoming,
                                            2.*(trial.strain_increment*slip_plane),trial.phase,maxwell,h);
                }
              columns.add(columns.index(point.position,q),""")
    text=replace(text,"""          const double f=foot.active ? columns.stage[k].force : 0.;
          const auto response = maxwell.response(old,""",
                 """          const bool cut=foot.active && columns.mesh.cuts;
          auto &wide=precision::sections();
          const precision::Real force=cut ? wide.reaction(k,recover) : (foot.active ? columns.stage[k].force : 0.);
          const double f=force;
          auto response = maxwell.response(old,""")
    text=replace(text,"""          if (recover)
            {
              PointHistory endpoint_state;""","""          const double gamma=2.*(trial.strain_increment*slip_plane);
          const precision::Real rate=cut ? wide.respond(id,q,force,gamma,G,h,response,recover) : response.rate;
          if (recover)
            {
              PointHistory endpoint_state;""")
    text=replace(text,"              AssertThrow(std::isfinite(accepted.signed_shear)",
                 """              if (cut)
                {
                  const auto legacy=maxwell.response(old,trial.strain_increment,trial.phase,h,slip_plane,
                                                     wide.previous_force[k],CohesiveMaxwell::ResponseMode::physical);
                  wide.store(k,id,q,point,gamma,force,rate,G,h,legacy.rate,endpoint_state);
                }
              AssertThrow(std::isfinite(accepted.signed_shear)""")
    text=replace(text,"              b.adjoint_defect += point.area * 2.*h * f * response.rate;",
                 """              if (!cut)
                b.adjoint_defect += point.area * 2.*h * f * response.rate;""")
    text=replace(text,"    dealii::Vector<double> moments(solution.rates.size());",
                 """    if (experiment::config().cuts)
      b.adjoint_defect=precision::sections().integrate(*this,experiment::columns());
    dealii::Vector<double> moments(solution.rates.size());""")
    gate='ExcMessage("Native friction work disagrees with signed curve work at the returned midpoint."));'
    return replace(text,gate,gate+"""
    if (experiment::config().cuts && precision::sections().fault)
      AssertThrow(Utilities::MPI::max(double(precision::sections().local_error),comm)<1.e-14,
                  ExcMessage("Local rate disagrees with elastic point balance."));""")


if __name__=="__main__" and sys.argv[3]=="assembly":
    def linked(text,old,new):
        return replace(text,old,new)+(" -lquadmath" if old==" -o aspect-release " else "")
    stage.assembly=assembly
    stage.replace=linked
    stage.build(Path(sys.argv[2]).resolve(),"assembly")
