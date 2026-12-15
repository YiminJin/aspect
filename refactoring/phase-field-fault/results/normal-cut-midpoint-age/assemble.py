"""Build the private Release unit using the reviewed 12C source transformations."""
from pathlib import Path
import runpy
import sys

here=Path(__file__).resolve().parent
prior=here.parent/"normal-cut-label-history"
control=runpy.run_path(str(prior/"build.py"))
stage=control["stage"]
replace=control["replace"]


def stations():
    src=(prior/"stations.h").read_text().replace("#pragma once","")
    src=replace(src,'#include "station_state.h"',
                f'#include "{prior}/station_state.h"\n#include "{here}/midpoint.h"')
    src=replace(src,'    const bool own=', '    Midpoint trial;\n    const bool own=')
    src=replace(src,"const Rows &rows, const std::string &suffix)",
                "const Rows &rows, const bool linearize, const bool recover)")
    src=replace(src,"      x.insert(x.end(),data.x.begin(),data.x.end());",
                """      if (recover)
        x.insert(x.end(),data.x.begin(),data.x.end());
      if (linearize)
        trial.gradients.assign(count,{});""")
    src=replace(src,"                        gamma+=fields", """                        if (linearize && !probe)
                          {
                            const Real scale=dy*F*n;
                            trial.gradients[l][cell.indices[rows[k]]]+=scale*X.value[i]*Y.gradient[j];
                            trial.gradients[l][cell.indices[rows[9+k]]]+=scale*X.gradient[i]*Y.value[j];
                          }
                        gamma+=fields""")
    src=replace(src,"      pending.resize(own ? count : 0);","""      AssertThrow(own,ExcInternalError());
      trial.solve(integral,s.material.friction(),s.h,linearize);
    }

    template <class System, class Columns>
    void verify(const System &s, const Columns &data, const std::string &suffix)
    {
      const auto &wide=precision::sections();
      const unsigned int count=data.labels.size();
      pending.resize(count);""")
    return replace(src,"      const auto stage=precision::balance(free,capacity,age,h);",
                   "      const auto &stage=trial.response.at(i);")


def differences(text):
    # Hold the exact same linearization for the negative control. Remove
    # only the station-to-cut age term from the condensed border action.
    text=replace(text,"    Utilities::MPI::sum(force,s.comm,force);","""    std::vector<double> age_force(force.size()), age_action(s.n);
    for (const auto &[ij,value]:station::recovery().trial.age_border)
      age_force[ij.first-s.n]-=value*direction[ij.second];
    Utilities::MPI::sum(age_force,s.comm,age_force);
    for (const auto &[indices,value]:matrix)
      if (indices.second>=s.n)
        age_action[indices.first]+=value*age_force[indices.second-s.n];
    Utilities::MPI::sum(age_action,s.comm,age_action);
    Utilities::MPI::sum(force,s.comm,force);""")
    text=replace(text,"std::abs(fd-local[i])","std::abs(fd-local[i]-border[i]+age_action[i])")
    text=replace(text,"      const auto plus=residual(delta), minus=residual(-delta);",
                 r"""      const auto plus=residual(delta);
      const auto positive=columns().stage;
      const auto minus=residual(-delta);
      if (Utilities::MPI::this_mpi_process(s.comm)==0)
        {
          std::ofstream output("force-action.txt",std::ios::app);
          for (unsigned int k=0; k<force.size(); ++k)
            {
              const double fd=(positive[k].force-columns().stage[k].force)/(2*delta);
              output << std::setprecision(17) << delta << ' ' << k << ' ' << columns().x[k]
                     << ' ' << force[k] << ' ' << age_force[k] << ' ' << fd << '\n';
            }
        }""")
    return text


def assembly(source):
    text=control["assembly"](source)
    text=replace(text,f'#include "{prior}/stations.h"',stations())
    text=replace(text,"  std::vector<double> &trial_rates()", """  std::vector<double> &cut_rates()
  {
    static std::vector<double> rates;
    return rates;
  }

  std::vector<double> &trial_rates()""")
    text=replace(text,'    columns.balance(*this,curve,transfer,solution,mode==EvaluationMode::endpoint_recovery);',
                 """    auto &stations=station::recovery();
    const bool tangent=mode==EvaluationMode::linearization;
    const bool recover=mode==EvaluationMode::endpoint_recovery;
    if (stations.trial.coupled || recover)
      stations.prepare(*this,fields,columns,experiment::local_rows(*this),tangent,recover);
    if (stations.trial.coupled)
      for (unsigned int k=0; k<columns.x.size(); ++k)
        columns.age[k]=columns.interpolate_age(stations.trial.midpoint_ages,columns.x[k]);
    columns.balance(*this,curve,transfer,solution,recover);
    if (tangent)
      stations.trial.add_age_derivative(*this,columns,evaluation);""")
    text=replace(text,"              wide.solve(k,age[k],s.h,ds[k],legacy.rate,legacy.force);",
                 """              wide.solve(k,age[k],s.h,ds[k],legacy.rate,legacy.force,
                         station::recovery().trial.coupled);""")
    text=replace(text,"const double legacy_speed, const double legacy_force)",
                 "const double legacy_speed, const double legacy_force, const bool coupled)")
    text=replace(text,"balance(m.b,m.C,age,h);","balance(m.b,m.C,age,coupled ? 0 : h);")
    text=replace(text,"station::recovery().prepare(s,fields,data,local_rows(s),suffix);",
                 "station::recovery().verify(s,data,suffix);")
    # Keep every proposal, even when ASPECT repeats the same step number.
    text=replace(text,"    data.sample_material(s,solution,suffix);",r"""    data.sample_material(s,solution,suffix);
    auto &rates=cut_rates();
    rates.resize(data.stage.size());
    for (unsigned int k=0; k<rates.size(); ++k)
      rates[k]=data.stage[k].rate;
    if (rank==0)
      {
        std::ofstream capture("candidates.bin",std::ios::binary|std::ios::app);
        const auto write=[&](const double v)
        {
          AssertThrow(std::isfinite(v),ExcInternalError());
          capture.write(reinterpret_cast<const char *>(&v),sizeof(v));
        };
        write(s.material.history().step);
        write(s.sim.get_time());
        write(2*s.h);
        for (const auto v:rates)
          write(v);
        for (const auto v:trial_rates())
          write(v);
        for (const auto v:s.material.friction().ages_in_seconds())
          write(v);
        for (const auto &point:station::accepted)
          for (const double part:point)
            write(part);
        AssertThrow(capture,ExcInternalError());
      }""")
    return differences(text)


if __name__=="__main__":
    cache,root=[Path(p).resolve() for p in sys.argv[1:]]
    (root/"base").symlink_to((cache/"base").resolve())
    out=root/"experiment"
    out.mkdir()
    for unit in (18,22):
        obj=f"unity_{unit}_cxx.o"
        (out/obj).symlink_to((cache/"experiment"/obj).resolve())
    def linked(text,old,new):
        return replace(text,old,new)+(" -lquadmath" if old==" -o aspect-release " else "")
    stage.assembly=assembly
    stage.replace=linked
    stage.build(root,"assembly")
