"""Generate two private unity units from the unmodified Stage 12B recipe."""
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
base=here.parent/"normal-cut-signed-work"
sys.path.insert(0,str(base))
import private_build as previous
from capture import stage,replace,prepare


def history(source):
    text=f'#include "{here}/station_state.h"\n'+previous.history(source)
    text=replace(text,"    precision::pending.clear();",
                 "    precision::pending.clear();\n    station::pending.clear();")
    text=replace(text,"        precision::accepted.swap(precision::pending);",
                 """        precision::accepted.swap(precision::pending);
        station::accepted.swap(station::pending);
        if (!station::accepted.empty() && Utilities::MPI::this_mpi_process(simulator.get_mpi_communicator())==0)
          {
            std::ofstream state("inventory-"+std::to_string(accepted.step)+".txt");
            for (const auto &point:station::accepted)
              state << std::setprecision(17) << point[0] << ' ' << point[1] << ' ' << point[2] << '\\n';
          }""")
    text=replace(text,"            ar >> tails;","            ar >> tails;\n            ar >> station::accepted;")
    return replace(text,"          ar << tails;","          ar << tails;\n          ar << station::accepted;")


if __name__=="__main__" and sys.argv[3]=="history":
    root=Path(sys.argv[2]).resolve()
    prepare(Path(sys.argv[1]).resolve(),root,[22])
    stage.history=history
    stage.build(root,"history")


def checked_response():
    header=(base/"precision.h").read_text().replace("#pragma once","")
    for item in ("arithmetic.h","tails.h"):
        header=replace(header,f'#include "{item}"',f'#include "{base/item}"')
    header=replace(header,"    int fault=0;",'''    int fault=0;
    bool invalid=false;
    const bool redistribute=bool(std::ifstream("redistribute"));
    const bool inject_nan=bool(std::ifstream("bad-check"));''')
    header=replace(header,"      local_error=0;","      local_error=0;\n      invalid=false;")
    header=replace(header,"recover && fault==3","recover && redistribute")
    header=replace(header,"      local_error=fmaxq(local_error,fabsq(check-rate));",
                   """      const Real observed=inject_nan && k==26 ? nanq("") : rate;
      if (!finiteq(check) || !finiteq(observed) || !finiteq(f) || !finiteq(stress) ||
          !finiteq(shear) || !finiteq(signed_sum) || !finiteq(absolute_sum))
        invalid=true;
      else
        local_error=fmaxq(local_error,fabsq(check-observed));""")
    return header


def assembly(source):
    text=previous.assembly(source)
    text=replace(text,f'#include "{base}/precision.h"',checked_response()+f'\n#include "{here}/stations.h"')
    diag=(previous.prior/"diagnostics.h").read_text().replace("#pragma once","")
    diag=replace(diag,"    data.sample_material(s,solution,suffix);","""    if (data.mesh.cuts)
      station::recovery().prepare(s,fields,data,local_rows(s),suffix);
    data.sample_material(s,solution,suffix);
    if (station::recovery().log.is_open())
      station::recovery().log.close();""")
    text=replace(text,f'#include "{previous.prior}/diagnostics.h"',diag)
    text=replace(text,"const double b=at_label(load,labels[i])","double b=at_label(load,labels[i])")
    text=replace(text,"double(precision::balance(b,C,parent,s.h).speed)",
                 "station::recovery().rate(i,labels[i],parent,s.h,b,C)")
    text=replace(text,"""    if (experiment::config().cuts && precision::sections().fault)
      AssertThrow(Utilities::MPI::max(double(precision::sections().local_error),comm)<1.e-14,
                  ExcMessage("Local rate disagrees with elastic point balance."));""",
                 r'''    if (experiment::config().cuts)
      {
        const auto &wide=precision::sections();
        AssertThrow(!Utilities::MPI::max(int(wide.invalid),comm),ExcMessage("Nonfinite local balance."));
        const double error=Utilities::MPI::max(double(wide.local_error),comm);
        unsigned int local=0;
        for (const auto &cut:wide.work)
          local+=cut.points;
        const auto counts=Utilities::MPI::gather(comm,local);
        if (Utilities::MPI::this_mpi_process(comm)==0)
          {
            std::ofstream check("local.txt",std::ios::app);
            check << std::setprecision(17) << sim.get_time() << ' ' << error;
            for (const auto count:counts)
              check << ' ' << count;
            check << '\n';
          }
        AssertThrow(error<1.e-14,ExcMessage("Local rate disagrees with elastic point balance."));
      }''')
    # Retain the physical gauge, projection system and all its stopping tests.
    text=replace(text,"    Evaluation projection;",'''    if (experiment::config().cuts && !std::ifstream("warm"))
      {
        for (const auto &[row,value]:fixed)
          if (row<nv)
            AssertThrow(value==0.,ExcMessage("Cold start requires homogeneous velocity walls."));
        for (const Index row:owned)
          if (row<nv)
            fields[row]=0.;
        fields.update_ghost_values();
      }
    Evaluation projection;''')
    target="    const auto delta = solve_prescribed_rows(projection, prescribed);"
    return replace(text,target,r'''    const auto datum=fixed.lower_bound(nv);
    AssertThrow(datum!=fixed.end() && fields[datum->first]==datum->second,ExcInternalError());
    double free_square=0;
    for (Index i=nv; i<phase_begin; ++i)
      if (i!=datum->first)
        free_square+=projection.residual[i]*projection.residual[i];
    // All direct-solver ranks import every row. The norm is collective.
    const double total=projection.residual.block(1).l2_norm();
    if (Utilities::MPI::this_mpi_process(comm)==0)
      std::ofstream("projection.txt",std::ios::app) << std::setprecision(17)
        << sim.get_time() << ' ' << datum->first << ' ' << datum->second << ' '
        << projection.residual[datum->first] << ' ' << total
        << ' ' << std::sqrt(free_square) << '\n';
    const auto delta = solve_prescribed_rows(projection, prescribed);''')


if __name__=="__main__" and sys.argv[3]=="assembly":
    def linked(text,old,new):
        return replace(text,old,new)+(" -lquadmath" if old==" -o aspect-release " else "")
    stage.assembly=assembly
    stage.replace=linked
    stage.build(Path(sys.argv[2]).resolve(),"assembly")
