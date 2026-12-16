// Private spatial operator for the prescribed stationary elastic band.
#include "element.h"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sys/resource.h>
#include "return.h"

namespace inclined
{
  bool root()
  {
    return Utilities::MPI::this_mpi_process(MPI_COMM_WORLD)==0;
  }

  std::ofstream output(const Case &test,const std::string &kind)
  {
    std::ofstream file;
    if (root())
      {
        file.open(test.name+"."+kind);
        AssertThrow(file,ExcInternalError());
        file << std::setprecision(17);
      }
    return file;
  }

  void patch(const Case &test,const Mesh &mesh,const Rays &rule,const std::vector<Sample> &points)
  {
    auto rows=output(test,"rows"), local=output(test,"local");
    for (const bool bilinear :
    {
      false,true
    })
    {
      Values global(mesh.dofs.n_dofs()), cell(test.n*test.ny*18);
      for (const auto &p : points)
        {
          const double x=rule.s[p.ray]/half_length;
          const double f=bilinear ? fraction*mesh.strain(p,mesh.field.shape) : 1+.5*x-.2*x*x;
          const double scale=p.dr*rule.ds[p.ray]*f;
          mesh.add(global,p,scale);
          for (unsigned int j=0; j<18; ++j)
            cell[18*mesh.cells[p.cell].id+j]+=scale*p.shear[j];
        }
      sum(global);
      sum(cell);
      if (root())
        {
          mesh.write(rows,global);
          for (unsigned int i=0; i<cell.size(); ++i)
            local << cell[i] << ((i+1)%18==0 ? '\n' : ' ');
        }
    }
  }

  double cpu()
  {
    return static_cast<double>(std::clock())/CLOCKS_PER_SEC;
  }

  void run(const Case &test)
  {
    const auto start=MPI_Wtime();
    const double before=cpu();
    Mesh mesh(test);
    if (test.field=="import")
      {
        std::ifstream in("trial.txt");
        for (const auto row : mesh.field.output)
          {
            in >> mesh.field.shape[row];
            AssertThrow(in && (!mesh.constraints.is_constrained(row) || mesh.field.shape[row]==0.),
                        ExcMessage("Incompatible trial on the rectangular grid"));
          }
      }
    const double initialized=cpu();
    const Rays rule(mesh.frame,test.panels,test.order,test.max_panel_length);
    const auto points=mesh.samples(rule);
    const double cached=cpu();
    Values owner(rule.s.size()), measure(rule.s.size()), counts(rule.size);
    for (const auto &point : points)
      {
        owner[point.ray]=1;
        measure[point.ray]+=point.dr;
        counts[point.id]+=1;
      }
    sum(owner);
    sum(measure);
    sum(counts);
    AssertThrow(std::all_of(counts.begin(),counts.end(),[](double n)
    {
      return n==1;
    }), ExcInternalError());
    double ray_error=0;
    for (double length : measure)
      ray_error=std::max(ray_error,std::abs(length-2*half_width));
    AssertThrow(ray_error<1.e-13, ExcInternalError());
    unsigned int extra=0;
    if (test.field=="patch")
      patch(test,mesh,rule,points);
    else
      extra=physical(test,mesh,rule,points);
    Values cost {initialized-before,cached-initialized,cpu()-cached};
    sum(cost);
    const double elapsed=Utilities::MPI::max(MPI_Wtime()-start,MPI_COMM_WORLD);
    rusage usage {};
    getrusage(RUSAGE_SELF,&usage);
    const auto rss=Utilities::MPI::max(usage.ru_maxrss/1024.,MPI_COMM_WORLD);
    if (root())
      std::cout << std::setprecision(14) << test.name << ' ' << rule.s.size() << ' ' << rule.size
                << ' ' << extra << ' ' << std::count_if(owner.begin(),owner.end(),[](double n)
      {
        return n>1;
      })
        << ' ' << rule.shortest << ' ' << ray_error << ' ' << mesh.pin << ' '
        << cost[0] << ' ' << cost[1] << ' ' << cost[2] << ' ' << elapsed << ' ' << rss << std::endl;
  }
}

#include "history.h"

int main(int argc,char **argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc,argv,1);
  try
    {
      AssertThrow(argc==2,dealii::ExcInternalError());
      std::ifstream input(argv[1]);
      AssertThrow(input,dealii::ExcInternalError());
      inclined::Case test;
      while (input>>test.name>>test.field>>test.n>>test.ny>>test.angle>>test.shifted
             >>test.panels>>test.order>>test.stations>>test.subdivisions>>test.reverse_owners>>test.differences>>test.max_panel_length)
        inclined::run(test);
      AssertThrow(input.eof(),dealii::ExcInternalError());
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << std::endl;
      MPI_Abort(MPI_COMM_WORLD,1);
    }
}
