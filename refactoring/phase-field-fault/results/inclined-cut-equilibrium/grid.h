// Private 13B mechanical rows on the Simulator's actual Q2/Q1 mesh.
#pragma once
#include "dispatch.h"
#include <aspect/simulator_access.h>
#include <aspect/simulator/solver/fault_newton.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <fstream>
#include <iomanip>
#include "../inclined-cut-operator/element.h"
#include "../inclined-cut-operator/return.h"

namespace aspect::Inclined
{
  using inclined::G;
  using inclined::F;
  using inclined::Real;
  using inclined::Wide;
  using Vec=dealii::Vector<double>;
  using Matrix=SparseMatrix<double>;
  constexpr unsigned int N=16, nodes=2*N+1, velocities=2*nodes *nodes;
  constexpr unsigned int size=velocities+(N+1) *(N+1);
  constexpr double ceiling=.5/512;
  const std::array<double,5> knots {{0,4*ceiling,8*ceiling,9*ceiling,13*ceiling}};

  inline double beta(double time)
  {
    constexpr double values[] = {0,.9,1.,1.,0};
    for (unsigned int i=1; i<knots.size(); ++i)
      if (time<=knots[i])
        return 2.46e10*(values[i-1]+(values[i]-values[i-1])*(time-knots[i-1])/(knots[i]-knots[i-1]));
    return 0.;
  }

  // Spatial indices for the checkpoint and the direct solve are invariant
  // under a change in the distribution of ASPECT indices on resume.
  using Rows=std::array<unsigned int,22>;

  inline Rows indices(unsigned int cell)
  {
    Rows rows;
    for (unsigned int j=0; j<18; ++j)
      rows[j]=2*(2*(cell%N)+j%3+nodes*(2*(cell/N)+(j%9)/3))+j/9;
    for (unsigned int j=0; j<4; ++j)
      rows[18+j]=velocities+cell%N+j%2+(N+1)*(cell/N+j/2);
    return rows;
  }

  inline bool fixed(unsigned int i)
  {
    if (i>=velocities)
      return i==velocities;
    const unsigned int x=i/2%nodes,y=i/2/nodes;
    return !x || !y || x==2*N || y==2*N;
  }

  struct PointSample
  {
    unsigned int id,cut;
    double dr;
    Rows rows;
    std::array<double,18> gamma;

    double strain(const Vec &v) const
    {
      double value=0;
      for (unsigned int j=0; j<18; ++j)
        value+=gamma[j]*v[rows[j]];
      return value;
    }
  };

  // Count pilot collectives and contributed bytes, excluding protocol costs.
  struct Exchange
  {
    MPI_Comm comm;
    unsigned int ranks,rank;
    mutable unsigned long long calls=0,bytes=0;
    mutable double seconds=0;

    explicit Exchange(MPI_Comm c)
      : comm(c),ranks(Utilities::MPI::n_mpi_processes(c)),rank(Utilities::MPI::this_mpi_process(c))
    {}

    template <typename Action>
    void measure(std::size_t n,const Action &operation) const
    {
      if (ranks==1)
        return;
      const double start=MPI_Wtime();
      operation();
      seconds+=MPI_Wtime()-start;
      ++calls;
      bytes+=n;
    }

    template <typename VectorType>
    void sum(VectorType &v) const
    {
      measure(v.size()*sizeof(double),[&]()
      {
        AssertThrowMPI(MPI_Allreduce(MPI_IN_PLACE,&v[0],v.size(),MPI_DOUBLE,MPI_SUM,comm));
      });
    }

    void merge(Wide &v) const
    {
      const auto length=v.size()*sizeof(Real);
      measure(length,[&]()
      {
        Wide gathered(ranks*v.size());
        AssertThrowMPI(MPI_Allgather(v.data(),length,MPI_BYTE,gathered.data(),length,MPI_BYTE,comm));
        std::fill(v.begin(),v.end(),0);
        for (unsigned int i=0; i<gathered.size(); ++i)
          v[i%v.size()]+=gathered[i];
      });
    }

    void broadcast(Vec &v) const
    {
      measure(v.size()*sizeof(double),[&]()
      {
        AssertThrowMPI(MPI_Bcast(v.begin(),v.size(),MPI_DOUBLE,0,comm));
      });
    }
  };

  struct Grid
  {
    Exchange mpi;
    const inclined::Case config
    {"inclined","equilibrium",N,N,0,8,0,0,30.,0.,false,false,0
    };
    const inclined::Frame frame
    {
      config
    };
    const inclined::Rays rule
    {
      frame,0,8
    };
    std::vector<PointSample> points;
    std::vector<std::pair<types::global_dof_index,unsigned int>> output;
    std::vector<std::vector<std::pair<unsigned int,double>>> B;
    Wide compliance;
    SparsityPattern pattern;
    Matrix intact,local;
    Vec load;
    std::vector<double> owners;
    unsigned int split=0;
    std::string layout;

    explicit Grid(const SimulatorAccess<2> &sim)
      : mpi(sim.get_mpi_communicator()),B(rule.s.size()),compliance(B.size()),load(size),owners(N *N)
    {
      AssertThrow(B.size()==352 && rule.size==5184,ExcInternalError());
      const auto &fe=sim.get_fe();
      const auto &map=sim.get_mapping();
      const FEValuesExtractors::Vector velocity(0);
      const FEValuesExtractors::Scalar pressure(2);
      Rows system;
      std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
      const auto &support=fe.get_unit_support_points();
      std::set<unsigned int> unique;
      for (unsigned int j=0; j<ids.size(); ++j)
        {
          const auto component=fe.system_to_component_index(j).first;
          if (component>2)
            continue;
          const unsigned int p=component==2 ? 1 : 2;
          const unsigned int row=9*component+std::lround(p*support.at(j)[0])+(p+1)*std::lround(p*support[j][1]);
          system.at(row)=j;
          unique.insert(row);
        }
      AssertThrow(unique.size()==22,ExcInternalError());
      FEValues<2> whole(map,fe,QGauss<2>(8),update_gradients|update_values|update_JxW_values|update_quadrature_points);
      std::vector<double> cell_terms(N*N*22*22),shear_terms(N*N*18*18);
      std::vector<double> shape(B.size()*velocities),counts(rule.size),present(B.size());
      const auto &handler=sim.get_dof_handler();
      for (const auto &cell:handler.active_cell_iterators())
        if (cell->is_locally_owned())
          {
            const unsigned int id=unsigned(N*cell->center()[0])+N*unsigned(N*cell->center()[1]);
            const Rows rows=indices(id);
            owners[id]=mpi.rank+1;
            cell->get_dof_indices(ids);
            for (unsigned int j=0; j<22; ++j)
              if (handler.locally_owned_dofs().is_element(ids[system[j]]))
                output.emplace_back(ids[system[j]],rows[j]);
            // Body force on the complete square, independent of the band.
            whole.reinit(cell);
            for (const auto q:whole.quadrature_point_indices())
              {
                const auto x=whole.quadrature_point(q)-frame.center;
                const double s=x*frame.t,r=x*frame.normal,w=whole.JxW(q);
                const auto body=r*std::exp(-.5*(r*r/.0064+s*s/.0576))*frame.t;
                std::array<SymmetricTensor<2,3>,18> E;
                std::vector<double> div(18),p(4);
                for (unsigned int j=0; j<18; ++j)
                  {
                    load[rows[j]]+=w*(body*whole[velocity].value(system[j],q))/G;
                    const auto e=whole[velocity].symmetric_gradient(system[j],q);
                    div[j]=trace(e);
                    for (unsigned int a=0; a<2; ++a)
                      for (unsigned int b=a; b<2; ++b)
                        E[j][a][b]=e[a][b];
                    E[j]=deviator(E[j]);
                  }
                auto *entry=cell_terms.data()+id*22*22;
                for (unsigned int i=0; i<18; ++i)
                  for (unsigned int j=0; j<18; ++j)
                    entry[22*i+j]+=w*Assemblers::viscous_strain_rate_work(1.,E[i],E[j]);
                for (unsigned int i=0; i<4; ++i)
                  p[i]=whole[pressure].value(system[18+i],q);
                Assemblers::assemble_pressure_divergence(p,div,1.,w,[&](unsigned int i,unsigned int j,double a,double b)
                {
                  entry[22*(18+i)+j]+=a;
                  entry[22*j+18+i]+=b;
                });
              }
            const auto &samples=rule.cells[id];
            if (samples.empty())
              continue;
            std::vector<dealii::Point<2>> unit;
            std::vector<double> weights;
            for (const auto &p:samples)
              {
                unit.push_back(p.unit);
                weights.push_back(p.dr*rule.ds[p.ray]/cell->measure());
              }
            FEValues<2> native(map,fe,Quadrature<2>(unit,weights),update_gradients|update_JxW_values);
            native.reinit(cell);
            for (const auto q:native.quadrature_point_indices())
              {
                const auto &p=samples[q];
                const unsigned int k=p.ray;
                const double dr=native.JxW(q)/rule.ds[k];
                AssertThrow(dr>0 && std::abs(dr/p.dr-1)<2.e-13,ExcInternalError());
                PointSample point {p.id,k,dr,rows,{}};
                ++counts[p.id];
                present[k]=1.;
                compliance[k]+=dr*inclined::compliance;
                for (unsigned int i=0; i<18; ++i)
                  {
                    const auto strain=native[velocity].symmetric_gradient(system[i],q);
                    point.gamma[i]=2*(frame.t*(strain*frame.normal));
                    shape[k*velocities+rows[i]]+=double(F)*dr*point.gamma[i];
                  }
                for (unsigned int i=0; i<18; ++i)
                  for (unsigned int j=0; j<18; ++j)
                    shear_terms[(id*18+i)*18+j]+=native.JxW(q)*double(F)*point.gamma[i]*point.gamma[j];
                points.push_back(point);
              }
          }
      mpi.sum(cell_terms);
      mpi.sum(shear_terms);
      mpi.sum(shape);
      mpi.sum(load);
      mpi.sum(owners);
      mpi.sum(counts);
      mpi.sum(present);
      mpi.merge(compliance);
      for (double count:counts)
        AssertThrow(count==1,ExcInternalError());
      for (double owner:owners)
        AssertThrow(owner>0,ExcInternalError());
      for (double n:present)
        split+=n>1;
      AssertThrow(mpi.ranks==1 || split>0,ExcMessage("No split ray."));
      std::sort(output.begin(),output.end());
      output.erase(std::unique(output.begin(),output.end()),output.end());

      DynamicSparsityPattern sparsity(size);
      for (unsigned int id=0; id<N*N; ++id)
        for (unsigned int i:indices(id))
          for (unsigned int j:indices(id))
            sparsity.add(i,j);
      for (unsigned int k=0; k<B.size(); ++k)
        {
          for (unsigned int j=0; j<velocities; ++j)
            if (!fixed(j) && shape[k*velocities+j]!=0.)
              B[k].emplace_back(j,shape[k*velocities+j]);
          for (const auto &a:B[k])
            for (const auto &b:B[k])
              sparsity.add(a.first,b.first);
        }
      pattern.copy_from(sparsity);
      intact.reinit(pattern);
      local.reinit(pattern);
      for (unsigned int id=0; id<N*N; ++id)
        {
          const auto rows=indices(id);
          for (unsigned int i=0; i<22; ++i)
            for (unsigned int j=0; j<22; ++j)
              if (!fixed(rows[i]) && !fixed(rows[j]))
                {
                  const double a=cell_terms[(id*22+i)*22+j];
                  intact.add(rows[i],rows[j],a);
                  const double b=i<18 && j<18 ? shear_terms[(id*18+i)*18+j] : 0.;
                  local.add(rows[i],rows[j],a-b);
                }
        }
      for (unsigned int j=0; j<size; ++j)
        if (fixed(j))
          {
            load[j]=0;
            local.set(j,j,1.);
            intact.set(j,j,1.);
          }
      // Specify identities without the partition. Retain coordinates and
      // both physical measures for comparison with the independent rule.
      std::vector<std::array<double,6>> positions(rule.size);
      for (unsigned int id=0; id<N*N; ++id)
        for (const auto &p:rule.cells[id])
          positions[p.id]= {{
              double(p.ray),double(id),rule.s[p.ray],rule.ds[p.ray],
              ((id%N+p.unit[0])/N-.5) *frame.normal[0]+((id/N+p.unit[1])/N-.5) *frame.normal[1],p.dr
            }
          };
      for (const auto &position:positions)
        layout.append(reinterpret_cast<const char *>(position.data()),6*sizeof(double));
      if (!mpi.rank)
        {
          std::ofstream("layout.bin",std::ios::binary) << layout;
          std::ofstream out("mesh.txt");
          out << std::setprecision(17) << split << ' ' << pattern.n_nonzero_elements() << '\n';
          for (double owner:owners)
            out << owner-1 << ' ';
          out << '\n';
          for (double value:load)
            out << value << '\n';
        }
    }

    void report_communication(unsigned int number) const
    {
      // Exclude this reporting gather from the numerical traffic counts.
      const auto times=Utilities::MPI::gather(mpi.comm,mpi.seconds);
      if (!mpi.rank)
        {
          std::ofstream out("communication.txt",std::ios::app);
          out << std::setprecision(17) << number << ' ' << mpi.calls << ' ' << mpi.bytes;
          for (const double time:times)
            out << ' ' << time;
          out << '\n';
        }
    }

    void jacobian(Matrix &J,const Wide &slope) const
    {
      J.copy_from(local);
      for (unsigned int k=0; k<B.size(); ++k)
        {
          const double weight=double(slope[k]*rule.ds[k]/G);
          for (const auto &a:B[k])
            for (const auto &b:B[k])
              J.add(a.first,b.first,weight*a.second*b.second);
        }
    }
  };
}
