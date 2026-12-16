// Mechanical block of the frozen ASPECT element. All lengths in metres.
#pragma once
#include <aspect/simulator/assemblers/stokes.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/numerics/vector_tools.h>
#include "rays.h"

namespace inclined
{
  using Row=types::global_dof_index;
  using Values=std::vector<double>;
  constexpr double G=80.e9/3, H=2*G*6.e4/(85.e6*85.e6) *.25*1.25/(.75*.75);
  constexpr double fraction=H/(1+H), initial_stress=95.e6;

  void sum(Values &values)
  {
    AssertThrowMPI(MPI_Allreduce(MPI_IN_PLACE,values.data(),values.size(),MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD));
  }

  struct Cell
  {
    unsigned int id;
    std::vector<Row> dofs;
  };

  struct Sample
  {
    unsigned int ray,id,cell;
    double dr;
    std::array<double,18> shear;
  };

  struct Field
  {
    // Global trial, indexed in the actual DoFHandler ordering.
    Values shape, direction;
    std::vector<Row> output;
  };

  struct Mesh
  {
    const Frame frame;
    Triangulation<2> grid;
    FESystem<2> fe {FE_Q<2>(2),2,FE_Q<2>(1),1};
    MappingQ1<2> mapping;
    DoFHandler<2> dofs {grid};
    AffineConstraints<double> constraints;
    std::vector<Cell> cells;
    Field field;
    FullMatrix<double> intact {22,22};
    Vector<double> prestress;
    // FESystem interleaves pressure at vertices. Map each physical row
    // to its local FE index before extracting values or gradients.
    std::array<unsigned int,22> system;
    unsigned int pin;
    // For the one-sided direction, also inspect the opposite open slab.
    std::vector<bool> lower_velocity;
    const FEValuesExtractors::Vector velocity
    {
      0
    };
    const FEValuesExtractors::Scalar pressure
    {
      2
    };

    explicit Mesh(const Case &test) : frame(test), prestress(22)
    {
      const unsigned int n=test.n, ny=test.ny, nv=2*(2*n+1)*(2*ny+1);
      GridGenerator::subdivided_hyper_rectangle(grid, {n,ny},Point<2>(),Point<2>(1.,double(ny)/n));
      dofs.distribute_dofs(fe);
      DoFRenumbering::hierarchical(dofs);
      DoFRenumbering::component_wise(dofs, {0,0,1});
      VectorTools::interpolate_boundary_values(mapping,dofs,0,Functions::ZeroFunction<2>(3),
                                               constraints,fe.component_mask(velocity));
      constraints.add_line(nv);
      constraints.close();
      lower_velocity.resize(dofs.n_dofs());
      field.shape.resize(dofs.n_dofs());
      field.direction.resize(dofs.n_dofs());
      field.output.resize(dofs.n_dofs());
      const auto &points=fe.get_unit_support_points();
      const unsigned int rank=Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
      const unsigned int ranks=Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
      for (const auto &cell : dofs.active_cell_iterators())
        {
          std::vector<Row> ids(22);
          cell->get_dof_indices(ids);
          const unsigned int i=cell->center()[0]*n, j=cell->center()[1]*n;
          // Replicate topology, assign disjoint horizontal slabs. Reverse
          // the physical assignment without changing spatial history IDs.
          const unsigned int owner=j*ranks/ny;
          std::vector<Row> physical(22);
          for (unsigned int k=0; k<22; ++k)
            {
              const unsigned int component=fe.system_to_component_index(k).first;
              const Point<2> x=mapping.transform_unit_to_real_cell(cell,points[k]);
              const unsigned int degree=component==2 ? 1 : 2;
              const unsigned int index=std::lround(degree*n*x[0])+(degree*n+1)*std::lround(degree*n*x[1]);
              const unsigned int out=component==2 ? nv+index : 2*index+component;
              const unsigned int position=(component==2 ? 18 : component*9)+std::lround(degree*points[k][0])
                                          +(degree+1)*std::lround(degree*points[k][1]);
              system[position]=k;
              const Row row=physical[position]=ids[k];
              AssertThrow((component==2)==(row>=nv),ExcInternalError());
              if (row==nv)
                pin=index;
              field.output[out]=row;
              lower_velocity[row]=component<2 && x[1]<frame.center[1];
              if (test.field=="patch")
                {
                  if (component<2)
                    field.shape[row]=component==0 ? std::sin(5*x[0]+2*x[1])+x[0]*x[1] :
                                     std::cos(8*x[1]-3*x[0])-x[0]*x[0];
                }
              else if (!constraints.is_constrained(row))
                {
                  const double s=frame.t*(x-frame.center), r=frame.normal*(x-frame.center);
                  double modulation=1.;
                  if (test.field=="smooth")
                    modulation=.82+.16*std::cos(12*s)+.09*std::sin(9*s);
                  if (test.field=="front")
                    modulation=(.55+.45*std::tanh((s-.001)/.025))*(.96+.06*std::cos(12*s));
                  field.shape[row]=component==2 ? .04*(x[0]+2*x[1]) :
                                   frame.t[component]*r*modulation;
                  if (test.differences!=2 || x[1]>frame.center[1])
                    field.direction[row]=(component==2 ? .0003 : .0001)*std::sin(1.+.73*out);
                }
            }
          if (rank==(test.reverse_owners ? ranks-1-owner : owner))
            cells.push_back({j*n+i,physical});
        }
      AssertThrow(constraints.n_constraints()==2*(4*n+4*ny)+1,ExcInternalError());
      if (test.field!="patch")
        intact_matrix();
    }

    // Every cell is an affine translate. Integrate its intact matrix once
    // on the complete cell, including both pressure couplings.
    void intact_matrix()
    {
      AssertThrow(prestress.size()==22 && intact.m()==22 && intact.n()==22,ExcInternalError());
      FEValues<2> values(mapping,fe,QGauss<2>(3),update_gradients|update_values|update_JxW_values);
      values.reinit(dofs.begin_active());
      for (const auto q : values.quadrature_point_indices())
        {
          Values p(4),div(18);
          std::array<SymmetricTensor<2,3>,18> E;
          for (unsigned int j=0; j<18; ++j)
            {
              const auto strain=values[velocity].symmetric_gradient(system[j],q);
              div[j]=trace(strain);
              for (unsigned int a=0; a<2; ++a)
                for (unsigned int b=a; b<2; ++b)
                  E[j][a][b]=strain[a][b];
              E[j]=deviator(E[j]);
              prestress[j]+=values.JxW(q)*(initial_stress/G)*2*(frame.t*(strain*frame.normal));
            }
          for (unsigned int i=0; i<18; ++i)
            for (unsigned int j=0; j<18; ++j)
              intact(i,j)+=values.JxW(q)*aspect::Assemblers::viscous_strain_rate_work(1.,E[i],E[j]);
          for (unsigned int i=0; i<4; ++i)
            p[i]=values[pressure].value(system[i+18],q);
          aspect::Assemblers::assemble_pressure_divergence(p,div,1.,values.JxW(q),
                                                           [&](unsigned int i,unsigned int j,double a,double b)
          {
            intact(i+18,j)+=a;
            intact(j,i+18)+=b;
          });
        }
    }

    Values action(double previous, double stage, double perturbation, bool derivative) const
    {
      Vector<double> result(dofs.n_dofs()), trial(22), row(22), parent(22);
      for (const auto &cell : cells)
        {
          for (unsigned int j=0; j<22; ++j)
            {
              const auto i=cell.dofs[j];
              parent[j]=j<18 ? previous*field.shape[i] : 0.;
              trial[j]=field.direction[i];
              if (!derivative)
                trial[j]=trial[j]*perturbation+field.shape[i]*stage;
            }
          intact.vmult(row,trial);
          if (!derivative)
            {
              row+=prestress;
              for (unsigned int i=0; i<18; ++i)
                for (unsigned int j=0; j<18; ++j)
                  row[i]+=intact(i,j)*parent[j];
            }
          constraints.distribute_local_to_global(row,cell.dofs,result);
        }
      Values global(result.begin(),result.end());
      sum(global);
      return global;
    }

    std::vector<Sample> samples(const Rays &rule) const
    {
      std::vector<Sample> result;
      std::vector<unsigned int> owned(rule.cells.size(),numbers::invalid_unsigned_int);
      for (unsigned int i=0; i<cells.size(); ++i)
        owned[cells[i].id]=i;
      for (const auto &cell : dofs.active_cell_iterators())
        {
          const unsigned int id=frame.n*static_cast<unsigned int>(frame.n*cell->center()[1])
                                +static_cast<unsigned int>(frame.n*cell->center()[0]);
          if (owned[id]==numbers::invalid_unsigned_int || rule.cells[id].empty())
            continue;
          std::vector<Point<2>> points;
          Values weights;
          for (const auto &p : rule.cells[id])
            {
              points.push_back(p.unit);
              // dr is a physical line measure, ds dr a physical area.
              weights.push_back(p.dr*rule.ds[p.ray]/cell->measure());
            }
          FEValues<2> values(mapping,fe,Quadrature<2>(points,weights),
                             update_gradients|update_JxW_values|update_quadrature_points);
          values.reinit(cell);
          for (const auto q : values.quadrature_point_indices())
            {
              const auto &p=rule.cells[id][q];
              Sample a {p.ray,p.id,owned[id],values.JxW(q)/rule.ds[p.ray],{}};
              AssertThrow(a.dr>0. && std::abs(a.dr/p.dr-1)<2.e-13,ExcInternalError());
              const auto x=values.quadrature_point(q);
              AssertThrow(std::abs((x-frame.center)*frame.t-rule.s[p.ray])<1.e-14,ExcInternalError());
              for (unsigned int j=0; j<18; ++j)
                a.shear[j]=2*(frame.t*(values[velocity].symmetric_gradient(system[j],q)*frame.normal));
              result.push_back(a);
            }
        }
      return result;
    }

    double strain(const Sample &p, const Values &z) const
    {
      double value=0;
      for (unsigned int j=0; j<18; ++j)
        value+=z[cells[p.cell].dofs[j]]*p.shear[j];
      return value;
    }

    void add(Values &rows, const Sample &p, double value) const
    {
      for (unsigned int j=0; j<18; ++j)
        rows[cells[p.cell].dofs[j]]+=p.shear[j]*value;
    }

    void write(std::ostream &out, const Values &v) const
    {
      for (Row row : field.output)
        out << ' ' << v[row];
      out << '\n';
    }
  };
}
