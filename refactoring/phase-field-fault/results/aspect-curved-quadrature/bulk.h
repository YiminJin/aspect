/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef aspect_test_section_bulk_h
#define aspect_test_section_bulk_h

#include "specimen.h"
#include <aspect/simulator_access.h>
#include <aspect/phase_field/fracture_rows.h>
#include <deal.II/fe/fe_values.h>
#include <fstream>
#include <set>

namespace aspect::Probe
{
  using Values = std::vector<double>;
  using Access = SimulatorAccess<2>;
  using Index = types::global_dof_index;

  void sum(Values &v, const MPI_Comm comm)
  {
    AssertThrowMPI(MPI_Allreduce(MPI_IN_PLACE,v.data(),v.size(),MPI_DOUBLE,MPI_SUM,comm));
  }

  // Same Cartesian contract as StationaryLayout. Its private grid_lines
  // helper lives inside a material history which this test never creates.
  Grid grid_lines(const Access &sim)
  {
    Grid local, result;
    for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        for (unsigned int d=0; d<2; ++d)
          {
            const double a=cell->vertex(0)[d], b=cell->vertex(3)[d];
            AssertThrow(b>a,ExcInternalError());
            for (const auto v : cell->vertex_indices())
              AssertThrow(cell->vertex(v)[d]==((v>>d)&1 ? b : a),ExcMessage("Non-Cartesian cell."));
            local[d].push_back(a);
            local[d].push_back(b);
          }
    for (unsigned int d=0; d<2; ++d)
      {
        auto &axis=result[d];
        for (const auto &part : Utilities::MPI::all_gather(sim.get_mpi_communicator(),local[d]))
          axis.insert(axis.end(),part.begin(),part.end());
        std::sort(axis.begin(),axis.end());
        axis.erase(std::unique(axis.begin(),axis.end()),axis.end());
      }
    AssertThrow((result[0].size()-1)*(result[1].size()-1)==sim.get_triangulation().n_global_active_cells(),
                ExcMessage("Expected complete Cartesian product."));
    return result;
  }

  struct Cell
  {
    DoFHandler<2>::active_cell_iterator cell;
    unsigned int number;
    std::array<Index,31> ids;
  };

  // All scratch vectors address ASPECT DoFs. Physical ordering is used
  // only for initialization, export and cross-partition comparison.
  struct Bulk
  {
    const Access &sim;
    const MPI_Comm comm;
    const Grid lines;
    const unsigned int nx, ny, nodes, mixed, impulse;
    const PhaseField::CartesianAT1 surface;
    std::vector<Cell> owned;
    std::array<unsigned int,31> local;
    std::vector<Index> global;
    Values translation, rotation, shear_lift, extension, virtual_field, indicator;
    Values physical_cells;

    Bulk(const Access &access)
      : sim(access), comm(sim.get_mpi_communicator()), lines(grid_lines(sim)),
        nx(lines[0].size()-1), ny(lines[1].size()-1), nodes((2*nx+1)*(2*ny+1)),
        mixed(2*nodes+(nx+1)*(ny+1)), impulse(nx+nx/4),
        surface(lines,sim.get_parameters().surface_energy_model,10.),
        global(mixed+9*nx *ny), translation(sim.get_dof_handler().n_dofs()),
        rotation(translation), shear_lift(translation), extension(translation),
        virtual_field(translation), indicator(translation), physical_cells(nx *ny*9)
    {
      const auto &fe=sim.get_fe();
      const auto &components=sim.introspection().component_indices;
      const unsigned int phase=components.compositional_fields.at(0);
      const auto &dg=fe.base_element(fe.component_to_base_index(phase).first);
      AssertThrow(dg.get_name().find("FE_DGQBernstein")!=std::string::npos &&
                  dg.n_dofs_per_cell()==9,ExcMessage("Need tensor Bernstein DG2."));
      for (unsigned int i=0; i<31; ++i)
        {
          const unsigned int c=i<18 ? components.velocities[i/9] : (i<22 ? components.pressure : phase);
          local[i]=fe.component_to_system_index(c,i<18 ? i%9 : (i<22 ? i-18 : i-22));
        }

      std::vector<Index> ids(fe.n_dofs_per_cell());
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            const auto locate=[&](unsigned int d)
            {
              const auto &axis=lines[d];
              return std::lower_bound(axis.begin(),axis.end(),cell->vertex(0)[d])-axis.begin();
            };
            const unsigned int x=locate(0), y=locate(1), k=y*nx+x;
            owned.push_back({cell,k,{}});
            cell->get_dof_indices(ids);
            physical_cells[9*k]=1;
            for (unsigned int i=0; i<4; ++i)
              {
                physical_cells[9*k+1+i]=cell->vertex(i/2*3)[i%2];
                physical_cells[9*k+5+i]=cell->face(i)->measure();
              }
            for (unsigned int i=0; i<31; ++i)
              {
                const auto id=ids[local[i]];
                owned.back().ids[i]=id;
                unsigned int row;
                if (i<22)
                  {
                    const auto [c,j]=fe.system_to_component_index(local[i]);
                    const auto &base=fe.base_element(fe.component_to_base_index(c).first);
                    const unsigned int degree=i<18 ? 2 : 1;
                    AssertThrow(base.degree==degree,ExcInternalError());
                    const auto p=base.unit_support_point(j);
                    const unsigned int ix=degree*x+std::lround(degree*p[0]);
                    const unsigned int iy=degree*y+std::lround(degree*p[1]);
                    row=(i<18 ? i/9 : 2)*nodes+iy*(degree*nx+1)+ix;
                  }
                else
                  row=mixed+9*k+i-22;
                AssertThrow(global[row]==0 || global[row]==id+1,ExcInternalError());
                global[row]=id+1;
              }
          }
      sum(physical_cells,comm);
      for (unsigned int i=0; i<nx*ny; ++i)
        AssertThrow(physical_cells[9*i]==1,ExcMessage("Wrong active cell ownership."));
      AssertThrowMPI(MPI_Allreduce(MPI_IN_PLACE,global.data(),global.size(),Utilities::MPI::mpi_type_id_for_type<Index>,
                                   MPI_MAX,comm));
      std::set<Index> unique;
      for (auto &id : global)
        {
          AssertThrow(id!=0 && unique.insert(id).second,ExcMessage("Bad physical DoF permutation."));
          --id;
        }
      for (unsigned int i=0; i<global.size(); ++i)
        {
          const auto id=global[i];
          if (i<2*nodes)
            {
              const auto p=position(i);
              const double x=p[0], y=p[1];
              const bool first=i<nodes;
              translation[id]=first ? .37 : -.18;
              rotation[id]=first ? -.7*y : .7*x;
              shear_lift[id]=first ? shear/G*y : 0;
              extension[id]=first ? .2*x : -.3*y;
              virtual_field[id]=first ? x*x+x*y+.6*y : -.7*y*y+.35*x*x*y+.25*x-.2*x*y;
            }
          else if (i<mixed)
            {
              const auto p=position(i);
              virtual_field[id]=1+p[0]-2*p[1];
            }
          else
            indicator[id]=(i-mixed)/9==impulse ? 1 : 0;
        }
    }

    Point<2> position(unsigned int i) const
    {
      const unsigned int degree=i>=2*nodes && i<mixed ? 1 : 2;
      unsigned int x,y;
      if (i<mixed)
        {
          const unsigned int j=degree==2 ? i%nodes : i-2*nodes;
          x=j%(degree*nx+1);
          y=j/(degree*nx+1);
        }
      else
        {
          const unsigned int j=i-mixed;
          x=2*(j/9%nx)+j%3;
          y=2*(j/9/nx)+j%9/3;
        }
      const auto coordinate=[&](unsigned int d, unsigned int n)
      {
        const auto &axis=lines[d];
        return degree==1 ? axis[n] : (axis[n/2]+axis[(n+1)/2])/2;
      };
      return Point<2>(coordinate(0,x),coordinate(1,y));
    }

    /** Unconstrained plane-strain mixed action divided by G. Include wall
     * reactions and every divergence row. Use physical Cartesian Q8, with
     * the exact AT1 variation at zero for the independent surface part. */
    Values action() const
    {
      Values rows(virtual_field.size());
      const auto velocity=sim.introspection().extractors.velocities;
      FEValues<2> fe(sim.get_mapping(),sim.get_fe(),QGauss<2>(8),
                     update_values|update_gradients|update_JxW_values);
      for (const auto &c : owned)
        {
          fe.reinit(c.cell);
          for (const auto q : fe.quadrature_point_indices())
            {
              SymmetricTensor<2,2> strain;
              double pressure=0;
              for (unsigned int i=0; i<18; ++i)
                strain+=virtual_field[c.ids[i]]*fe[velocity].symmetric_gradient(local[i],q);
              for (unsigned int i=18; i<22; ++i)
                pressure+=virtual_field[c.ids[i]]*fe.shape_value(local[i],q);
              for (unsigned int i=0; i<18; ++i)
                {
                  const auto test=fe[velocity].symmetric_gradient(local[i],q);
                  rows[c.ids[i]]+=fe.JxW(q)*(2*(strain*test)-(2*trace(strain)/3+pressure)*trace(test));
                }
              for (unsigned int i=18; i<22; ++i)
                rows[c.ids[i]]-=fe.JxW(q)*fe.shape_value(local[i],q)*trace(strain);
            }
        }
      sum(rows,comm);
      const auto at_zero=surface.variation(PhaseField::CartesianAT1::Values(9*nx*ny));
      for (unsigned int i=0; i<at_zero.size(); ++i)
        rows[global[mixed+i]]=at_zero[i];
      return rows;
    }
  };
}

#endif
