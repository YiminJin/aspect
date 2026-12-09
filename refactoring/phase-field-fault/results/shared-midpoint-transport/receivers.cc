/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator_signals.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/numerics/vector_tools_evaluate.h>
#include <fstream>

namespace aspect::Postprocess
{
  template <int dim>
  class MidpointReceivers : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        if constexpr (dim==2)
          {
            this->get_signals().post_accept_timestep.connect([this](LinearAlgebra::BlockVector &fields)
            {
              const auto &m = dynamic_cast<const MaterialModel::PhaseFieldFault<2> &>(this->get_material_model());
              if (m.uses_growing_strips())
                return;
              if (this->get_timestep_number()==0)
                {
                  const auto &intro=this->introspection();
                  LinearAlgebra::Vector u(intro.index_sets.system_partitioning[0],this->get_mpi_communicator());
                  const auto &fe=this->get_fe();
                  std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
                  for (const auto &cell:this->get_dof_handler().active_cell_iterators())
                    if (cell->is_locally_owned())
                      {
                        cell->get_dof_indices(ids);
                        for (unsigned int i=0; i<ids.size(); ++i)
                          if (fe.system_to_component_index(i).first==intro.component_indices.velocities[0] &&
                              u.locally_owned_elements().is_element(ids[i]))
                            u[ids[i]]=6.;
                      }
                  u.compress(VectorOperation::insert);
                  fields.block(0)=u;
                }
              record_curve(m.phase_profile(),fields,"accepted-"+std::to_string(this->get_timestep_number()));
            });
            this->get_signals().post_nonlinear_solver.connect([this](const SolverControl &)
            {
              if (this->get_timestep_number()!=1)
                return;
              const auto &m=dynamic_cast<const MaterialModel::PhaseFieldFault<2> &>(this->get_material_model());
              const auto &fields=this->get_solution();
              if (!m.uses_growing_strips())
                {
                  record_curve(m.mechanical_phase_profile(),fields,"midpoint");
                  return;
                }
              const auto &strips=m.strip_history();
              const auto block=this->introspection().block_indices.compositional_fields[strips.phase_field()];
              const auto &bound=strips.incoming_phase_field().block(block);
              double low=1.,high=-1.;
              for (const auto i:bound.locally_owned_elements())
                {
                  const double change=fields.block(block)[i]-bound[i];
                  low=std::min(low,change);
                  high=std::max(high,change);
                }
              std::ofstream(path("obstacle")) << std::setprecision(17)<<low<<' '<<high<<'\n';
            });
            this->get_signals().post_advection_solver.connect([this](const SimulatorAccess<2> &sim,const bool temperature,
                                                                     const unsigned int field,const SolverControl &)
            {
              if (temperature || this->get_timestep_number()!=1 || field!=sim.introspection().compositional_index_for_name("stress_xx"))
                return;
              const auto &m=dynamic_cast<const MaterialModel::PhaseFieldFault<2> &>(sim.get_material_model());
              if (!m.uses_growing_strips() || !m.strip_history().phase_is_fixed())
                return;
              using Op=GrowingFault::FaultStageSystem;
              Op op(sim,m.strip_history(),sim.get_solution());
              const auto result=op.assemble_stage(op.initial,Op::EvaluationMode::candidate_recovery);
              const auto &fe=sim.get_fe();
              const auto component=sim.introspection().component_indices.velocities[1];
              const auto &element=fe.base_element(fe.component_to_base_index(component).first);
              std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
              std::ofstream out(path("momentum"));
              out<<"x,y,area,row,load,rate,work,returned_a\n"<<std::setprecision(17);
              for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
                if (cell->is_locally_owned())
                  {
                    cell->get_dof_indices(ids);
                    for (unsigned int j=0; j<element.n_dofs_per_cell(); ++j)
                      if (element.unit_support_point(j)==Point<2>(.5,.5))
                        {
                          const auto row=ids[fe.component_to_system_index(component,j)];
                          AssertThrow(!op.fixed.count(row),ExcInternalError());
                          const auto &a=result.candidate.cells.at(cell->id())[0].cohesive_strain;
                          out<<cell->center()[0]<<','<<cell->center()[1]<<','<<cell->measure()<<','<<row<<','
                             <<op.G *result.residual[row]<<','<<result.candidate.sections[0].rate<<','
                             <<result.ledger.friction_work<<','<<2.*a[0][1]<<'\n';
                        }
                  }
            });
          }
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {};
      }

    private:
      std::string path(const std::string &name) const
      {
        return this->get_output_directory()+name+"-"+std::to_string(Utilities::MPI::this_mpi_process(this->get_mpi_communicator()))+".csv";
      }
      void record_curve(const FaultPhaseProfile<dim> &profile,const LinearAlgebra::BlockVector &fields,const std::string &name) const
      {
        std::ofstream out(path(name));
        out<<"id,x,y,integral,phase\n"<<std::setprecision(17);
        const Point<dim> probe(.1,.125);
        Utilities::MPI::RemotePointEvaluation<dim> lookup;
        GridTools::Cache<dim> cache(this->get_triangulation(),this->get_mapping());
        lookup.reinit(cache,std::vector<Point<dim>> {probe});
        const auto phase=this->introspection().compositional_index_for_name("phase_field");
        const auto value=VectorTools::point_values<1>(lookup,this->get_dof_handler(),fields,VectorTools::EvaluationFlags::avg,
                                                      this->introspection().component_indices.compositional_fields[phase]);
        for (unsigned int i=0; i<profile.geometry.labels().size(); ++i)
          {
            const auto p=profile.geometry.labels()[i].position;
            out<<i<<','<<p[0]<<','<<p[1]<<','<<profile.normal_integrals()[i]<<','<<value[0]<<'\n';
          }
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(MidpointReceivers,"midpoint receivers","Measure stage rows, parcel bounds and material curve sampling.")
}
