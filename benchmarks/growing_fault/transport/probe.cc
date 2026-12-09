/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/simulator_signals.h>
#include <deal.II/fe/fe_values.h>
#include <fstream>

namespace aspect::Postprocess
{
  namespace
  {
    // The two inlet experiments prescribe the initial rock velocity, before
    // the first positive-duration field stage. Leave all compositions intact.
    template <int dim, typename Profile>
    void set_initial_horizontal_velocity(const SimulatorAccess<dim>     &sim,
                                         LinearAlgebra::BlockVector     &solution,
                                         const Profile                  &horizontal_speed)
    {
      if (sim.get_timestep_number() != 0)
        return;
      const auto &intro = sim.introspection();
      const auto &system = sim.get_fe();
      const auto x_component = intro.component_indices.velocities[0];
      const auto &base = system.base_element(system.component_to_base_index(x_component).first);
      LinearAlgebra::Vector velocity(intro.index_sets.system_partitioning[0],sim.get_mpi_communicator());
      std::vector<types::global_dof_index> ids(system.n_dofs_per_cell());
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(ids);
            for (unsigned int i=0; i<ids.size(); ++i)
              {
                const auto [component,j] = system.system_to_component_index(i);
                if (component == x_component && velocity.locally_owned_elements().is_element(ids[i]))
                  velocity[ids[i]] = horizontal_speed(sim.get_mapping().transform_unit_to_real_cell(cell,base.unit_support_point(j)));
              }
          }
      velocity.compress(VectorOperation::insert);
      solution.block(0) = velocity;
    }
  }

  template <int dim>
  class ParcelProbe : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        if constexpr (dim == 2)
          {
            // A uniform physical velocity is an initial condition for the
            // transport experiment. Keep both native and FE prestress intact.
            this->get_signals().post_accept_timestep.connect([this](LinearAlgebra::BlockVector &solution)
            {
              set_initial_horizontal_velocity(*this,solution,[](const Point<dim> &)
              {
                return 6.;
              });
            });
            this->get_signals().post_advection_solver.connect(
              [this](const SimulatorAccess<dim> &sim, const bool temperature,
                     const unsigned int field, const SolverControl &)
            {
              if (sim.get_timestep_number() != 1 || temperature ||
                  sim.introspection().name_for_compositional_index(field) != "stress_xx")
                return;
              // This signal is between DG advancement and the first mechanical solve.
              // The spatial stage cannot generate slip or dissipate frictional work.
              const auto &material = dynamic_cast<const MaterialModel::PhaseFieldFault<dim> &>
                                     (sim.get_material_model()).strip_history();
              unsigned int changed = material.has_accepted_balance() || material.staged_sections();
              for (const auto &section : material.history().sections)
                changed |= section.slip != 0. || section.rate != 0.;
              for (const auto &cell : material.history().cells)
                for (const auto &point : cell.second)
                  changed |= point.signed_shear != 0. || point.absolute_shear != 0.;
              AssertThrow(!Utilities::MPI::max(changed,sim.get_mpi_communicator()),
                          ExcMessage("Pure DG transport altered mechanical history."));
            });
            this->get_signals().post_nonlinear_solver.connect([this](const SolverControl &)
            {
              if (this->get_timestep_number() > 0)
                measure_returned_rows();
            });
          }
      }
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {};
      }

    private:
      void measure_returned_rows()
      {
        if constexpr (dim == 2)
          {
            const auto &sim = *this;
            const auto &material = dynamic_cast<const MaterialModel::PhaseFieldFault<dim> &>(sim.get_material_model()).strip_history();
            const auto &solution = sim.get_solution();
            GrowingFault::FaultStageSystem op(sim,material,solution);
            op.freeze_direction_neighborhood();
            const auto &sections = *material.staged_sections();
            for (unsigned int k=0; k<sections.size(); ++k)
              op.angles[k] = sections[k].angle;

            // Invert publication to read the actual converged midpoint. Pressure
            // is in units of G, displacement is the returned rock velocity times h.
            auto stage = op.initial;
            for (const auto i : op.owned)
              {
                if (i < op.nv)
                  stage[i] = op.h*solution.block(0)[i];
                else if (i < op.phase_begin)
                  stage[i] = solution.block(1)[i-op.nv]/op.G;
                else
                  stage[i] = .5*(solution.block(op.phase_block)[i-op.phase_begin]+op.lower[i]);
              }
            stage.update_ghost_values();
            const auto rows = op.assemble_stage(stage, GrowingFault::FaultStageSystem::EvaluationMode::residual);

            // Right slab only: grad(v)_yx=1, div(v)=0. Undo normalization of
            // momentum rows by G and retain prescribed rows before elimination.
            const auto &system = sim.get_fe();
            const auto &intro = sim.introspection();
            std::map<types::global_dof_index,double> test;
            std::vector<types::global_dof_index> ids(system.n_dofs_per_cell());
            const auto rank = Utilities::MPI::this_mpi_process(op.comm);
            const auto tag = Utilities::int_to_string(sim.get_timestep_number(),4);
            std::ofstream out(sim.get_output_directory()+"parcel-"+tag+"-r"+std::to_string(rank)+".csv");
            out << "cell,q,ux,vx,uy,vy,u,v\n" << std::setprecision(17);
            for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
              if (cell->is_locally_owned())
                {
                  const auto &rule = material.sections().cells.at(cell->id()).quadrature;
                  FEValues<dim> values(sim.get_mapping(),system,rule,update_gradients | update_values);
                  values.reinit(cell);
                  std::vector<Tensor<2,dim>> gradients(rule.size());
                  values[intro.extractors.velocities].get_function_gradients(solution,gradients);
                  std::vector<Tensor<1,dim>> velocity(rule.size());
                  values[intro.extractors.velocities].get_function_values(solution,velocity);
                  for (unsigned int q=0; q<rule.size(); ++q)
                    out << cell->id() << ',' << q << ',' << gradients[q][0][0] << ',' << gradients[q][1][0]
                        << ',' << gradients[q][0][1] << ',' << gradients[q][1][1] << ',' << velocity[q][0] << ',' << velocity[q][1] << '\n';
                  cell->get_dof_indices(ids);
                  for (unsigned int i=0; i<ids.size(); ++i)
                    {
                      const auto [c,j] = system.system_to_component_index(i);
                      if (c == intro.component_indices.velocities[1] && op.owned.is_element(ids[i]))
                        {
                          const auto &base = system.base_element(system.component_to_base_index(c).first);
                          const auto pt = sim.get_mapping().transform_unit_to_real_cell(cell,base.unit_support_point(j));
                          test[ids[i]] = std::max(0., pt[0]-1.);
                        }
                    }
                }
            double work = 0.;
            for (const auto &[index,value] : test)
              work += op.G*rows.residual[index]*value;
            work = Utilities::MPI::sum(work,op.comm);
            if (rank == 0)
              std::ofstream(sim.get_output_directory()+"parcel-work-"+tag+".txt") << std::setprecision(17) << work << '\n';
          }
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(ParcelProbe,"parcel probe","Sample the returned growing momentum rows on the receiving slab.")

  /** Supply the accepted rock velocity for the first transport, with opposite
   * flow directions on the two halves of each vertical wall. Observe accepted
   * stress and velocity gradients at the quadrature points of each formulation. */
  template <int dim>
  class MixedWallSamples : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        this->get_signals().post_accept_timestep.connect([this](LinearAlgebra::BlockVector &solution)
        {
          set_initial_horizontal_velocity(*this,solution,[](const Point<dim> &point)
          {
            return (24.+3.*(point[1]-.5))*(.5-point[1]);
          });
        });
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim == 2)
          write_samples();
        return {};
      }

    private:
      void write_samples()
      {
        const auto &fault = dynamic_cast<const MaterialModel::PhaseFieldFault<dim> &>(this->get_material_model());
        const auto &intro = this->introspection();
        const auto rank = Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
        const auto step = Utilities::int_to_string(this->get_timestep_number(),4);
        std::ofstream out(this->get_output_directory()+"mixed-wall-"+step+"-r"+std::to_string(rank)+".csv");
        out << "cell,q,x,y,weight,ux,uy,vx,vy,xx,yy,xy,u,v\n" << std::setprecision(17);
        const QGauss<dim> mature_rule(8);
        for (const auto &cell : this->get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              const Quadrature<dim> *rule_ptr = &mature_rule;
              if constexpr (dim == 2)
                if (fault.uses_coupled_phase_mechanics())
                  rule_ptr = &fault.strip_history().sections().cells.at(cell->id()).quadrature;
              const auto &rule = *rule_ptr;
              FEValues<dim> fe(this->get_mapping(),this->get_fe(),rule,
                               update_values|update_gradients|update_quadrature_points|update_JxW_values);
              fe.reinit(cell);
              std::vector<Tensor<1,dim>> velocity(rule.size());
              std::vector<Tensor<2,dim>> gradient(rule.size());
              fe[intro.extractors.velocities].get_function_values(this->get_solution(),velocity);
              fe[intro.extractors.velocities].get_function_gradients(this->get_solution(),gradient);
              std::array<std::vector<double>,3> fields;
              const std::array<std::string,3> names = {{"stress_xx","stress_yy","stress_xy"}};
              for (unsigned int c=0; c<names.size(); ++c)
                {
                  fields[c].resize(rule.size());
                  fe[intro.extractors.compositional_fields[intro.compositional_index_for_name(names[c])]]
                  .get_function_values(this->get_solution(),fields[c]);
                }
              for (unsigned int q=0; q<rule.size(); ++q)
                {
                  const auto &x = fe.quadrature_point(q);
                  const auto &g = gradient[q];
                  out << cell->id() << ',' << q << ',' << x[0] << ',' << x[1] << ',' << fe.JxW(q)
                      << ',' << g[0][0] << ',' << g[0][1] << ',' << g[1][0] << ',' << g[1][1];
                  for (const auto &f : fields)
                    out << ',' << f[q];
                  out << ',' << velocity[q][0] << ',' << velocity[q][1] << '\n';
                }
            }
      }
  };

  ASPECT_REGISTER_POSTPROCESSOR(MixedWallSamples,"mixed wall samples","Record accepted fields on the simultaneous inlet and outlet fixture.")
}
