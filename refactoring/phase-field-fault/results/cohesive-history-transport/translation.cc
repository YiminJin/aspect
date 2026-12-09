/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/strip_material_history.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator_signals.h>
#include <fstream>

namespace aspect::Postprocess
{
  // Manufacture one accepted equilibrium before the first positive-duration
  // attempt. During transport and mechanics this plugin only observes.
  template <int dim>
  class LoadedParcel : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      static void declare_parameters(ParameterHandler &prm)
      {
        prm.enter_subsection("Postprocess");
        prm.enter_subsection("Loaded translating parcel");
        prm.declare_entry("Initial engineering shear","",Patterns::List(Patterns::Double(),0,1),
                          "Optional initial recoverable engineering shear. Empty initializes equilibrium from physical stress.");
        prm.leave_subsection();
        prm.leave_subsection();
      }
      void parse_parameters(ParameterHandler &prm) override
      {
        prm.enter_subsection("Postprocess");
        prm.enter_subsection("Loaded translating parcel");
        if (!prm.get("Initial engineering shear").empty())
          initial_shear=prm.get_double("Initial engineering shear");
        prm.leave_subsection();
        prm.leave_subsection();
      }

      void initialize() override
      {
        if constexpr (dim == 2)
          {
            this->get_signals().post_accept_timestep.connect([this](LinearAlgebra::BlockVector &solution)
            {
              if (this->get_timestep_number() != 0)
                return;
              const auto &m = dynamic_cast<const MaterialModel::PhaseFieldFault<dim> &>(this->get_material_model()).strip_history();
              auto &initial = const_cast<GrowingFault::History &>(m.history());
              const auto &intro = this->introspection();
              const auto phase = FEValuesExtractors::Scalar(intro.component_indices.compositional_fields[m.phase_field()]);
              const auto &system = this->get_fe();
              LinearAlgebra::Vector velocity(intro.index_sets.system_partitioning[0],this->get_mpi_communicator());
              std::vector<types::global_dof_index> indices(system.n_dofs_per_cell());
              for (const auto &cell : this->get_dof_handler().active_cell_iterators())
                if (cell->is_locally_owned())
                  {
                    cell->get_dof_indices(indices);
                    for (unsigned int i=0; i<indices.size(); ++i)
                      if (system.system_to_component_index(i).first == intro.component_indices.velocities[0] &&
                          velocity.locally_owned_elements().is_element(indices[i]))
                        velocity[indices[i]] = 6.;
                    const auto &rule = m.sections().cells.at(cell->id()).quadrature;
                    FEValues<dim> fe(this->get_mapping(),system,rule,update_values|update_quadrature_points);
                    fe.reinit(cell);
                    std::vector<double> values(rule.size());
                    fe[phase].get_function_values(solution,values);
                    auto &history = initial.cells.at(cell->id());
                    for (unsigned int q=0; q<rule.size(); ++q)
                      {
                        const double a = initial_shear ? *initial_shear :
                                         PhaseField::excess_compliance(GrowingFault::physical_phase(values[q]),m.maxwell().m)
                                         *history[q].stress[0][1]/m.maxwell().G;
                        history[q].cohesive_strain = a*m.sections().shear(0.);
                        // A known pre-existing accumulated shear marks the parcel.
                        history[q].absolute_shear = fe.quadrature_point(q)[0];
                      }
                  }
              for (unsigned int k=0; k<initial.sections.size(); ++k)
                {
                  initial.sections[k].formed = true;
                }
              velocity.compress(VectorOperation::insert);
              solution.block(0) = velocity;
            });
            this->get_signals().post_advection_solver.connect([this](const SimulatorAccess<dim> &, const bool temperature,
                                                                     const unsigned int field, const SolverControl &)
            {
              if (!this->get_timestep_number() || temperature || this->introspection().name_for_compositional_index(field)!="stress_xx")
                return;
              const auto &m = dynamic_cast<const MaterialModel::PhaseFieldFault<dim> &>(this->get_material_model()).strip_history();
              const auto rank = Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
              std::ofstream file(this->get_output_directory()+"parcel-"+std::to_string(rank)+".csv");
              file << std::setprecision(17) << "x,y,weight,phi,a,Axx,Ayy,incoming_marker,strip\n";
              for (const auto &cell : this->get_dof_handler().active_cell_iterators())
                if (cell->is_locally_owned())
                  {
                    const auto &cut = m.sections().cells.at(cell->id());
                    FEValues<dim> fe(this->get_mapping(),this->get_fe(),cut.quadrature,update_values|update_JxW_values|update_quadrature_points);
                    fe.reinit(cell);
                    for (unsigned int q=0; q<cut.quadrature.size(); ++q)
                      {
                        const auto &incoming = m.transported_parent(cell->id())[q];
                        const auto &A = incoming.cohesive_strain;
                        file << fe.quadrature_point(q)[0] << ',' << fe.quadrature_point(q)[1] << ',' << fe.JxW(q)
                             << ',' << incoming.phase << ',' << 2.*A[0][1] << ',' << A[0][0] << ',' << A[1][1]
                             << ',' << incoming.absolute_shear << ',' << cut.section[q] << '\n';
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
      std::optional<double> initial_shear;
  };

  ASPECT_REGISTER_POSTPROCESSOR(LoadedParcel,"loaded translating parcel","Manufacture a marked parcel at constant cohesive traction.")
}
