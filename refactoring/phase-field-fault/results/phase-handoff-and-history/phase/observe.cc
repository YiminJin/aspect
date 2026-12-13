/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/simulator_signals.h>
#include <aspect/time_stepping/interface.h>
#include <fstream>

namespace aspect::MaterialModel
{
  // Observe the actual Picard and acceptance arguments and the recovered
  // stress before the outgoing transport can change its cell moments.
  template <int dim>
  class PhaseHandoff : public PhaseFieldFault<dim>
  {
    public:
      void initialize() override
      {
        PhaseFieldFault<dim>::initialize();
        if constexpr (dim == 2)
          {
            this->get_signals().check_stokes_picard_convergence.connect(
              [this](const LinearAlgebra::BlockVector &fields, bool &converged)
            {
              if (converged && this->get_timestep_number() > 0)
                observe("returned", fields, nullptr);
            });
            this->coupling->post_stress_recovery.connect([this](const Transport::CellStress &stress)
            {
              observe("recovered", this->get_solution(), &stress);
            });
            this->get_signals().post_accept_timestep.connect([this](const LinearAlgebra::BlockVector &fields)
            {
              observe("accepted", fields, nullptr);
            });
          }
      }

    private:
      void observe(const std::string                &event,
                   const LinearAlgebra::BlockVector &fields,
                   const Transport::CellStress      *stress) const
      {
        const auto &intro = this->introspection();
        const auto phase = intro.compositional_index_for_name("phase_field");
        const auto xy = intro.compositional_index_for_name("stress_xy");
        const auto &dg = this->get_fe().base_element(intro.base_elements.compositional_fields[xy]);
        const auto &profile = this->mechanical_phase_profile();
        const auto &trace = profile.geometry.labels();
        const auto rates = this->timestep_rates();
        const auto rank = Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
        std::ofstream out(this->get_output_directory()+"phase-"+std::to_string(rank)+".txt",std::ios::app);
        out << std::setprecision(17);
        const QGauss<dim> rule(3);
        FEValues<dim> fe(this->get_mapping(),this->get_fe(),rule,update_values | update_gradients | update_quadrature_points);
        std::vector<double> damage(rule.size()), parent(rule.size());
        std::vector<Tensor<1,dim>> velocity(rule.size());
        std::vector<Tensor<2,dim>> gradient(rule.size());
        for (const auto &cell : this->get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              fe.reinit(cell);
              fe[intro.extractors.compositional_fields[phase]].get_function_values(fields,damage);
              fe[intro.extractors.compositional_fields[phase]].get_function_values(this->get_old_solution(),parent);
              fe[intro.extractors.velocities].get_function_values(fields,velocity);
              fe[intro.extractors.velocities].get_function_gradients(fields,gradient);
              for (unsigned int q=0; q<rule.size(); ++q)
                {
                  const auto &x = fe.quadrature_point(q);
                  double shear = 0.;
                  if (stress)
                    for (unsigned int i=0; i<dg.n_dofs_per_cell(); ++i)
                      shear += dg.shape_value(i,rule.point(q))*stress->at(cell->id())[i][0][1];
                  out << event << ' ' << this->get_timestep_number() << ' ' << this->get_timestep()
                      << ' ' << x << ' ' << damage[q] << ' ' << parent[q] << ' ' << velocity[q]
                      << ' ' << gradient[q][0][1]+gradient[q][1][0] << ' ' << shear
                      << ' ' << profile.sample(x,damage[q]).chi;
                  for (unsigned int i=0; i<trace.size(); ++i)
                    out << ' ' << trace[i].position << ' ' << profile.normal_integrals()[i]
                        << ' ' << this->labels()[i].position << ' ' << this->label_memory()[i]
                        << ' ' << this->labels()[i].slip << ' ' << this->label_ages()[i]
                        << ' ' << this->labels()[i].rate << ' ' << (rates.completed.empty() ? 0. : rates.completed[i]);
                  out << '\n';
                }
            }
      }
  };

  ASPECT_REGISTER_MATERIAL_MODEL(PhaseHandoff,"phase handoff","Observe a mature interior Picard step.")
}

namespace aspect::TimeStepping
{
  template <int dim>
  class ShorterRetry : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      double execute() override
      {
        return .08;
      }

      std::pair<Reaction,double> determine_reaction(const TimeStepInfo &) override
      {
        if (this->get_timestep_number()==1 && this->get_timestep()>.06)
          return {Reaction::repeat_step,.04};
        return {Reaction::advance,std::numeric_limits<double>::max()};
      }
  };

  ASPECT_REGISTER_TIME_STEPPING_MODEL(ShorterRetry,"shorter phase retry","Veto the first completed 80 ms step.")
}
