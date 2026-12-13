/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/simulator/solver/fault_stokes_coupling.h>
#include <aspect/simulator_signals.h>
#include <deal.II/lac/solver_control.h>
#include <fstream>
#include <iomanip>

namespace aspect::MaterialModel
{
  template <int dim>
  class MatureAgePatch : public PhaseFieldFault<dim>
  {
    public:
      static void declare_parameters(ParameterHandler &) {}

      void initialize() override
      {
        PhaseFieldFault<dim>::initialize();
        this->get_signals().post_accept_timestep.connect([this](const LinearAlgebra::BlockVector &)
        {
          if (Utilities::MPI::this_mpi_process(this->get_mpi_communicator()) != 0)
            return;
          const auto step = this->get_timestep_number();
          std::ofstream file(this->get_output_directory()+"age-patch.csv",std::ios::app);
          if (step == 0)
            file << "step,end_s,dt_s,vertex,stage_shear_Pa,stage_rate_m_s,endpoint_age_s,slip_m\n";
          file << std::setprecision(17);
          for (unsigned int i=0; i<this->labels().size(); ++i)
            file << step << ',' << this->get_time() << ',' << this->get_timestep() << ',' << i << ','
                 << this->section_tractions()[2].at(i) << ',' << this->labels()[i].rate << ','
                 << this->label_ages().at(i) << ',' << this->labels()[i].slip << '\n';
          AssertThrow(file,ExcIO());
        });
        this->get_signals().post_advection_solver.connect(
          [this](const SimulatorAccess<dim> &,const bool temperature,const unsigned int field,const SolverControl &)
        {
          if constexpr (dim == 2)
            if (!temperature && this->coupled_newton_operator() != nullptr && this->get_timestep_number() == 2 &&
                field == this->introspection().compositional_index_for_name("stress_xy"))
              check_tangent();
        });
      }

    private:
      void check_tangent()
      {
        auto &coupling = *this->coupled_newton_operator();
        const auto &fields = this->get_current_linearization_point();
        auto rates = coupling.initial_rates();
        // Unequal rates exercise both columns of the age derivative at a common foot.
        for (unsigned int i=0; i<rates.size(); ++i)
          rates[i] *= 0.7+0.32*i;
        const auto section = coupling.linearize_section_balance(fields,rates);
        const bool root = Utilities::MPI::this_mpi_process(this->get_mpi_communicator()) == 0;
        std::ofstream out;
        if (root)
          {
            out.open(this->get_output_directory()+"age-tangent.csv");
            out << "column,row,epsilon,analytic_Pa_m,centered_Pa_m,inverse_error_m_s\n" << std::setprecision(17);
          }
        const std::array<double,3> perturbations = {{1.e-3,1.e-4,1.e-5}};
        for (unsigned int j=0; j<rates.size(); ++j)
          {
            std::vector<double> direction(rates.size());
            direction[j] = rates[j];
            const auto action = section.balance.rate_tangent(direction);
            const auto recovered = section.solve_rates(action);
            for (const double eps : perturbations)
              {
                auto plus=rates, minus=rates;
                plus[j]+=eps*direction[j];
                minus[j]-=eps*direction[j];
                const auto high=coupling.linearize_section_balance(fields,plus);
                const auto low=coupling.linearize_section_balance(fields,minus);
                for (unsigned int i=0; i<rates.size(); ++i)
                  if (root)
                    out << j << ',' << i << ',' << eps << ',' << action[i] << ','
                        << (low.balance.residual[i]-high.balance.residual[i])/(2.*eps) << ',' << recovered[i]-direction[i] << '\n';
              }
          }
      }
  };

  ASPECT_REGISTER_MATERIAL_MODEL(MatureAgePatch,"mature age patch",
                                 "Observe accepted mature vertex histories and the fixed-parent section tangent.")
}
