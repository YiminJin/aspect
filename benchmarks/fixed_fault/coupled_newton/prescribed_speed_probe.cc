/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */

#include <aspect/simulator/solver/fault_stokes_coupling.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/simulator/assemblers/fault_stress.h>
#include <aspect/simulator_signals.h>
#include <fstream>
#include <iomanip>

namespace aspect::MaterialModel
{
  namespace
  {
    // The test's vertical trace lies in a unit square with constant phase.
    // In the zero-stress initial state chi=1/m and tau_xy=kappa*V/(1 m).
    // Hence the actual offset received by the ordinary Stokes RHS gives the
    // Q1 slip speed directly. The 4x4 grid resolves every station knot.
    template <int dim>
    class SampleInitialSlipLoad : public Assemblers::FaultStressLoad<dim>
    {
      public:
        void execute(internal::Assembly::Scratch::ScratchBase<dim> &scratch_base,
                     internal::Assembly::CopyData::CopyDataBase<dim> &data) const override
        {
          Assemblers::FaultStressLoad<dim>::execute(scratch_base,data);
          if (this->get_timestep_number() != 0)
            return;
          const auto &scratch = dynamic_cast<const internal::Assembly::Scratch::StokesSystem<dim>&>(scratch_base);
          const auto &fe = scratch.finite_element_values;
          const auto &out = scratch.material_model_outputs;
          const auto offset = out.template get_additional_output_object<FaultStressOffset<dim>>();
          const auto rank = Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
          std::ofstream file(this->get_output_directory()+"first-load-"+std::to_string(rank)+".csv",std::ios::app);
          file << std::setprecision(17);
          for (unsigned int q=0; q<fe.n_quadrature_points; ++q)
            file << scratch.cell->id() << ',' << q << ',' << fe.quadrature_point(q)[1] << ','
                 << offset->stress[q][0][1]/out.viscosities[q] << '\n';
          file.close();
          AssertThrow(file,ExcIO());
        }
    };
  }

  template <int dim>
  class PrescribedSpeedProbe : public PhaseFieldFault<dim>
  {
    public:
      static void declare_parameters(ParameterHandler &) {}

      void initialize() override
      {
        PhaseFieldFault<dim>::initialize();
        this->get_signals().post_nonlinear_solver.connect([this](const SolverControl &control)
        {
          if (control.last_check()==SolverControl::success)
            record_returned_balance();
        });

        // Only the vertical mixed fixture has the unit-width predictor.
        if (!this->prescribed_slip_speeds().at(2) || this->labels().front().position[1]!=0.)
          return;
        this->get_signals().set_assemblers.connect([](const SimulatorAccess<dim> &, Assemblers::Manager<dim> &manager)
        {
          for (auto &assembler : manager.stokes_system)
            if (dynamic_cast<Assemblers::FaultStressLoad<dim> *>(assembler.get()))
              {
                assembler = std::make_unique<SampleInitialSlipLoad<dim>>();
                return;
              }
          AssertThrow(false,ExcMessage("Missing Stokes slip load."));
        });
        this->get_signals().post_advection_solver.connect(
          [this](const SimulatorAccess<dim> &, const bool thermal, const unsigned int c, const SolverControl &)
        {
          if (this->get_timestep_number()==0 && !thermal && c==this->introspection().compositional_index_for_name("stress_xy"))
            check_rate_correction();
        });
      }

    private:
      void check_rate_correction() const
      {
        const auto &field = this->get_old_solution();
        const auto rates = this->coupling->initial_rates();
        const auto system = this->coupling->linearize_section_balance(field,rates);
        const std::vector<double> direction = {0.,.001,0.,0.,0.};
        constexpr double h = 1.e-4;
        auto plus = rates, minus = rates;
        plus[1] += h*direction[1];
        minus[1] -= h*direction[1];
        const auto positive = this->coupling->linearize_section_balance(field,plus).balance.residual;
        const auto negative = this->coupling->linearize_section_balance(field,minus).balance.residual;
        std::vector<double> difference(rates.size());
        for (unsigned int j=0; j<rates.size(); ++j)
          difference[j] = -(positive[j]-negative[j])/(2*h);
        const auto tangent = system.balance.rate_tangent(direction);
        // Apply arbitrary forcing to the deep rows. Inverting this tangent
        // must recover the free perturbation and exactly zero deep increments.
        auto rhs = difference;
        for (unsigned int j=2; j<rates.size(); ++j)
          rhs[j] += 1.;
        const auto correction = system.solve_rates(rhs);
        const auto comm = this->get_mpi_communicator();
        const auto points = this->coupling->sample_bulk(field);
        double shared = 0.;
        for (const auto &p : points)
          if (p.transfer.foot.first_vertex==1)
            {
              const double n = 1.-p.transfer.foot.xi;
              const double speed = n*rates[1]+(1.-n)*rates[2];
              // Frozen age 10 s, pressure 5 Pa, and the fixture's RSF
              // constants. Include only the last free shape on the shared
              // element to quantify the term lost by removing that element.
              const double scale = .002*std::exp(-(.6+.015*std::log(10.*.001/.008))/.025);
              const double slope = 5.*.025/std::hypot(speed,scale)+1.;
              shared += p.volume*p.transfer.chi*n*n*direction[1]*(p.stiffness*p.transfer.chi+slope);
            }
        shared = Utilities::MPI::sum(shared,comm);
        const auto count = Utilities::MPI::min(static_cast<unsigned int>(points.size()),comm);
        if (Utilities::MPI::this_mpi_process(comm)==0)
          {
            std::ofstream file(this->get_output_directory()+"rate-correction.csv");
            file << "id,target_direction,recovered,Kd,negative_difference,shared_last_free,min_points_per_rank\n"
                 << std::setprecision(17);
            for (unsigned int j=0; j<rates.size(); ++j)
              file << j << ',' << direction[j] << ',' << correction[j] << ',' << tangent[j] << ','
                   << difference[j] << ',' << shared << ',' << count << '\n';
            file.close();
            AssertThrow(file,ExcIO());
          }
      }

      void record_returned_balance() const
      {
        const auto *rates = this->coupling->converged_rates();
        AssertThrow(rates!=nullptr,ExcMessage("Missing completed fault rates."));
        const auto &field = this->get_solution();
        const auto rank = Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
        const auto step = std::to_string(this->get_timestep_number());

        // Export the unintegrated section data for an independent Q1 sum.
        // This signal precedes publication, so label_ages still holds the parent.
        std::ofstream samples(this->get_output_directory()+"section-"+step+"-"+std::to_string(rank)+".csv");
        samples << "left,xi,volume,chi,drive,stiffness,reference,compression\n" << std::setprecision(17);
        for (const auto &p : this->coupling->sample_bulk(field))
          samples << p.transfer.foot.first_vertex << ',' << p.transfer.foot.xi << ',' << p.volume << ','
                  << p.transfer.chi << ',' << p.driving_shear << ',' << p.stiffness << ','
                  << p.transfer.reference_speed << ',' << p.compression << '\n';
        samples.close();
        AssertThrow(samples,ExcIO());

        const auto system = this->coupling->linearize_section_balance(field,*rates);
        if (rank==0)
          {
            std::ofstream file(this->get_output_directory()+"returned-"+step+".csv");
            file << "id,parent_age_s,balance_Pa_m,scale_Pa_m\n" << std::setprecision(17);
            for (unsigned int j=0; j<rates->size(); ++j)
              file << j << ',' << this->label_ages()[j] << ',' << system.balance.residual[j] << ',' << system.balance.scale[j] << '\n';
            file.close();
            AssertThrow(file,ExcIO());
          }

        if (this->get_timestep()==0. || !this->prescribed_slip_speeds().at(2))
          return;
        // K = -dR/dV. Keep the bulk iterate and accepted ages fixed. Vary
        // the two free rates separately, including the shared-element reaction.
        std::ofstream file;
        if (rank==0)
          {
            file.open(this->get_output_directory()+"tangent-"+step+".csv");
            file << "row,column,tangent,centered\n" << std::setprecision(17);
          }
        for (unsigned int column=0; column<2; ++column)
          {
            std::vector<double> direction(rates->size());
            direction[column] = 1.;
            const auto action = system.balance.rate_tangent(direction);
            constexpr double h = 1.e-6;
            auto plus = *rates, minus = *rates;
            plus[column] += h;
            minus[column] -= h;
            const auto positive = this->coupling->linearize_section_balance(field,plus).balance.residual;
            const auto negative = this->coupling->linearize_section_balance(field,minus).balance.residual;
            if (rank==0)
              for (unsigned int row=0; row<rates->size(); ++row)
                file << row << ',' << column << ',' << action[row] << ',' << (negative[row]-positive[row])/(2*h) << '\n';
          }
        if (rank==0)
          {
            file.close();
            AssertThrow(file,ExcIO());
          }
      }
  };

  ASPECT_REGISTER_MATERIAL_MODEL(PrescribedSpeedProbe,"prescribed speed probe",
                                 "Observe a mixed section's Stokes slip load, constrained tangent and returned balance.")
}
