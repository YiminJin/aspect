/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator/solver/midpoint_krylov.h>
#include <aspect/simulator_signals.h>

namespace aspect::Postprocess
{
  namespace
  {
    using System = GrowingFault::MidpointSystem;
    using Index = System::Index;

    // Small-grid oracle only. Gather the entries of the explicitly bordered
    // direct system. Substitute the last rows (strip force increments) into
    // the bulk rows by ordinary scalar multiplication in global index order.
    struct BorderedReference
    {
      BorderedReference(const System &system, const System::Matrix &entries)
        : system(system)
      {
        for (const auto &part : Utilities::MPI::all_gather(system.comm,entries))
          for (const auto &[indices, value] : part)
            matrix[indices] += value;
      }

      std::vector<double> apply(const System::StageVector &direction,
                                std::vector<double>       *strip_force = nullptr) const
      {
        std::vector<double> extended(system.n+system.angles.size());
        for (const auto i : system.owned)
          extended[i] = direction[i];
        Utilities::MPI::sum(extended,system.comm,extended);
        for (const auto &[indices, a] : matrix)
          if (indices.first >= system.n)
            extended[indices.first] -= a * extended[indices.second];
        if (strip_force)
          strip_force->assign(extended.begin()+system.n,extended.end());
        std::vector<double> result(system.n);
        for (const auto &[indices, a] : matrix)
          if (indices.first < system.n)
            result[indices.first] += a * extended[indices.second];
        return result;
      }

      const System &system;
      System::Matrix matrix;
    };

    void check_correction(const SimulatorAccess<2> &sim)
    {
      const auto &material = dynamic_cast<const MaterialModel::PhaseFieldFault<2> &>(sim.get_material_model()).strip_history();
      System system(sim,material,sim.get_solution());
      system.freeze_direction_neighborhood();
      AssertThrow(system.n < 2500, ExcMessage("The bordered correction oracle is for a small specimen."));
      const auto rank = Utilities::MPI::this_mpi_process(system.comm);
      const auto ranks = Utilities::MPI::n_mpi_processes(system.comm);
      auto x = system.initial;
      auto expected = system.stage_vector();
      auto direction = system.stage_vector();
      // The first phase row will leave its lower bound and the next will hit
      // its upper bound. Other phase rows start and finish strictly interior.
      const Index released = system.phase_begin, blocked = released + 1;
      for (const auto i : system.owned)
        {
          if (system.fixed.count(i))
            continue;
          if (i < system.phase_begin)
            expected[i] = 2.e-5 * std::sin(i+.3);
          else
            {
              const double width = system.upper[i] - system.lower[i];
              AssertThrow(width > .1, ExcMessage("Correction oracle needs nondegenerate phase intervals."));
              x[i] = i == released ? system.lower[i] : system.lower[i] + .5*width;
              expected[i] = i == blocked ? system.upper[i]-x[i] :
                            i == released ? .05*width : .001*std::cos(i+.5);
              // Only rank zero perturbs phase. Away from its cell supports,
              // a receiving mechanical row can respond only through a strip.
              if (rank == 0 && i != released)
                direction[i] = .01 * std::cos(i+.7);
            }
        }
      x.update_ghost_values();
      expected.update_ghost_values();
      direction.update_ghost_values();

      auto evaluation = system.assemble_stage(x,true,false);
      for (const bool positive_search :
      {
        false,true
      })
      {
        if (positive_search)
          system.use_phase_search_metric(evaluation);
        const BorderedReference direct(system,evaluation.jacobian);
        std::vector<double> strip_force;
        const auto reference = direct.apply(direction,&strip_force);
        const GrowingFault::MidpointKrylov krylov(system,evaluation);
        const auto action = krylov.apply(direction);
        double action_error = 0., remote_action = 0.;
        Index remote_row = system.n;
        // For the centered difference use the physical residual. The modified
        // search matrix deliberately has a different phase row derivative.
        constexpr double epsilon = 1.e-4;
        System::Evaluation plus, minus;
        if (!positive_search)
          {
            auto xp=x, xm=x;
            for (const auto i : system.owned)
              {
                xp[i] += epsilon*direction[i];
                xm[i] -= epsilon*direction[i];
              }
            xp.update_ghost_values();
            xm.update_ghost_values();
            plus = system.assemble_stage(xp,false,false);
            minus = system.assemble_stage(xm,false,false);
          }
        double fd_error=0., fd_scale=0., remote_fd_error=0.;
        unsigned int invalid=0;
        // Exclude rows with direct bulk sensitivity to rank zero's phase.
        // This leaves the off-rank low-rank action, even for shared CG DoFs.
        std::vector<unsigned int> donor_support(system.nv);
        if (rank == 0)
          for (const auto &[id,cell] : system.cells)
            for (const Index i : cell.indices)
              if (i < system.nv)
                donor_support[i]=1;
        Utilities::MPI::max(donor_support,system.comm,donor_support);
        for (const Index i : system.owned)
          {
            invalid |= !std::isfinite(action[i]) || !std::isfinite(reference[i]);
            action_error=std::max(action_error,std::abs(action[i]-reference[i]));
            if (rank != 0 && i < system.nv && !donor_support[i] && !system.fixed.count(i))
              {
                if (std::abs(action[i])>remote_action)
                  {
                    remote_action=std::abs(action[i]);
                    remote_row=i;
                  }
                if (!positive_search)
                  remote_fd_error=std::max(remote_fd_error,std::abs((plus.residual[i]-minus.residual[i])/(2.*epsilon)-action[i]));
              }
            if (!positive_search && !system.fixed.count(i))
              {
                fd_error += std::pow((plus.residual[i]-minus.residual[i])/(2.*epsilon)-action[i],2);
                fd_scale += action[i]*action[i];
              }
          }
        AssertThrow(!Utilities::MPI::max(invalid,system.comm),ExcMessage("Nonfinite tangent action."));
        action_error=Utilities::MPI::max(action_error,system.comm);
        remote_fd_error=Utilities::MPI::max(remote_fd_error,system.comm);
        const double largest_remote=Utilities::MPI::max(remote_action,system.comm);
        remote_row=Utilities::MPI::min(remote_action==largest_remote ? remote_row : system.n,system.comm);
        remote_action=largest_remote;
        if (remote_row<system.n)
          {
            unsigned int strip=0;
            double largest_term=0.;
            for (unsigned int k=0; k<strip_force.size(); ++k)
              if (const auto term=direct.matrix.find({remote_row,system.n+k}); term!=direct.matrix.end())
                if (const double magnitude=std::abs(term->second*strip_force[k]); magnitude>largest_term)
                  {
                    largest_term=magnitude;
                    strip=k;
                  }
            sim.get_pcout() << "   Receiving displacement row " << remote_row << ", largest strip contribution "
                            << strip << ", magnitude " << largest_term << std::endl;
          }
        const double relative_fd = positive_search ? 0. :
                                   std::sqrt(Utilities::MPI::sum(fd_error,system.comm)/Utilities::MPI::sum(fd_scale,system.comm));
        AssertThrow(action_error < 1.e-10 && std::isfinite(relative_fd) && relative_fd < 2.e-5,
                    ExcMessage("Distributed Jacobian action differs from the bordered reference or centered difference."));
        AssertThrow(ranks == 1 || (remote_action > 1.e-15 && remote_fd_error < 2.e-5*remote_action),
                    ExcMessage("Off-owner mechanical response to phase differs from the residual difference."));

        // Prescribe a negative upper-bound multiplier, normalization by the
        // phase mass as in the production release test. Thus the requested
        // pair (correction,multiplier) exactly solves this linearized VI.
        const auto residual = direct.apply(expected);
        for (const Index i : system.owned)
          evaluation.residual[i] = -residual[i] - (i==blocked ? .05*system.mass[i] : 0.);
        evaluation.residual.update_ghost_values();
        const auto correction = system.solve_linearized_obstacle(evaluation,x);
        const auto product = direct.apply(correction);
        double free_gradient=0., correction_error=0., infeasibility=0., multiplier=0., release_gap=0.;
        for (const Index i : system.owned)
          {
            correction_error=std::max(correction_error,std::abs(correction[i]-expected[i]));
            const double gradient=evaluation.residual[i]+product[i];
            invalid |= !std::isfinite(gradient) || !std::isfinite(correction[i]);
            if (i==blocked)
              multiplier=gradient/system.mass[i];
            else if (!system.fixed.count(i))
              free_gradient=std::max(free_gradient,std::abs(gradient));
            if (i>=system.phase_begin)
              {
                const double next=x[i]+correction[i];
                infeasibility=std::max({infeasibility,system.lower[i]-next,next-system.upper[i]});
                if (i==released)
                  release_gap=next-system.lower[i];
              }
          }
        AssertThrow(!Utilities::MPI::max(invalid,system.comm),ExcMessage("Nonfinite correction or gradient."));
        free_gradient=Utilities::MPI::max(free_gradient,system.comm);
        correction_error=Utilities::MPI::max(correction_error,system.comm);
        infeasibility=Utilities::MPI::max(infeasibility,system.comm);
        multiplier=Utilities::MPI::sum(multiplier,system.comm);
        release_gap=Utilities::MPI::sum(release_gap,system.comm);
        sim.get_pcout() << "   Correction oracle " << (positive_search ? "positive" : "physical")
                        << std::setprecision(12) << ": action error " << action_error
                        << ", centered relative error " << relative_fd << ", remote action " << remote_action
                        << ", remote difference error " << remote_fd_error
                        << ", correction error " << correction_error << ", free gradient " << free_gradient
                        << ", infeasibility " << infeasibility << ", upper multiplier/mass " << multiplier
                        << ", released lower gap " << release_gap << std::endl;
        AssertThrow(correction_error < 1.e-8 && free_gradient < 1.e-10 && infeasibility < 1.e-12 &&
                    std::abs(multiplier+.05) < 1.e-8 && release_gap > .005,
                    ExcMessage("Manufactured midpoint correction fails its bounded direct reference."));
      }
    }
  }

  template <int dim>
  class MidpointCorrectionCheck : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        if constexpr (dim==2)
          this->get_signals().post_advection_solver.connect([this](const SimulatorAccess<2> &sim, const bool temperature,
                                                            const unsigned int field, const SolverControl &)
          {
            if (!temperature && field == sim.introspection().compositional_index_for_name("stress_xx") &&
                this->get_timestep_number()==1)
              check_correction(sim);
          });
      }
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(MidpointCorrectionCheck,"midpoint correction check",
                                "Check the physical and positive-search midpoint corrections against an explicit bordered oracle.")
}
