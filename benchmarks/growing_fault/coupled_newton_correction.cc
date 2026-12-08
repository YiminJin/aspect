/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/boundary_velocity/interface.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator/solver/fault_stage_krylov.h>
#include <aspect/simulator_signals.h>

namespace aspect::Postprocess
{
  namespace
  {
    using System = GrowingFault::FaultStageSystem;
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

    // Manufacture r from a known d and signed g using the explicit strip
    // borders. No nonlinear admissibility condition is imposed on this solve.
    void check_prescribed_rows(const System                 &system,
                               System::Evaluation           &evaluation,
                               const System::StageVector    &x,
                               const BorderedReference      &reference,
                               const bool                    positive_search)
    {
      const Index upper_row = system.phase_begin + 1;
      const Index lower_row = system.phase_begin + 2;
      const Index crossing_row = system.phase_begin + 3;
      for (const std::string fixture :
      {"provisional", "all-phase-fixed", "zero-load"
      })
      {
        const bool provisional = fixture == "provisional";
        const bool zero_load = fixture == "zero-load";
        std::map<Index, double> prescribed;
        auto expected = system.stage_vector();
        auto expected_reaction = system.stage_vector();
        for (const Index i : system.owned)
          {
            if (system.fixed.count(i))
              {
                // Shift the prescribed displacement (m) on the frozen
                // wall. Keep the prescribed pressure datum (p/G).
                expected[i] = i < system.nv && !zero_load ? 2.e-5 * std::cos(i+.3) : 0.;
                prescribed[i] = expected[i];
              }
            else if (i < system.phase_begin)
              // With all phase rows fixed, the nonzero lift cancels
              // the free RHS exactly in the explicit bordered equations.
              expected[i] = provisional ? 1.e-5 * std::sin(i+.3) : 0.;
            else if (i == upper_row || i == lower_row || !provisional)
              {
                expected[i] = zero_load ? 0. : i == lower_row ? system.lower[i]-x[i] : system.upper[i]-x[i];
                prescribed[i] = expected[i];
                // The provisional upper reaction has the wrong sign.
                expected_reaction[i] = (i == upper_row ? .07 : .03) * system.mass[i];
              }
            else
              expected[i] = i == crossing_row ? system.upper[i]-x[i]+.02 : .001*std::cos(i+.5);
          }
        expected.update_ghost_values();
        const auto applied = reference.apply(expected);
        for (const Index i : system.owned)
          evaluation.residual[i] = expected_reaction[i] - applied[i];
        evaluation.residual.update_ghost_values();

        const auto input = prescribed;
        System::StageVector reaction;
        const auto correction = system.solve_prescribed_rows(evaluation,prescribed,&reaction);
        AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(prescribed == input),system.comm),
                    ExcMessage("The prescribed-row solve changed its input constraints."));
        const auto product = reference.apply(correction);
        double correction_error=0., equality_error=0., free_residual=0., reaction_error=0.;
        Index first_bad = system.n;
        for (const Index i : system.owned)
          {
            const double gradient = evaluation.residual[i]+product[i];
            const double error = std::abs(correction[i]-expected[i]);
            const double equality = input.count(i) ? std::abs(correction[i]-input.at(i)) : 0.;
            const double free_error = input.count(i) ? 0. : std::abs(gradient);
            const double signed_error = std::max(std::abs(reaction[i]-gradient),
                                                 std::abs(reaction[i]-expected_reaction[i]));
            if (!std::isfinite(gradient) || !std::isfinite(correction[i]) || !std::isfinite(reaction[i]) ||
                error >= 1.e-8 || equality >= 1.e-12 || free_error >= 1.e-10 || signed_error >= 1.e-10)
              first_bad = std::min(first_bad,i);
            correction_error = std::max(correction_error,error);
            equality_error = std::max(equality_error,equality);
            free_residual = std::max(free_residual,free_error);
            reaction_error = std::max(reaction_error,signed_error);
          }
        first_bad = Utilities::MPI::min(first_bad,system.comm);
        if (first_bad < system.n)
          {
            if (system.owned.is_element(first_bad))
              std::cerr << std::setprecision(17) << "First failing global row " << first_bad << " (" << fixture
                        << ", " << (positive_search ? "positive" : "physical") << "), "
                        << (input.count(first_bad) ? "prescribed" : "free") << ", expected/observed increment "
                        << expected[first_bad] << "/" << correction[first_bad] << ", r " << evaluation.residual[first_bad]
                        << ", bordered Jd " << product[first_bad] << ", expected/returned reaction "
                        << expected_reaction[first_bad] << "/" << reaction[first_bad] << std::endl;
            AssertThrow(false,ExcMessage("Prescribed midpoint correction fails the explicit bordered equations."));
          }
        correction_error = Utilities::MPI::max(correction_error,system.comm);
        equality_error = Utilities::MPI::max(equality_error,system.comm);
        free_residual = Utilities::MPI::max(free_residual,system.comm);
        reaction_error = Utilities::MPI::max(reaction_error,system.comm);
        system.sim.get_pcout() << "   Prescribed oracle " << (positive_search ? "positive " : "physical ")
                               << fixture << std::setprecision(12) << ": correction error " << correction_error
                               << ", equality error " << equality_error << ", free residual " << free_residual
                               << ", reaction error " << reaction_error << std::endl;
      }
    }

    void check_continuity_projection(const System &system)
    {
      // The seed's imposed walls give the incoming predictor a genuine weak
      // divergence. Measure every Q1 test, including the omitted pressure
      // datum, from the ordinary physical residual assembled at these fields.
      auto stage = system.initial;
      const auto pressure_residual = [&](const System::StageVector &fields)
      {
        return system.assemble_stage(fields, System::EvaluationMode::residual).residual.block(1).l2_norm();
      };
      const double before = pressure_residual(stage);
      system.restore_continuity(stage);
      const double after = pressure_residual(stage);
      unsigned int changed = 0;
      for (const Index i : system.owned)
        if (system.fixed.count(i) || i >= system.phase_begin)
          changed |= stage[i] != system.initial[i];
      AssertThrow(before > 1.e-8 && after <= 1.e-10 * before && !Utilities::MPI::max(changed, system.comm),
                  ExcMessage("Continuity projection failed its weak pressure rows, prescribed values or phase invariance."));
      system.sim.get_pcout() << "   Continuity oracle divergence before " << before << " m^2, after " << after
                             << " m^2, wall/gauge and phase changes 0." << std::endl;
      if (system.distributed)
        {
          // Extend the seed's affine solenoidal wall field into its interior.
          // The roundoff bypass must leave every coefficient exactly as given.
          const auto &sim = system.sim;
          const auto &fe = sim.get_fe();
          const auto &velocity = fe.base_element(sim.introspection().base_elements.velocities);
          const auto &manager = sim.get_boundary_velocity_manager();
          const auto boundary = *manager.get_prescribed_boundary_velocity_indicators().begin();
          const auto wall = manager.stage_time_boundary_velocity(sim.get_time()-system.h);
          std::vector<Index> ids(fe.n_dofs_per_cell());
          for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                cell->get_dof_indices(ids);
                for (unsigned int j = 0; j < ids.size(); ++j)
                  if (ids[j] < system.nv && system.owned.is_element(ids[j]))
                    {
                      const auto &unit = velocity.unit_support_point(fe.system_to_base_index(j).second);
                      const auto position = sim.get_mapping().transform_unit_to_real_cell(cell, unit);
                      const auto v = wall(boundary,position);
                      stage[ids[j]] = system.h * v[fe.system_to_component_index(j).first];
                    }
              }
          stage.update_ghost_values();
          const auto affine = stage;
          system.restore_continuity(stage);
          changed = 0;
          for (const Index i : system.owned)
            changed |= stage[i] != affine[i];
          AssertThrow(!Utilities::MPI::max(changed, system.comm),
                      ExcMessage("Distributed continuity projection changed an affine solenoidal field."));
        }
    }

    // Add a constant manufactured load to the actual nonlinear FE residual.
    // At target the reactions are +0.08 m_i and -0.06 m_i on two prescribed
    // phase rows and zero on all free rows. Re-evaluate the physical stress,
    // strip roots and DG phase residual at every new stage on the same parent.
    void check_combined_newton(const System &system)
    {
      const Index lower_row = system.phase_begin+1, upper_row = system.phase_begin+2;
      const Index first_release = system.phase_begin;
      const Index second_release = first_release+(system.n-system.phase_begin)/2;
      auto target = system.initial;
      auto x = system.initial;
      auto target_reaction = system.stage_vector();
      for (const Index i : system.owned)
        if (i >= system.phase_begin)
          {
            const double lo = system.lower[i], hi = system.upper[i], width = hi-lo;
            if (i == lower_row || i == upper_row)
              {
                target[i] = i == lower_row ? lo : hi;
                target_reaction[i] = (i == lower_row ? .08 : -.06)*system.mass[i];
                x[i] = target[i] + (i == lower_row ? .00005 : -.00005)*width;
              }
            else if ((i-system.phase_begin)%9 == 0)
              {
                target[i] = lo + .00005*width;
                // Start these two independent coefficients inside the interval,
                // with a physical gradient that initially classifies them lower.
                x[i] = target[i] + (i == first_release || i == second_release ? .00015*width : 0.);
              }
            else
              {
                target[i] = lo + .4*width;
                x[i] = target[i];
              }
          }
      x.update_ghost_values();
      target.update_ghost_values();
      const auto target_residual = system.assemble_stage(target, System::EvaluationMode::residual).residual;

      std::set<Index> previous_active;
      unsigned int most_releases = 0;
      double previous_merit = std::numeric_limits<double>::infinity();
      for (unsigned int solves=0; solves<12; ++solves)
        {
          auto current = system.assemble_stage(x, System::EvaluationMode::linearization);
          for (const Index i : system.owned)
            current.residual[i] += target_reaction[i] - target_residual[i];
          current.residual.update_ghost_values();
          const auto prescribed = system.prescribed_newton_increments(x,current.residual);
          std::set<Index> active;
          std::vector<Index> local_lower, local_upper;
          double mechanical_squared=0., projected=0., error=0., reaction_error=0.;
          unsigned int wrong=0, released=0;
          for (const Index i : system.owned)
            {
              const double g = current.residual[i];
              error = std::max(error,std::abs(x[i]-target[i]));
              if (i < system.phase_begin)
                {
                  if (!system.fixed.count(i))
                    mechanical_squared += g*g;
                  continue;
                }

              const double lo = system.lower[i], hi = system.upper[i], s = x[i]-g/system.mass[i];
              const auto row = prescribed.find(i);
              wrong |= !std::isfinite(g) || !std::isfinite(x[i]) || x[i]<lo || x[i]>hi;
              // Independently test both the classification and prescribed
              // increment as coefficients enter and leave the active set.
              wrong |= (row != prescribed.end()) != (s <= lo || s >= hi);
              if (row != prescribed.end())
                {
                  active.insert(i);
                  wrong |= row->second != (s <= lo ? lo-x[i] : hi-x[i]);
                  (s <= lo ? local_lower : local_upper).push_back(i);
                }
              else if (previous_active.count(i) && target[i] > lo && target[i] < hi)
                ++released;
              projected = std::max(projected,std::abs(x[i]-std::clamp(s,lo,hi)));
              reaction_error = std::max(reaction_error,std::abs(g-target_reaction[i])/system.mass[i]);
            }
          AssertThrow(!Utilities::MPI::max(wrong,system.comm), ExcMessage("Incorrect combined Newton classification or infeasible trial."));
          const double mechanical = std::sqrt(Utilities::MPI::sum(mechanical_squared,system.comm));
          projected = Utilities::MPI::max(projected,system.comm);
          error = Utilities::MPI::max(error,system.comm);
          reaction_error = Utilities::MPI::max(reaction_error,system.comm);
          released = Utilities::MPI::sum(released,system.comm);
          most_releases = std::max(most_releases,released);
          const auto lower = Utilities::MPI::gather(system.comm,local_lower);
          const auto upper = Utilities::MPI::gather(system.comm,local_upper);
          auto &out = system.sim.get_pcout();
          out << "   Combined oracle iteration " << solves << std::setprecision(12)
              << ", physical mechanics " << mechanical << ", projected phase " << projected
              << ", simultaneous releases " << released << ", lower";
          for (const auto &part : lower)
            for (const Index i : part)
              out << " " << i;
          out << ", upper";
          for (const auto &part : upper)
            for (const Index i : part)
              out << " " << i;
          out << std::endl;
          const double merit = std::max(mechanical/system.sim.get_parameters().nonlinear_tolerance,projected/1.e-7);
          AssertThrow(merit<=1. || merit<(1.-1.e-4)*previous_merit,
                      ExcMessage("The manufactured full step failed its physical residual decrease."));
          previous_merit = merit;
          if (mechanical < 1.e-11 && projected < 1.e-11)
            {
              AssertThrow(solves>0 && most_releases>=2 && error<1.e-8 && reaction_error<1.e-8,
                          ExcMessage("The combined Newton solve misses a simultaneous release, target stage or signed reaction."));
              const auto reaction_per_mass = [&](const Index i)
              {
                return Utilities::MPI::sum(system.owned.is_element(i) ? current.residual[i]/system.mass[i] : 0.,system.comm);
              };
              const double lower_reaction = reaction_per_mass(lower_row);
              const double upper_reaction = reaction_per_mass(upper_row);
              out << "   Combined oracle converged after " << solves << " prescribed solves, stage error " << error
                  << ", reaction/mass error " << reaction_error << ", lower g/m " << lower_reaction
                  << ", upper g/m " << upper_reaction << std::endl;
              return;
            }

          previous_active = std::move(active);
          const auto direction = system.solve_prescribed_rows(current,prescribed);
          for (const Index i : system.owned)
            {
              x[i] += direction[i];
              if (i >= system.phase_begin)
                x[i] = std::clamp(x[i],system.lower[i],system.upper[i]);
            }
          x.update_ghost_values();
        }
      AssertThrow(false,ExcMessage("Manufactured combined Newton iteration did not converge."));
    }

    void check_correction(const SimulatorAccess<2> &sim)
    {
      const auto &material = dynamic_cast<const MaterialModel::PhaseFieldFault<2> &>(sim.get_material_model()).strip_history();
      System system(sim,material,sim.get_solution());
      system.freeze_direction_neighborhood();
      AssertThrow(system.n < 2500, ExcMessage("The bordered correction oracle is for a small specimen."));
      check_continuity_projection(system);
      const auto rank = Utilities::MPI::this_mpi_process(system.comm);
      const auto ranks = Utilities::MPI::n_mpi_processes(system.comm);
      auto x = system.initial;
      auto direction = system.stage_vector();
      // Hold the first phase row on its lower bound for the centered
      // difference. Give the supplied-set checks interior upper/lower lifts.
      const Index pinned = system.phase_begin;
      for (const auto i : system.owned)
        {
          if (i >= system.phase_begin)
            {
              const double width = system.upper[i] - system.lower[i];
              AssertThrow(width > .1, ExcMessage("Correction oracle needs nondegenerate phase intervals."));
              x[i] = i == pinned ? system.lower[i] : system.lower[i] + .5*width;
              // Only rank zero perturbs phase. Away from its cell supports,
              // a receiving mechanical row can respond only through a strip.
              if (rank == 0 && i != pinned)
                direction[i] = .01 * std::cos(i+.7);
            }
        }
      x.update_ghost_values();
      direction.update_ghost_values();

      auto evaluation = system.assemble_stage(x, System::EvaluationMode::linearization);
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
        const GrowingFault::FaultStageKrylov krylov(system,evaluation);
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
            plus = system.assemble_stage(xp, System::EvaluationMode::residual);
            minus = system.assemble_stage(xm, System::EvaluationMode::residual);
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

        sim.get_pcout() << "   Tangent oracle " << (positive_search ? "positive" : "physical")
                        << std::setprecision(12) << ": action error " << action_error
                        << ", centered relative error " << relative_fd << ", remote action " << remote_action
                        << ", remote difference error " << remote_fd_error << std::endl;
        check_prescribed_rows(system,evaluation,x,direct,positive_search);
      }
      check_combined_newton(system);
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
