/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/simulator/solver/fault_coupling_system.h>
#include <aspect/simulator/solver/fault_coupling.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/phase_field/bernstein_bounds.h>
#include <numeric>
#include <aspect/simulator.h>
#include <deal.II/base/scope_exit.h>

namespace aspect::GrowingFault
{
  std::map<MidpointSystem::Index,double>
  MidpointSystem::prescribed_newton_increments(const StageVector &x, const StageVector &physical_residual) const
  {
    std::map<Index,double> increments;
    for (const Index i : owned)
      if (const auto wall_or_gauge = fixed.find(i); wall_or_gauge != fixed.end())
        increments[i] = wall_or_gauge->second - x[i];
      else if (i >= phase_begin)
        {
          const double argument = x[i] - physical_residual[i] / mass[i];
          if (lower[i] == upper[i] || argument <= lower[i])
            increments[i] = lower[i] - x[i];
          else if (argument >= upper[i])
            increments[i] = upper[i] - x[i];
        }
    return increments;
  }

  namespace
  {
    // Confirm the observable a consumer can reconstruct from stored native
    // increments, including roundoff in adding an increment to old shear.
    void check_published_section_rates(const MidpointSystem &system, const History &candidate)
    {
      const unsigned int n = candidate.sections.size();
      std::vector<long double> rates(n), inventory(n);
      for (const auto &[id, cell] : system.cells)
        for (unsigned int q = 0; q < cell.points.size(); ++q)
          {
            const auto &p = cell.points[q];
            const unsigned int k = p.strip;
            const long double old = system.material.history().cells.at(id)[q].signed_shear;
            const long double next = candidate.cells.at(id)[q].signed_shear;
            const long double weight = p.area / (2.*system.h * system.material.sections().length(k, candidate.sections[k].angle));
            rates[k] += weight * (next - old);
            inventory[k] += weight * (std::abs(next) + std::abs(old));
          }
      Utilities::MPI::sum(rates, system.comm, rates);
      Utilities::MPI::sum(inventory, system.comm, inventory);
      for (unsigned int k = 0; k < n; ++k)
        {
          const double rate = candidate.sections[k].rate;
          const long double error = std::abs(rates[k] - rate);
          const long double budget = 32.*std::numeric_limits<double>::epsilon() * inventory[k];
          if (!(std::isfinite(rate) && std::isfinite(rates[k]) && std::isfinite(budget)
                && error <= budget && (rate == 0. || error < std::abs(rate))))
            {
              std::ostringstream message;
              message << "Unresolved native slip rate on strip " << k << ": stored increments give " << rates[k]
                      << " m/s, signed root " << rate << " m/s, transfer roundoff budget " << budget << " m/s.";
              AssertThrow(false, ExcMessage(message.str()));
            }
        }
    }
  }

  // Approximate the box-constrained phase correction of the positive H + M
  // search matrix. Its mechanics rows are the full coupled physical tangent.
  static dealii::LinearAlgebra::distributed::Vector<double>
  positive_phase_correction(const MidpointSystem              &system,
                            const MidpointSystem::StageVector &stage,
                            const MidpointSystem::StageVector &residual)
  {
    using Index = MidpointSystem::Index;
    using Iterator = PhaseField::FractureRows::Matrix::const_iterator;
    struct Row
    {
      Index phase;
      Iterator first, last;
      double mass, row_norm, gradient, lower_increment, upper_increment;
    };

    const auto &stiffness = system.fracture.stiffness;
    std::vector<Row> rows;
    for (const auto &[phase, mass] : system.fracture.mass)
      {
        const Index i = system.phase_begin + phase;
        if (!system.owned.is_element(i) || system.fixed.count(i)
            || system.lower[i] == system.upper[i])
          continue;
        const auto first = stiffness.lower_bound({phase, 0});
        auto last = first;
        double row_norm = mass;
        for (; last != stiffness.end() && last->first.first == phase; ++last)
          row_norm += std::abs(last->second);
        rows.push_back({phase, first, last, mass, row_norm, residual[i],
                        system.lower[i] - stage[i], system.upper[i] - stage[i]
                       });
      }

    // Row sums bound the spectrum for a damped projected Jacobi sweep.
    // DG test rows are cell-owned. Refresh neighbor trial values after each sweep.
    dealii::LinearAlgebra::distributed::Vector<double> delta(system.partitioners[2]);
    std::vector<double> current(rows.size(), 0.), next(rows.size());
    delta.update_ghost_values();
    // This phase correction only proposes a direction. Bound its cost and
    // stop early when both the iterate and its extrapolation are stationary.
    for (unsigned int sweep = 0; sweep < 512; ++sweep)
      {
        const bool check_fixed_point = sweep % 32 == 0;
        bool stationary = true;
        for (std::size_t k = 0; k < rows.size(); ++k)
          {
            const auto &row = rows[k];
            double gradient = row.gradient + row.mass * delta[row.phase];
            for (auto a = row.first; a != row.last; ++a)
              gradient = std::fma(a->second, delta[a->first.second], gradient);
            next[k] = std::clamp(delta[row.phase] - gradient / row.row_norm,
                                 row.lower_increment, row.upper_increment);
            if (check_fixed_point && (next[k] != current[k] || delta[row.phase] != current[k]))
              stationary = false;
          }
        if (check_fixed_point && Utilities::MPI::min(static_cast<unsigned int>(stationary), system.comm))
          break;
        // Extrapolate only the next evaluation point (accelerated projected
        // gradient). The candidate used for classification remains feasible.
        const double momentum = static_cast<double>(sweep) / (sweep + 3.);
        delta.zero_out_ghost_values();
        for (std::size_t k = 0; k < rows.size(); ++k)
          delta[rows[k].phase] = next[k] + momentum * (next[k] - current[k]);
        current.swap(next);
        delta.update_ghost_values();
      }

    delta.zero_out_ghost_values();
    for (std::size_t k = 0; k < rows.size(); ++k)
      delta[rows[k].phase] = current[k];
    delta.update_ghost_values();
    return delta;
  }

  void PhaseWorkingSet::accept_candidate(const bool adaptive)
  {
    if (adaptive && accepted && candidate)
      {
        if (older.size() == 3)
          older.pop_back();
        older.insert(older.begin(), std::move(*accepted));
      }
    else
      older.clear();
    accepted = std::move(candidate);
    candidate.reset();
  }

  const FreePhaseRows *PhaseWorkingSet::select_hint(const MPI_Comm comm, const ConditionalOStream &out) const
  {
    Assert(accepted, ExcInternalError());
    if (older.empty())
      {
        out << "previous accepted step";
        return &*accepted;
      }

    // Score every eligible source against the same one or two outcomes.
    // The preceding-set and empty guesses become comparable one step earlier.
    const bool two_back = older.size() >= 2;
    const unsigned int outcomes = two_back ? older.size()-1 : 1;
    const auto misses = [](const FreePhaseRows &a, const FreePhaseRows &b)
    {
      types::global_dof_index common = 0;
      for (const auto row : a)
        common += b.count(row);
      return a.size() + b.size() - 2*common;
    };
    types::global_dof_index local[3] = {}, scores[3];
    for (unsigned int i=0; i<outcomes; ++i)
      {
        const auto &actual = i == 0 ? *accepted : older[i-1];
        local[0] += misses(actual,older[i]);
        if (two_back)
          local[1] += misses(actual,older[i+1]);
        local[2] += actual.size();
      }
    Utilities::MPI::sum(local,comm,scores);
    unsigned int best = two_back && scores[1] < scores[0] ? 1 : 0;
    if (scores[2] < scores[best])
      best = 2;
    out << (best == 0 ? "previous accepted step" : best == 1 ? "two accepted steps back" : "cold")
        << " (scores one=" << scores[0];
    if (two_back)
      out << " two=" << scores[1];
    out << " empty=" << scores[2] << ')';
    if (best == 2)
      return nullptr;
    return best == 0 ? &*accepted : &older.front();
  }

  // Set up a provisional first direction only when its prescribed rows
  // differ from the cold physical Newton system. The old free rows are a
  // guess for the positive phase model. A rejection restarts at the parent.
  static bool initialize_phase_search(const MidpointSystem              &system,
                                      const MidpointSystem::StageVector &x,
                                      MidpointSystem::Evaluation        &stage,
                                      const PhaseWorkingSet             *history,
                                      const bool                         allow_prediction,
                                      std::map<MidpointSystem::Index,double> &prescribed)
  {
    using Index = MidpointSystem::Index;
    auto &out = system.sim.get_pcout();
    out << "   First midpoint phase working set: ";
    const FreePhaseRows *hint = nullptr;
    std::optional<dealii::LinearAlgebra::distributed::Vector<double>> prediction;
    if (history && history->accepted)
      hint = history->select_hint(system.comm, out);
    else if (allow_prediction)
      prediction = positive_phase_correction(system, x, stage.residual);
    else
      out << "cold";

    Index local_changed = 0, local_predicted_free = 0;
    if (hint || prediction)
      for (const Index i : system.owned)
        if (i >= system.phase_begin)
          {
            std::optional<double> increment;
            if (prediction)
              {
                increment = (*prediction)[i - system.phase_begin];
                local_predicted_free += *increment > system.lower[i] - x[i] && *increment < system.upper[i] - x[i];
              }
            else if (system.lower[i] == system.upper[i] ||
                     (!hint->count(i) && (x[i] == system.lower[i] || x[i] == system.upper[i])))
              increment = 0.;

            const auto cold = prescribed.find(i);
            if (increment)
              {
                local_changed += cold == prescribed.end() || *increment != cold->second;
                prescribed[i] = *increment;
              }
            else if (cold != prescribed.end())
              {
                ++local_changed;
                prescribed.erase(cold);
              }
          }
    if (prediction)
      out << "Phase metric predicts " << Utilities::MPI::sum(local_predicted_free, system.comm) << " free phase coefficients";
    out << std::endl;
    const Index changed = Utilities::MPI::sum(local_changed, system.comm);
    out << "   First midpoint hint changes " << changed << " phase rows." << std::endl;
    if (changed && hint)
      system.use_phase_search_metric(stage);
    return changed > 0;
  }

  static void solve_midpoint(const SimulatorAccess<2>      &sim,
                             const StripMaterialHistory<2> &material,
                             LinearAlgebra::BlockVector    &solution,
                             History                       &next,
                             Balance                       &balance,
                             const PhaseWorkingSet         *history,
                             std::optional<FreePhaseRows>  &candidate,
                             const bool                     allow_prediction,
                             bool                          &used_hint)
  {
    TimerOutput::Scope timer(sim.get_computing_timer(), "Coupled midpoint fault");
    MidpointSystem system(sim, material, solution);
    ScopeExit report_friction_work([&]()
    {
      if (system.friction_work)
        sim.get_pcout() << "   Growing RSF work: evaluations=" << system.friction_work->evaluations
                        << " refreshes=" << system.friction_work->refreshes
                        << " fallbacks=" << system.friction_work->fallbacks << std::endl;
    });
    auto x = system.initial;
    system.freeze_direction_neighborhood();
    system.restore_continuity(x);
    unsigned int directions = 0, prescribed_solves = 0, positive_directions = 0, provisional_directions = 0, backtracks = 0, plane_changes = 0;
    ScopeExit report_newton_work([&]()
    {
      sim.get_pcout() << "   Growing Newton work: directions=" << directions << " prescribed_solves=" << prescribed_solves
                      << " positive_directions=" << positive_directions << " backtracks=" << backtracks
                      << " plane_changes=" << plane_changes << " provisional_directions=" << provisional_directions << std::endl;
    });
    const auto &settings = sim.get_parameters();
    constexpr double phase_tolerance = 1.e-7;
    const auto converged = [&](const Balance &ledger)
    {
      return std::isfinite(ledger.mechanical) && ledger.mechanical <= settings.nonlinear_tolerance &&
             std::isfinite(ledger.kkt) && ledger.kkt <= phase_tolerance;
    };
    // Zero tolerance requires exact mechanical equilibrium. Give the search
    // a finite scale for ordering trials while the physical test stays exact.
    const double mechanical_scale = settings.nonlinear_tolerance > 0. ? settings.nonlinear_tolerance :
                                    std::numeric_limits<double>::epsilon();
    const auto merit = [&](const Balance &ledger)
    {
      if (!std::isfinite(ledger.mechanical) || !std::isfinite(ledger.kkt))
        return std::numeric_limits<double>::infinity();
      return std::max(ledger.mechanical / mechanical_scale, ledger.kkt / phase_tolerance);
    };
    // The iteration budget counts accepted correction updates. Recheck the
    // last permitted update and any prospective plane changes at these fields
    // before deciding whether another correction is necessary.
    unsigned int iteration = 0;
    while (true)
      {
        const bool can_correct = iteration < settings.max_nonlinear_iterations;
        auto stage = system.assemble_stage(x, can_correct ? MidpointSystem::EvaluationMode::linearization : MidpointSystem::EvaluationMode::residual);
        const double current_merit = merit(stage.ledger);
        sim.get_pcout() << "   Midpoint iteration " << iteration << ", mechanics " << stage.ledger.mechanical
                        << ", projected phase " << stage.ledger.kkt << std::endl;
        if (converged(stage.ledger))
          {
            if (system.select_prospective_planes(x))
              {
                if (++plane_changes > 12)
                  throw ExcNonlinearSolverNoConvergence();
                continue;
              }
            // Bind publication to a fresh physical evaluation on the final plane map.
            auto returned = system.assemble_stage(x, MidpointSystem::EvaluationMode::candidate_recovery);
            if (!converged(returned.ledger))
              throw ExcNonlinearSolverNoConvergence();
            check_published_section_rates(system, returned.candidate);
            system.write_candidate_fields(x, solution);
            next = std::move(returned.candidate);
            balance = returned.ledger;
            balance.iterations = iteration;
            return;
          }
        if (!can_correct)
          throw ExcNonlinearSolverNoConvergence();

        auto prescribed = system.prescribed_newton_increments(x, stage.residual);
        const bool first_hint = directions == 0 && settings.reuse_growing_fault_free_phase_coefficients;
        const bool provisional = first_hint && initialize_phase_search(system, x, stage, history, allow_prediction, prescribed);
        if (provisional)
          {
            used_hint = true;
            ++provisional_directions;
            ++positive_directions;
          }
        FreePhaseRows best_free;
        std::optional<MidpointSystem::StageVector> best;
        double best_merit = current_merit;
        bool good_newton_step = false;
        for (unsigned int search = 0; search < (provisional ? 1u : 2u) && !good_newton_step; ++search)
          {
            ++directions;
            if (search == 1)
              {
                ++positive_directions;
                // The positive phase model is independent of displacement
                // and pressure. Lift its feasible correction through the
                // physical mechanical and strip equations in a single solve.
                const auto phase_step = positive_phase_correction(system, x, stage.residual);
                for (const auto i : system.owned)
                  if (i >= system.phase_begin)
                    prescribed[i] = phase_step[i - system.phase_begin];
              }
            ++prescribed_solves;
            MidpointSystem::StageVector delta;
            try
              {
                delta = system.solve_prescribed_rows(stage, prescribed);
              }
            catch (const ExcNonlinearSolverNoConvergence &)
              {
                continue;
              }
            // Keep the physical parent and the prospective planes fixed.
            // Clipping lets several independent Bernstein coefficients meet
            // or leave their obstacles together along the trial direction.
            double alpha = 1.;
            for (unsigned int cut = 0; cut <= 12; ++cut, alpha *= .5)
              {
                auto trial = x;
                for (const auto i : system.owned)
                  {
                    trial[i] = x[i] + alpha * delta[i];
                    if (i >= system.phase_begin)
                      trial[i] = std::clamp(trial[i], system.lower[i], system.upper[i]);
                  }
                trial.update_ghost_values();
                MidpointSystem::Evaluation physical;
                try
                  {
                    physical = system.assemble_stage(trial, MidpointSystem::EvaluationMode::residual);
                  }
                catch (const ExcNonlinearSolverNoConvergence &)
                  {
                    // A large trial can exceed a strip's slip budget even
                    // when a shorter correction is admissible at this dt.
                    backtracks += cut < 12;
                    continue;
                  }
                const double trial_merit = merit(physical.ledger);
                const bool trial_converged = converged(physical.ledger);
                if (trial_converged || trial_merit < (1. - 1.e-4 * alpha) * current_merit)
                  {
                    if (trial_converged || trial_merit < best_merit)
                      {
                        if (first_hint)
                          {
                            const auto classified = system.prescribed_newton_increments(trial, physical.residual);
                            best_free.clear();
                            for (const auto i : system.owned)
                              if (i >= system.phase_begin && !classified.count(i))
                                best_free.insert(i);
                          }
                        best = std::move(trial);
                        best_merit = trial_merit;
                      }
                    // A heavily damped Newton step can remain in a saturated
                    // branch of the projection. Compare it to the feasible
                    // phase model and retain the better physical trial.
                    good_newton_step = search == 0 && (alpha >= .5 || trial_converged);
                    break;
                  }
                backtracks += cut < 12;
              }
          }
        if (!best)
          {
            sim.get_pcout() << "   No feasible Newton or positive-metric trial reduced the physical midpoint residual." << std::endl;
            throw ExcNonlinearSolverNoConvergence();
          }
        x = std::move(*best);
        if (first_hint)
          candidate = std::move(best_free);
        ++iteration;
      }
  }
  template <int dim>
  void validate_midpoint_material(const Parameters<dim>               &p,
                                  const MaterialModel::Interface<dim> &model)
  {
    const auto &methods = p.compositional_field_methods;
    const auto selected = std::find(methods.begin(), methods.end(), Parameters<dim>::AdvectionFieldMethod::midpoint_fault_phase);
    if (selected == methods.end())
      return;
    const auto *provider = dynamic_cast<const MaterialModel::PhaseFieldFault<dim> *>(&model);
    AssertThrow(provider && provider->uses_growing_strips(), ExcMessage("Midpoint fault phase requires a material providing the Maxwell/AT1 midpoint response."));
    const auto field = provider->strip_history().phase_field();
    p.surface_energy_model.validate();
    PhaseField::FractureRows::require_supported_geometry(p.surface_energy_model.geometry);
    AssertThrow(p.names_of_compositional_fields[selected - methods.begin()] == p.surface_energy_model.composition,
                ExcMessage("Midpoint fault phase requires the configured AT1 surface energy on the selected phase field."));
    AssertThrow(dim == 2 && !p.enable_elasticity &&
                p.nonlinear_solver == Parameters<dim>::NonlinearSolver::single_Advection_iterated_Newton_Stokes &&
                field == static_cast<unsigned int>(selected - methods.begin()) &&
                std::count(p.compositional_field_methods.begin(), p.compositional_field_methods.end(),
                           Parameters<dim>::AdvectionFieldMethod::midpoint_fault_phase) == 1 &&
                p.nonlinear_solver_failure_strategy != Parameters<dim>::NonlinearSolverFailureStrategy::continue_with_next_timestep &&
                p.pressure_normalization == "no",
                ExcMessage("Growing fault requires a single midpoint fault phase, plane strain, native elasticity off, single Advection, iterated Newton Stokes, and no pressure normalization. Nonconvergence must abort or request a retry."));
    AssertThrow(!p.mesh_deformation_enabled && p.stokes_velocity_degree == 2 && !p.use_equal_order_interpolation_for_stokes &&
                !p.use_locally_conservative_discretization && !p.include_melt_transport,
                ExcMessage("Growing fault requires a stationary Q2/Q1 Cartesian mesh."));
    if (p.initial_adaptive_refinement || p.adaptive_refinement_interval || !p.additional_refinement_times.empty())
      provider->strip_history().validate_refinement();
    AssertThrow(!p.use_direct_stokes_solver, ExcMessage("Midpoint fault mechanics requires separate velocity and pressure blocks."));
    AssertThrow(!p.run_postprocessors_on_nonlinear_iterations, ExcMessage("Midpoint fault output requires an accepted step; iteration postprocessing is unsupported."));
    AssertThrow(!p.enable_prescribed_dilation &&
                (p.formulation_mass_conservation == Parameters<dim>::Formulation::MassConservation::incompressible ||
                 p.formulation_mass_conservation == Parameters<dim>::Formulation::MassConservation::ask_material_model),
                ExcMessage("Midpoint fault mechanics requires incompressible continuity without prescribed dilation."));
  }
  template void validate_midpoint_material(const Parameters<2> &,
                                           const MaterialModel::Interface<2> &);
  template void validate_midpoint_material(const Parameters<3> &,
                                           const MaterialModel::Interface<3> &);

  SolverControl advance_midpoint(const SimulatorAccess<2>    &sim,
                                 MaterialModel::Interface<2> &model,
                                 LinearAlgebra::BlockVector  &solution,
                                 PhaseWorkingSet             &working_set)
  {
    auto &fault = dynamic_cast<MaterialModel::PhaseFieldFault<2> &>(model);
    AssertThrow(fault.uses_growing_strips(),
                ExcMessage("Midpoint fault phase requires a material providing the Maxwell/AT1 midpoint response."));
    const auto &material = fault.strip_history();
    SolverControl control(sim.get_parameters().max_nonlinear_iterations, sim.get_parameters().nonlinear_tolerance);
    const auto field = material.phase_field();
    if (sim.get_timestep_number() == 0)
      {
        // Initialize the physical Q2 field with the inherited whole-cell
        // scaling. An admissible polynomial keeps every input coefficient.
        const auto &intro = sim.introspection();
        const auto c = intro.component_indices.compositional_fields[field], b = intro.block_indices.compositional_fields[field];
        const auto offset = solution.get_block_indices().block_start(b);
        LinearAlgebra::Vector owned(intro.index_sets.system_partitioning[b], sim.get_mpi_communicator());
        std::vector<types::global_dof_index> ids(sim.get_fe().n_dofs_per_cell());
        unsigned int invalid = 0;
        for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              cell->get_dof_indices(ids);
              std::vector<double> patch(9);
              for (unsigned int j = 0; j < 9; ++j)
                patch[j] = solution[ids[sim.get_fe().component_to_system_index(c, j)]];
              invalid |= !PhaseField::limit_bernstein<2>(patch, std::accumulate(patch.begin(), patch.end(), 0.) / 9.);
              for (unsigned int j = 0; j < 9; ++j)
                owned[ids[sim.get_fe().component_to_system_index(c, j)] - offset] = patch[j];
            }
        AssertThrow(!Utilities::MPI::max(invalid, sim.get_mpi_communicator()), ExcMessage("Invalid initial phase mean."));
        owned.compress(VectorOperation::insert);
        solution.block(b) = owned;
        control.check(0, 0.);
        return control;
      }
    AssertThrow(material.history().step + 1 == sim.get_timestep_number(), ExcMessage("Growing fault accepted parent clock mismatch."));
    History next;
    Balance ledger;
    working_set.candidate.reset();
    bool used_hint = false;
    try
      {
        solve_midpoint(sim, material, solution, next, ledger, &working_set, working_set.candidate, /*allow_prediction=*/true, used_hint);
      }
    catch (const ExcNonlinearSolverNoConvergence &)
      {
        if (!used_hint)
          throw;
        sim.get_pcout() << "   Hinted midpoint solve failed; retrying cold at the same timestep." << std::endl;
        working_set.candidate.reset();
        // A later nonlinear correction can fail even when the first linear
        // solve converged. Retry from the parent with both guesses disabled.
        solve_midpoint(sim, material, solution, next, ledger, nullptr, working_set.candidate, /*allow_prediction=*/false, used_hint);
      }
    fault.stage_strip_endpoint(std::move(next), ledger);
    control.check(ledger.iterations, ledger.mechanical);
    return control;
  }

}
