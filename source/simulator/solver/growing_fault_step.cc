/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/reconstructed_fault/nodal_cohesive_transfer.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/simulator/solver/growing_fault_step.h>
#include <aspect/simulator/solver/fault_newton.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/phase_field/bernstein_bounds.h>
#include <numeric>
#include <aspect/simulator.h>
#include <deal.II/base/scope_exit.h>

namespace aspect::GrowingFault
{
  std::map<FaultStageSystem::Index,double>
  FaultStageSystem::prescribed_newton_increments(const StageVector &x, const StageVector &physical_residual) const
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

  // Solve the box-constrained phase model with H + diag(integral N_i).
  // This positive metric also applies when the physical CZM density is concave.
  static dealii::LinearAlgebra::distributed::Vector<double>
  positive_phase_correction(const FaultStageSystem              &system,
                            const FaultStageSystem::StageVector &stage,
                            const FaultStageSystem::StageVector &residual)
  {
    using Index = FaultStageSystem::Index;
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
  static bool initialize_phase_search(const FaultStageSystem              &system,
                                      const FaultStageSystem::StageVector &x,
                                      FaultStageSystem::Evaluation        &stage,
                                      const PhaseWorkingSet             *history,
                                      const bool                         allow_prediction,
                                      std::map<FaultStageSystem::Index,double> &prescribed)
  {
    using Index = FaultStageSystem::Index;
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

  static void solve_stage(const SimulatorAccess<2>      &sim,
                          const CohesiveCurveHistory<2> &material,
                          LinearAlgebra::BlockVector    &solution,
                          History                       &next,
                          Balance                       &balance,
                          const PhaseWorkingSet         *history,
                          std::optional<FreePhaseRows>  &candidate,
                          const bool                     allow_prediction,
                          bool                          &used_hint)
  {
    TimerOutput::Scope timer(sim.get_computing_timer(), "Coupled midpoint fault");
    FaultStageSystem system(sim, material, solution);
    auto x = system.initial;
    system.restore_continuity(x);
    unsigned int directions = 0, prescribed_solves = 0, positive_directions = 0, provisional_directions = 0, backtracks = 0;
    ScopeExit report_newton_work([&]()
    {
      sim.get_pcout() << "   Growing Newton work: directions=" << directions << " prescribed_solves=" << prescribed_solves
                      << " positive_directions=" << positive_directions << " backtracks=" << backtracks
                      << " provisional_directions=" << provisional_directions << std::endl;
    });
    const auto &settings = sim.get_parameters();
    const auto convergence_test = [&](const Balance &diagnostics)
    {
      // L2 norm over free scaled velocity and pressure rows, and the
      // maximum absolute projected gradient over Bernstein phase rows.
      using Measure = FaultNewton::ConvergenceTest::Measure;
      constexpr double projected_phase_tolerance = 1.e-7;
      const auto free_mechanics = Measure {diagnostics.mechanical, settings.nonlinear_tolerance};
      const auto projected_phase = Measure {diagnostics.kkt, projected_phase_tolerance};
      return FaultNewton::ConvergenceTest {free_mechanics, projected_phase};
    };

    using Mode = FaultStageSystem::EvaluationMode;
    std::optional<FaultStageSystem::Evaluation> stage;
    FaultNewton::Callbacks callbacks;
    callbacks.evaluate_current = [&](const unsigned int iteration, const bool can_correct)
    {
      stage.emplace(system.assemble_stage(x, can_correct ? Mode::linearization : Mode::residual));
      sim.get_pcout() << "   Midpoint iteration " << iteration << ", mechanics " << stage->step_diagnostics.mechanical
                      << ", projected phase " << stage->step_diagnostics.kkt << std::endl;
      return convergence_test(stage->step_diagnostics);
    };

    bool first_hint = false, provisional = false;
    std::map<FaultStageSystem::Index,double> prescribed;
    FaultStageSystem::StageVector delta;
    callbacks.compute_direction = [&](const unsigned int index)
    {
      if (index == 0)
        {
          prescribed = system.prescribed_newton_increments(x, stage->residual);
          first_hint = !material.phase_is_fixed() && directions == 0 && settings.reuse_growing_fault_free_phase_coefficients;
          provisional = first_hint && initialize_phase_search(system, x, *stage, history, allow_prediction, prescribed);
          if (provisional)
            {
              used_hint = true;
              ++provisional_directions;
              ++positive_directions;
            }
        }
      else
        {
          if (provisional || material.phase_is_fixed())
            return false;
          ++positive_directions;
          // Lift the feasible phase direction through the physical mechanical
          // and curve equations in one prescribed-row solve.
          const auto phase_step = positive_phase_correction(system, x, stage->residual);
          for (const auto i : system.owned)
            if (i >= system.phase_begin)
              prescribed[i] = phase_step[i - system.phase_begin];
        }
      ++directions;
      ++prescribed_solves;
      try
        {
          delta = system.solve_prescribed_rows(*stage, prescribed);
          return true;
        }
      catch (const ExcNonlinearSolverNoConvergence &)
        {
          return false;
        }
    };

    FaultStageSystem::StageVector trial_fields, trial_residual(x.n_blocks()), best(x.n_blocks());
    callbacks.evaluate_trial = [&](const double fraction) -> std::optional<FaultNewton::ConvergenceTest>
    {
      // Hold the physical parent and curve geometry fixed; independent
      // Bernstein coefficients can meet or leave their obstacles together.
      trial_fields = x;
      for (const auto i : system.owned)
        {
          trial_fields[i] = x[i] + fraction * delta[i];
          if (i >= system.phase_begin)
            trial_fields[i] = std::clamp(trial_fields[i], system.lower[i], system.upper[i]);
        }
      trial_fields.update_ghost_values();
      try
        {
          auto physical = system.assemble_stage(trial_fields, Mode::residual);
          if (first_hint)
            trial_residual.swap(physical.residual);
          return convergence_test(physical.step_diagnostics);
        }
      catch (const ExcNonlinearSolverNoConvergence &)
        {
          // A shorter trial can still satisfy the residual tolerance.
          return std::nullopt;
        }
    };

    FreePhaseRows best_free;
    callbacks.save_best_trial = [&]()
    {
      if (first_hint)
        {
          const auto classified = system.prescribed_newton_increments(trial_fields, trial_residual);
          best_free.clear();
          for (const auto i : system.owned)
            if (i >= system.phase_begin && !classified.count(i))
              best_free.insert(i);
        }
      best.swap(trial_fields);
    };

    callbacks.install_next_iterate = [&]()
    {
      x.swap(best);
      if (first_hint)
        candidate = std::move(best_free);
      stage.reset();
    };

    // Require strict sufficient decrease, with up to twelve halvings.
    // The positive phase metric can supply a second direction when eligible.
    constexpr FaultNewton::Search search {12, 2, false};
    const unsigned int corrections = FaultNewton::iterate(settings.max_nonlinear_iterations, search, callbacks, backtracks);

    // Release the linearization before recovering the provisional endpoint
    // and checking its work and physical residuals at the converged fields.
    stage.reset();
    auto recovered = system.assemble_stage(x, Mode::candidate_recovery);
    if (!convergence_test(recovered.step_diagnostics).converged())
      throw ExcNonlinearSolverNoConvergence();

    // Independently project the recovered native shear increments back to
    // the curve. Their moments must agree with the solved vertex rates.
    const auto *provider = prescribed_cohesive_curve(sim);
    const auto curve = material.curve_at(sim.get_time()-system.h);
    NodalCohesiveTransfer recovered_shear(curve);
    for (const auto &[id, cell] : system.cells)
      for (unsigned int q=0; q<cell.points.size(); ++q)
        {
          const auto &point = cell.points[q];
          const double incoming = material.transported_parent(id)[q].signed_shear;
          const double endpoint = recovered.candidate.cells.at(id)[q].signed_shear;
          recovered_shear.add(curve.project(point.position), point.area, (endpoint-incoming)/(2.*system.h), 0.);
        }
    recovered_shear.sum(system.comm);
    dealii::Vector<double> moments(recovered.nodal_rates.size());
    recovered_shear.mass.vmult(moments, recovered.nodal_rates);
    const double scale = moments.linfty_norm();
    moments -= recovered_shear.load;
    // The absolute budget resolves zero rate at cancellation of finite
    // nodal tractions (m^2/s). The relative part scales with the load.
    AssertThrow(moments.linfty_norm() <= 1.e-13 + 1.e-11*scale,
                ExcMessage("Published nodal slip moments disagree with the native shear increments."));

    provider->stage_curve_endpoint(recovered.nodal_rates, recovered.nodal_stations, recovered.candidate);
    system.write_candidate_fields(x, solution);
    next = std::move(recovered.candidate);
    balance = recovered.step_diagnostics;
    balance.iterations = corrections;
  }

  template <int dim>
  void validate_growing_fault_configuration(const Parameters<dim>               &p,
                                            const MaterialModel::Interface<dim> &model)
  {
    const auto &methods = p.compositional_field_methods;
    const auto selected = std::find(methods.begin(), methods.end(), Parameters<dim>::AdvectionFieldMethod::midpoint_fault_phase);
    if (selected == methods.end())
      return;
    const auto *provider = dynamic_cast<const MaterialModel::PhaseFieldFault<dim> *>(&model);
    AssertThrow(provider && provider->uses_coupled_phase_mechanics(), ExcMessage("Midpoint fault phase requires a material providing the cohesive Maxwell midpoint response."));
    const auto field = provider->cohesive_history().phase_field();
    p.surface_energy_model.validate();
    AssertThrow(p.names_of_compositional_fields[selected - methods.begin()] == p.surface_energy_model.composition,
                ExcMessage("Midpoint fault phase requires the configured surface energy on the selected phase field."));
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
      provider->cohesive_history().validate_refinement();
    AssertThrow(!p.use_direct_stokes_solver, ExcMessage("Midpoint fault mechanics requires separate velocity and pressure blocks."));
    AssertThrow(!p.run_postprocessors_on_nonlinear_iterations, ExcMessage("Midpoint fault output requires an accepted step; iteration postprocessing is unsupported."));
    AssertThrow(!p.enable_prescribed_dilation &&
                (p.formulation_mass_conservation == Parameters<dim>::Formulation::MassConservation::incompressible ||
                 p.formulation_mass_conservation == Parameters<dim>::Formulation::MassConservation::ask_material_model),
                ExcMessage("Midpoint fault mechanics requires incompressible continuity without prescribed dilation."));
  }
  template void validate_growing_fault_configuration(const Parameters<2> &,
                                                     const MaterialModel::Interface<2> &);
  template void validate_growing_fault_configuration(const Parameters<3> &,
                                                     const MaterialModel::Interface<3> &);

  SolverControl advance_step(const SimulatorAccess<2>          &sim,
                             MaterialModel::PhaseFieldFault<2> &fault,
                             LinearAlgebra::BlockVector        &solution,
                             PhaseWorkingSet                   &working_set)
  {
    AssertThrow(fault.uses_coupled_phase_mechanics(),
                ExcMessage("Midpoint fault phase requires a material providing the cohesive Maxwell midpoint response."));
    const auto &material = fault.cohesive_history();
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
    Balance step_diagnostics;
    working_set.candidate.reset();
    bool used_hint = false;
    try
      {
        solve_stage(sim, material, solution, next, step_diagnostics, &working_set, working_set.candidate, /*allow_prediction=*/true, used_hint);
      }
    catch (const ExcNonlinearSolverNoConvergence &)
      {
        if (!used_hint)
          throw;
        sim.get_pcout() << "   Hinted midpoint solve failed; retrying cold at the same timestep." << std::endl;
        working_set.candidate.reset();
        // A later nonlinear correction can fail even when the first linear
        // solve converged. Retry from the parent with both guesses disabled.
        solve_stage(sim, material, solution, next, step_diagnostics, nullptr, working_set.candidate, /*allow_prediction=*/false, used_hint);
      }
    fault.stage_cohesive_endpoint(std::move(next), step_diagnostics);
    control.check(step_diagnostics.iterations, step_diagnostics.mechanical);
    return control;
  }

}
