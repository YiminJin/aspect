/*
  This file is part of ASPECT, distributed under the GNU General Public
  License version 2 or later. See the file LICENSE for details.
*/

#include <aspect/simulator/solver/mature_fault_newton.h>
#include <aspect/simulator/solver/fault_stokes_coupling.h>
#include <aspect/simulator.h>
#include <aspect/simulator/solver/block_stokes_preconditioner.h>
#include <aspect/simulator/solver/fault_newton.h>
#include <deal.II/lac/solver_gmres.h>

namespace aspect::StokesSolver
{
  namespace
  {
    using BlockVector = LinearAlgebra::BlockVector;

    void apply_bulk(const LinearAlgebra::BlockSparseMatrix &matrix,
                    const BlockVector                      &src,
                    BlockVector                            &dst)
    {
      matrix.block(0,0).vmult(dst.block(0),src.block(0));
      matrix.block(0,1).vmult_add(dst.block(0),src.block(1));
      matrix.block(1,0).vmult(dst.block(1),src.block(0));
      matrix.block(1,1).vmult_add(dst.block(1),src.block(1));
    }

    /** The assembled rock Jacobian A minus B K^-1 G, acting on free scaled
     * Stokes DoFs. Only the FE argument of G needs hanging-node values,
     * neighboring DoFs, and pressure rescaled to Pa. */
    struct CondensedStokes
    {
      const LinearAlgebra::BlockSparseMatrix &matrix;
      const FaultStokesCoupling<2>::SectionLinearization &section;
      const AffineConstraints<double> &homogeneous_constraints;
      const double pressure_scaling;
      BlockVector &physical_increment;
      BlockVector &work;

      std::vector<double> section_action(const BlockVector &src) const
      {
        work = src;
        homogeneous_constraints.distribute(work);
        work.block(1) *= pressure_scaling;
        physical_increment = work;
        return section.bulk_to_fault(physical_increment);
      }

      void vmult(BlockVector &dst, const BlockVector &src) const
      {
        const auto rate_direction = section.solve_rates(section_action(src));
        work = 0.;
        section.add_slip_rhs(rate_direction,work);
        apply_bulk(matrix,src,dst);
        dst -= work;
      }
    };
  }

  SolverControl
  solve_mature_fault_newton(const SimulatorAccess<2>              &sim,
                            FaultStokesCoupling<2>                &fault,
                            BlockVector                           &iterate,
                            const BlockVector                     &assembled_rhs,
                            const LinearAlgebra::PreconditionAMG  &velocity_amg,
                            const LinearAlgebra::PreconditionBase &pressure_preconditioner,
                            const double                           pressure_adjustment,
                            const std::function<void()>           &assemble_rhs,
                            unsigned int                          &iteration)
  {
    TimerOutput::Scope timer(sim.get_computing_timer(),"Coupled mature fault Newton");
    const auto &parameters = sim.get_parameters();
    const auto &matrix = sim.get_system_matrix();
    const auto &partition = sim.introspection().index_sets;
    const MPI_Comm comm = sim.get_mpi_communicator();
    BlockVector x(partition.stokes_partitioning,comm);
    BlockVector residual(x), work(x), correction(x);
    std::vector<IndexSet> relevant(partition.system_relevant_partitioning.begin(),
                                   partition.system_relevant_partitioning.begin()+2);
    BlockVector ghosted(partition.stokes_partitioning,relevant,comm);

    IndexSet stokes_dofs(sim.get_dof_handler().n_dofs());
    stokes_dofs.add_range(0,x.size());
    const auto constraints = sim.get_current_constraints().get_view(stokes_dofs);
    AffineConstraints<double> homogeneous(constraints);
    for (const auto &line : homogeneous.get_lines())
      homogeneous.set_inhomogeneity(line.index,0.);

    // x represents the independent unknowns of the constrained matrix, with
    // pressure in solver units. Physical trials additionally contain the
    // prescribed boundary lift. Never change the accepted FE history.
    x.block(0) = iterate.block(0);
    x.block(1) = iterate.block(1);
    sim.denormalize_pressure(pressure_adjustment,x);
    x.block(1) /= sim.get_pressure_scaling();
    constraints.set_zero(x);
    const auto install_bulk = [&](BlockVector &state)
    {
      work = state;
      constraints.distribute(work);
      work.block(1) *= sim.get_pressure_scaling();
      iterate.block(0) = work.block(0);
      iterate.block(1) = work.block(1);
      if (parameters.nullspace_removal != Parameters<2>::NullspaceRemoval::none)
        {
          sim.remove_nullspace(iterate,work);
          state.block(0) = iterate.block(0);
          constraints.set_zero(state);
        }
    };

    using Vector = LinearAlgebra::Vector;
    using SparseMatrix = LinearAlgebra::SparseMatrix;
    using VelocityInverse = aspect::internal::InverseVelocityBlock<LinearAlgebra::PreconditionAMG,Vector,SparseMatrix>;
    using PressureInverse = aspect::internal::SchurApproximation<LinearAlgebra::PreconditionBase,SparseMatrix,SparseMatrix,Vector>;
    VelocityInverse velocity_inverse(matrix.block(0,0),velocity_amg,true,sim.stokes_A_block_is_symmetric(),
                                     parameters.linear_solver_A_block_tolerance);
    PressureInverse pressure_inverse(pressure_preconditioner,matrix.block(0,0),
                                     sim.get_system_preconditioner_matrix().block(1,1),true,
                                     parameters.linear_solver_S_block_tolerance);
    aspect::internal::BlockSchurPreconditioner<VelocityInverse,PressureInverse,SparseMatrix,BlockVector>
    preconditioner(velocity_inverse,pressure_inverse,matrix.block(0,1));

    std::vector<double> rates = fault.initial_rates();
    install_bulk(x);
    // Retain the bulk residual and section linearization with their matching
    // Stokes load so the next convergence check can reuse both.
    const auto bulk_residual = [&](const BlockVector &state)
    {
      apply_bulk(matrix,state,residual);
      residual *= -1.;
      residual.block(0) += assembled_rhs.block(0);
      residual.block(1) += assembled_rhs.block(1);
      constraints.set_zero(residual);
      return residual.l2_norm();
    };
    auto section = std::make_unique<FaultStokesCoupling<2>::SectionLinearization>(fault.linearize_section_balance(iterate,rates));
    double bulk_norm = bulk_residual(x);
    work = 0.;
    section->add_slip_rhs(section->solve_rates(section->balance.residual),work);
    const double slip_load_norm = work.l2_norm();
    AssertThrow(std::isfinite(bulk_norm) && std::isfinite(slip_load_norm),ExcNonlinearSolverNoConvergence());
    const double reference = std::max(bulk_norm,slip_load_norm);
    // A balanced, nonzero load limits the accuracy of b-Ax by cancellation.
    const double roundoff = 64.*std::numeric_limits<double>::epsilon();
    const double load_scale = std::hypot(assembled_rhs.block(0).l2_norm(),assembled_rhs.block(1).l2_norm());
    AssertThrow(std::isfinite(load_scale),ExcNonlinearSolverNoConvergence());
    const double bulk_goal = std::max({std::numeric_limits<double>::min(),
                                       parameters.nonlinear_tolerance*reference, roundoff*load_scale
                                      });
    const double section_goal = std::max(roundoff,std::min(1.e-12,parameters.nonlinear_tolerance));
    const auto convergence_test = [&](const double bulk_error, const double section_error)
    {
      using Measure = FaultNewton::ConvergenceTest::Measure;
      const auto bulk_stokes = Measure {bulk_error, bulk_goal};
      const auto free_section_force = Measure {section_error, section_goal};
      return FaultNewton::ConvergenceTest {bulk_stokes, free_section_force};
    };

    SolverControl control(parameters.max_nonlinear_iterations,1.);
    // The retained Stokes load and section already match the fields.
    // Trial evaluation rebuilds both, including the section tangent.
    FaultNewton::Callbacks callbacks;
    callbacks.evaluate_current = [&](const unsigned int index, const bool)
    {
      iteration = index;
      const double section_norm = section->norm();
      const auto test = convergence_test(bulk_norm, section_norm);
      sim.get_pcout() << "      Coupled fault Newton " << iteration << ": bulk " << bulk_norm
                      << " (target " << bulk_goal << "), section " << section_norm
                      << " (target " << section_goal << ")." << std::endl;
      control.check(iteration,test.merit());
      return test;
    };

    std::vector<double> rate_correction;
    callbacks.compute_direction = [&](const unsigned int)
    {
      // Momentum residual = b(V)-Ax; section residual = driving-resistance.
      // G dx-K dV = -r, so the condensed right hand side includes B K^-1 r
      // even for an initial rate that does not equilibrate the section.
      CondensedStokes jacobian {matrix,*section,homogeneous,sim.get_pressure_scaling(),ghosted,work};
      BlockVector rhs(residual);
      section->add_slip_rhs(section->solve_rates(section->balance.residual),rhs);
      correction = 0.;
      const double rhs_norm = rhs.l2_norm();
      AssertThrow(std::isfinite(rhs_norm),ExcNonlinearSolverNoConvergence());
      if (rhs_norm > 0.)
        {
          SolverControl linear_control(parameters.n_cheap_stokes_solver_steps + parameters.n_expensive_stokes_solver_steps,
                                       rhs_norm*parameters.linear_stokes_solver_tolerance);
          linear_control.enable_history_data();
          const SolverControl unused_cheap_control(0,0.);
          const unsigned int old_velocity_iterations = velocity_inverse.n_iterations();
          const unsigned int old_pressure_iterations = pressure_inverse.n_iterations();
          SolverFGMRES<BlockVector> solver(linear_control,
                                           SolverFGMRES<BlockVector>::AdditionalData(parameters.stokes_gmres_restart_length));
          try
            {
              solver.solve(jacobian,correction,rhs,preconditioner);
            }
          catch (const SolverControl::NoConvergence &)
            {
              sim.get_pcout() << "      Condensed Stokes solve failed at residual " << linear_control.last_value()
                              << " after " << linear_control.last_step() << " iterations." << std::endl;
              throw ExcNonlinearSolverNoConvergence();
            }
          sim.get_signals().post_stokes_solver(sim,
                                               pressure_inverse.n_iterations()-old_pressure_iterations,
                                               velocity_inverse.n_iterations()-old_velocity_iterations,
                                               unused_cheap_control,linear_control);
        }

      AssertThrow(std::isfinite(correction.l2_norm()),ExcNonlinearSolverNoConvergence());
      auto recovered = jacobian.section_action(correction);
      for (unsigned int i=0; i<rates.size(); ++i)
        recovered[i] += section->balance.residual[i];
      rate_correction = section->solve_rates(std::move(recovered));
      return true;
    };

    BlockVector trial(x);
    std::vector<double> trial_rates(rates.size());
    std::unique_ptr<FaultStokesCoupling<2>::SectionLinearization> trial_section;
    double trial_bulk = 0.;
    bool stokes_uses_trial_fields = false;
    callbacks.evaluate_trial = [&](const double fraction) -> std::optional<FaultNewton::ConvergenceTest>
    {
      // The Stokes assembly reads its physical fields and projected slip load
      // in place. Construct every trial from the retained iterate and rates.
      trial = x;
      trial.add(fraction,correction);
      for (unsigned int i=0; i<rates.size(); ++i)
        {
          const double rate = rates[i]+fraction*rate_correction[i];
          if (!std::isfinite(rate))
            return std::nullopt;
          trial_rates[i] = std::max(fault.minimum_speed(),rate);
        }
      trial_section.reset();
      stokes_uses_trial_fields = true;
      install_bulk(trial);
      try
        {
          trial_section = std::make_unique<FaultStokesCoupling<2>::SectionLinearization>(fault.linearize_section_balance(iterate,trial_rates));
          fault.set_trial_rates(iterate,trial_rates);
          assemble_rhs();
          trial_bulk = bulk_residual(trial);
          return convergence_test(trial_bulk, trial_section->norm());
        }
      catch (const ExcNonlinearSolverNoConvergence &)
        {
          // An open fault on the trial bulk state can close at a shorter fraction.
          return std::nullopt;
        }
    };

    callbacks.install_next_iterate = [&]()
    {
      x = trial;
      rates.swap(trial_rates);
      section = std::move(trial_section);
      bulk_norm = trial_bulk;
      stokes_uses_trial_fields = false;
    };

    // Allow equality at sufficient decrease and up to twenty-four halvings.
    // With one direction the selected fields stay in the trial storage.
    constexpr FaultNewton::Search search {24, 1, true};
    unsigned int backtracks = 0;
    try
      {
        FaultNewton::iterate(parameters.max_nonlinear_iterations, search, callbacks, backtracks);
      }
    catch (const ExcNonlinearSolverNoConvergence &)
      {
        if (stokes_uses_trial_fields)
          {
            // All fractions failed. Restore the retained mechanical state and
            // its matching load before ASPECT considers this attempt for retry.
            install_bulk(x);
            fault.set_trial_rates(iterate,rates);
            assemble_rhs();
          }
        throw;
      }
    // The outgoing transport stage recovers the mature endpoint from these fields.
    return control;
  }
}
