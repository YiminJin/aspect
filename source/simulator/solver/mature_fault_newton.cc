/*
  This file is part of ASPECT, distributed under the GNU General Public
  License version 2 or later. See the file LICENSE for details.
*/

#include <aspect/simulator/solver/mature_fault_newton.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/simulator.h>
#include <aspect/simulator/solver/block_stokes_preconditioner.h>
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
      const FaultStokesCoupling<2>::NewtonSystem &section;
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

  FaultStokesCoupling<2> *mature_fault_newton_operator(MaterialModel::Interface<2> &material)
  {
    if (auto *fault = dynamic_cast<MaterialModel::PhaseFieldFault<2> *>(&material))
      return fault->coupled_newton_operator();
    return nullptr;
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
    // Every accepted candidate was assembled with this very same load, so its
    // returned residual can decide convergence without another linear solve.
    const auto bulk_residual = [&](const BlockVector &state)
    {
      apply_bulk(matrix,state,residual);
      residual *= -1.;
      residual.block(0) += assembled_rhs.block(0);
      residual.block(1) += assembled_rhs.block(1);
      constraints.set_zero(residual);
      return residual.l2_norm();
    };
    auto section = std::make_unique<FaultStokesCoupling<2>::NewtonSystem>(fault.linearize_newton(iterate,rates));
    double bulk_norm = bulk_residual(x);
    work = 0.;
    section->add_slip_rhs(section->solve_rates(section->residual),work);
    const double reference = std::max(bulk_norm,work.l2_norm());
    // A balanced, nonzero load limits the accuracy of b-Ax by cancellation.
    const double roundoff = 64.*std::numeric_limits<double>::epsilon();
    const double load_scale = std::hypot(assembled_rhs.block(0).l2_norm(),assembled_rhs.block(1).l2_norm());
    const double bulk_goal = std::max({std::numeric_limits<double>::min(),
                                       parameters.nonlinear_tolerance*reference, roundoff*load_scale
                                      });
    const double section_goal = std::max(roundoff,std::min(1.e-12,parameters.nonlinear_tolerance));
    SolverControl control(parameters.max_nonlinear_iterations,1.);
    while (true)
      {
        const double merit = std::max(bulk_norm/bulk_goal,section->norm()/section_goal);
        sim.get_pcout() << "      Coupled fault Newton " << iteration << ": bulk " << bulk_norm
                        << " (target " << bulk_goal << "), section " << section->norm()
                        << " (target " << section_goal << ")." << std::endl;
        const auto status = control.check(iteration,merit);
        if (status == SolverControl::success)
          return control;
        AssertThrow(status != SolverControl::failure,ExcNonlinearSolverNoConvergence());

        // Momentum residual = b(V)-Ax; section residual = driving-resistance.
        // G dx-K dV = -r, so the condensed right hand side includes B K^-1 r
        // even for an initial rate that does not equilibrate the section.
        CondensedStokes jacobian {matrix,*section,homogeneous,sim.get_pressure_scaling(),ghosted,work};
        BlockVector rhs(residual);
        section->add_slip_rhs(section->solve_rates(section->residual),rhs);
        correction = 0.;
        const double rhs_norm = rhs.l2_norm();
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

        auto recovered = jacobian.section_action(correction);
        for (unsigned int i=0; i<rates.size(); ++i)
          recovered[i] += section->residual[i];
        const auto rate_correction = section->solve_rates(std::move(recovered));
        AssertThrow(std::all_of(rate_correction.begin(),rate_correction.end(),
                                [](const double value) { return std::isfinite(value); }),
                    ExcNonlinearSolverNoConvergence());

        bool improved = false;
        for (double fraction=1.; fraction>=std::ldexp(1.,-24); fraction*=.5)
          {
            BlockVector trial(x);
            trial.add(fraction,correction);
            auto trial_rates = rates;
            // The constrained section solve returned exactly zero increment
            // at every prescribed station, for every line-search fraction.
            for (unsigned int i=0; i<rates.size(); ++i)
              trial_rates[i] = std::max(fault.minimum_speed(), rates[i]+fraction*rate_correction[i]);
            install_bulk(trial);
            try
              {
                auto candidate = std::make_unique<FaultStokesCoupling<2>::NewtonSystem>(fault.linearize_newton(iterate,trial_rates));
                fault.set_newton_rates(iterate,trial_rates);
                assemble_rhs();
                const double trial_bulk = bulk_residual(trial);
                const double trial_merit = std::max(trial_bulk/bulk_goal,candidate->norm()/section_goal);
                if (std::isfinite(trial_merit) && (trial_merit <= 1. || trial_merit <= (1.-1.e-4*fraction)*merit))
                  {
                    x = trial;
                    rates.swap(trial_rates);
                    section.swap(candidate);
                    bulk_norm = trial_bulk;
                    improved = true;
                    break;
                  }
              }
            catch (const ExcNonlinearSolverNoConvergence &)
              {
                // An open fault on the trial bulk state can close at a shorter
                // line-search length. Only admissible candidates can advance.
              }
          }
        AssertThrow(improved,ExcNonlinearSolverNoConvergence());
        ++iteration;
      }
  }
}
