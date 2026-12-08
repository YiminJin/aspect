/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/simulator.h>
#include <aspect/simulator/solver/fault_stage_krylov.h>

#include <deal.II/lac/sparse_direct.h>

namespace aspect::GrowingFault
{
  namespace
  {
    using Index = FaultStageSystem::Index;
    using PrescribedRows = std::map<Index,double>;

    // Rank-zero bordered linearization [A B; C I] for one prescribed solve.
    class DirectStageCorrection
    {
      public:
        DirectStageCorrection(const FaultStageSystem                      &system,
                              const FaultStageSystem::Evaluation          &evaluation,
                              const std::vector<FaultStageSystem::Matrix> &parts)
          : n(system.n),
            rows(n + system.angles.size()),
            G(system.G),
            residual(evaluation.residual),
            result(rows),
            rhs(rows),
            linear_residual(rows)
        {
          for (const auto &part : parts)
            for (const auto &[ij, v] : part)
              entries[ij] += v;
          // Hanging shapes already use their independent masters. Keep the
          // unused global slots invertible until physical reconstruction.
          for (const auto &line : system.hanging_nodes.get_lines())
            entries[ {line.index, line.index}] = 1.;
          for (Index i = n; i < rows; ++i)
            entries[ {i, i}] = 1.;
          DynamicSparsityPattern graph(rows, rows);
          for (const auto &[ij, v] : entries)
            if (v != 0.)
              graph.add(ij.first, ij.second);
          for (Index i = 0; i < rows; ++i)
            graph.add(i, i);
          sparsity.copy_from(graph);
          matrix.reinit(sparsity);
        }

        // Elimination includes the strip test rows, whose physical load is
        // zero. The prescribed lift therefore acts through both A and C.
        void solve_prescribed_rows(const PrescribedRows &prescribed)
        {
          matrix = 0.;
          rhs = 0.;
          for (Index i = 0; i < n; ++i)
            rhs[i] = -residual[i];
          for (const auto &[ij, v] : entries)
            if (v != 0. && !prescribed.count(ij.first))
              {
                const auto column = prescribed.find(ij.second);
                if (column == prescribed.end())
                  matrix.set(ij.first, ij.second, v);
                else
                  rhs[ij.first] -= v * column->second;
              }
          for (const auto &[i, v] : prescribed)
            {
              matrix.set(i, i, 1.);
              rhs[i] = v;
            }
          direct.initialize(matrix);
          direct.vmult(result, rhs);
          ++factorizations;
          for (const auto &[i, value] : prescribed)
            result[i] = value;

          AssertThrow(std::all_of(result.begin(), result.end(), [](const double v)
          {
            return std::isfinite(v);
          }),
          ExcNonlinearSolverNoConvergence());
          matrix.residual(linear_residual, result, rhs);
          // The border row is a resistance increment in Pa. Scale it as p/G.
          double squared_rhs = 0.;
          for (Index i = 0; i < rows; ++i)
            {
              const double scale = i < n ? 1. : G;
              linear_residual[i] /= scale;
              squared_rhs += std::pow(rhs[i] / scale, 2);
            }
          const double true_residual = linear_residual.l2_norm();
          max_relative_residual = std::max(max_relative_residual,
                                           squared_rhs > 0. ? true_residual / std::sqrt(squared_rhs) : true_residual);
        }

        // Evaluate the unmasked r + (A-BC)d and the physical lift separately.
        // Extra precision keeps cancellation in the strip reconstruction from
        // dominating the check for a large resistance and a small free load.
        double check_condensed_residual(const PrescribedRows     &prescribed,
                                        FaultStageSystem::Values  *reaction,
                                        const ConditionalOStream &out)
        {
          std::vector<long double> strip(rows - n), strip_lift(rows - n);
          for (const auto &[ij, value] : entries)
            if (ij.first >= n && ij.second < n)
              {
                strip[ij.first-n] -= static_cast<long double>(value) * result[ij.second];
                if (const auto fixed = prescribed.find(ij.second); fixed != prescribed.end())
                  strip_lift[ij.first-n] -= static_cast<long double>(value) * fixed->second;
              }
          std::vector<long double> physical(n), lift(n);
          for (Index i = 0; i < n; ++i)
            physical[i] = residual[i];
          for (const auto &[ij, value] : entries)
            if (ij.first < n)
              {
                if (ij.second < n)
                  {
                    physical[ij.first] += static_cast<long double>(value) * result[ij.second];
                    if (const auto fixed = prescribed.find(ij.second); fixed != prescribed.end())
                      lift[ij.first] += static_cast<long double>(value) * fixed->second;
                  }
                else
                  {
                    physical[ij.first] += value * strip[ij.second-n];
                    lift[ij.first] += value * strip_lift[ij.second-n];
                  }
              }
          // The same three load norms as the distributed backend account
          // for cancellation of the free residual against an affine lift.
          for (const long double value : physical)
            AssertThrow(std::isfinite(static_cast<double>(value)), ExcNonlinearSolverNoConvergence());
          if (reaction)
            reaction->assign(physical.begin(), physical.end());
          dealii::Vector<double> parent(n), lift_load(n);
          rhs = 0.;
          for (Index i = 0; i < n; ++i)
            if (!prescribed.count(i))
              {
                rhs[i] = -physical[i];
                parent[i] = residual[i];
                lift_load[i] = lift[i];
              }
          double scale = std::max(parent.l2_norm(), lift_load.l2_norm());
          lift_load += parent;
          scale = std::max(scale, lift_load.l2_norm());
          const double error = rhs.l2_norm();
          AssertThrow(std::isfinite(scale) && std::isfinite(error), ExcNonlinearSolverNoConvergence());
          const double relative = scale > 0. ? error / scale : error;
          if (relative > FaultStageSystem::prescribed_row_tolerance)
            {
              const double row_budget = FaultStageSystem::prescribed_row_tolerance * (scale > 0. ? scale : 1.);
              for (Index i = 0; i < n; ++i)
                if (std::abs(physical[i]) > row_budget && !prescribed.count(i))
                  {
                    out << "   First condensed free row exceeding the norm budget: " << i
                        << ", r + (A - BC)d = " << physical[i] << ", budget " << row_budget << std::endl;
                    break;
                  }
            }
          return relative;
        }

        // The homogeneous border on the defect equation gives the condensed
        // correction. Retain the factorization and the original fixed values.
        void refine_condensed_result(const PrescribedRows &prescribed)
        {
          direct.vmult(linear_residual, rhs);
          result += linear_residual;
          for (const auto &[i, value] : prescribed)
            result[i] = value;
        }

        const Index n, rows;
        const double G;
        const FaultStageSystem::StageVector &residual;
        dealii::Vector<double> result;
        unsigned int factorizations = 0;
        double max_relative_residual = 0.;

      private:
        FaultStageSystem::Matrix entries;
        SparsityPattern sparsity;
        SparseMatrix<double> matrix;
        SparseDirectUMFPACK direct;
        dealii::Vector<double> rhs, linear_residual;
    };

    // Propagate a rank-zero factorization failure before broadcasting fields.
    FaultStageSystem::StageVector solve_direct_correction(const FaultStageSystem             &system,
                                                        const FaultStageSystem::Evaluation &evaluation,
                                                        const PrescribedRows             &owned_increments,
                                                        FaultStageSystem::StageVector      *reaction)
    {
      const double setup_start = MPI_Wtime();
      const auto parts = Utilities::MPI::gather(system.comm, evaluation.jacobian);
      const auto increments = Utilities::MPI::gather(system.comm, owned_increments);
      FaultStageSystem::Values update(system.n), gradient;
      std::pair<std::string,bool> failure;
      if (Utilities::MPI::this_mpi_process(system.comm) == 0)
        try
          {
            DirectStageCorrection direct(system, evaluation, parts);
            const double solve_start = MPI_Wtime();
            PrescribedRows prescribed;
            for (const auto &part : increments)
              prescribed.insert(part.begin(), part.end());
            direct.solve_prescribed_rows(prescribed);
            double final_relative = direct.check_condensed_residual(prescribed, reaction ? &gradient : nullptr, system.sim.get_pcout());
            unsigned int refinements = 0;
            while (final_relative > FaultStageSystem::prescribed_row_tolerance && std::isfinite(final_relative) && refinements < 3)
              {
                direct.refine_condensed_result(prescribed);
                final_relative = direct.check_condensed_residual(prescribed, reaction ? &gradient : nullptr, system.sim.get_pcout());
                ++refinements;
              }
            system.sim.get_pcout() << "   Growing UMFPACK factorizations " << direct.factorizations
                                   << ", prescribed solves 1"
                                   << ", maximum true relative residual " << direct.max_relative_residual
                                   << " (border force scaled by G), final condensed free residual "
                                   << final_relative << ", residual polishes " << refinements << ", setup " << solve_start - setup_start
                                   << " s, solve " << MPI_Wtime() - solve_start << " s" << std::endl;
            AssertThrow(std::isfinite(final_relative) && final_relative <= FaultStageSystem::prescribed_row_tolerance,
                        ExcNonlinearSolverNoConvergence());
            std::copy_n(direct.result.begin(), system.n, update.begin());
          }
        catch (const ExcNonlinearSolverNoConvergence &ex)
          {
            failure = {ex.what(), true};
          }
        catch (const SparseDirectUMFPACK::ExcUMFPACKError &ex)
          {
            failure = {ex.what(), true};
          }
        catch (const std::exception &ex)
          {
            failure.first = ex.what();
          }
      failure = Utilities::MPI::broadcast(system.comm, failure);
      if (failure.second)
        {
          system.sim.get_pcout() << "   UMFPACK midpoint solve failed: " << failure.first << std::endl;
          throw ExcNonlinearSolverNoConvergence();
        }
      AssertThrow(failure.first.empty(), ExcMessage("Sparse midpoint correction failed: " + failure.first));
      update = Utilities::MPI::broadcast(system.comm, update);
      auto correction = system.stage_vector();
      for (const Index i : system.owned)
        correction[i] = update[i];
      system.distribute_hanging_values(correction);
      if (reaction)
        {
          gradient = Utilities::MPI::broadcast(system.comm, gradient);
          *reaction = system.stage_vector();
          for (const Index i : system.owned)
            (*reaction)[i] = gradient[i];
          reaction->update_ghost_values();
        }
      return correction;
    }
  }

  FaultStageSystem::StageVector FaultStageSystem::solve_prescribed_rows(const Evaluation             &evaluation,
                                                                    const std::map<Index,double> &prescribed_increments,
                                                                    StageVector                 *reaction) const
  {
    if (distributed)
      return FaultStageKrylov(*this, evaluation).solve_prescribed_rows(prescribed_increments, reaction);

    return solve_direct_correction(*this, evaluation, prescribed_increments, reaction);
  }

}
