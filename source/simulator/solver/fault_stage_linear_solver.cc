/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/simulator.h>
#include <aspect/simulator/solver/block_stokes_preconditioner.h>
#include <aspect/simulator/solver/fault_stage_krylov.h>

#include <deal.II/lac/block_sparsity_pattern.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_direct.h>

namespace aspect::GrowingFault
{
  namespace
  {
    using Index = CohesiveFaultSystem::Index;
    using PrescribedRows = std::map<Index,double>;

    // Rank-zero bordered linearization [A B; C I] for one prescribed solve.
    class DirectStageCorrection
    {
      public:
        DirectStageCorrection(const CohesiveFaultSystem                      &system,
                              const CohesiveFaultSystem::Evaluation          &evaluation,
                              const std::vector<CohesiveFaultSystem::Matrix> &parts)
          : n(system.n),
            rows(n + system.friction_dofs),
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

        // Elimination includes the border test rows, whose physical load is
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
        // Extra precision keeps cancellation in the border reconstruction from
        // dominating the check for a large resistance and a small free load.
        template <typename Number>
        double check_condensed_residual(const std::vector<Number>   &update,
                                        const PrescribedRows        &prescribed,
                                        CohesiveFaultSystem::Values *reaction,
                                        const ConditionalOStream    &out)
        {
          std::vector<long double> border(rows - n), border_lift(rows - n);
          for (const auto &[ij, value] : entries)
            if (ij.first >= n && ij.second < n)
              {
                border[ij.first-n] -= static_cast<long double>(value) * update[ij.second];
                if (const auto fixed = prescribed.find(ij.second); fixed != prescribed.end())
                  border_lift[ij.first-n] -= static_cast<long double>(value) * fixed->second;
              }
          std::vector<long double> physical(n), lift(n);
          for (Index i = 0; i < n; ++i)
            physical[i] = residual[i];
          for (const auto &[ij, value] : entries)
            if (ij.first < n)
              {
                if (ij.second < n)
                  {
                    physical[ij.first] += static_cast<long double>(value) * update[ij.second];
                    if (const auto fixed = prescribed.find(ij.second); fixed != prescribed.end())
                      lift[ij.first] += static_cast<long double>(value) * fixed->second;
                  }
                else
                  {
                    physical[ij.first] += value * border[ij.second-n];
                    lift[ij.first] += value * border_lift[ij.second-n];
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
          if (relative > CohesiveFaultSystem::prescribed_row_tolerance)
            {
              const double row_budget = CohesiveFaultSystem::prescribed_row_tolerance * (scale > 0. ? scale : 1.);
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
        template <typename Number>
        void refine_condensed_result(std::vector<Number> &update, const PrescribedRows &prescribed)
        {
          direct.vmult(linear_residual, rhs);
          for (Index i = 0; i < n; ++i)
            update[i] += linear_residual[i];
          for (const auto &[i, value] : prescribed)
            update[i] = value;
        }

        const Index n, rows;
        const double G;
        const CohesiveFaultSystem::MidpointVector &residual;
        dealii::Vector<double> result;
        unsigned int factorizations = 0;
        double max_relative_residual = 0.;

      private:
        CohesiveFaultSystem::Matrix entries;
        SparsityPattern sparsity;
        SparseMatrix<double> matrix;
        SparseDirectUMFPACK direct;
        dealii::Vector<double> rhs, linear_residual;
    };

    // Propagate a rank-zero factorization failure before broadcasting fields.
    template <typename Number>
    std::vector<Number>
    solve_direct_correction(const CohesiveFaultSystem             &system,
                            const CohesiveFaultSystem::Evaluation &evaluation,
                            const PrescribedRows                  &owned_increments,
                            CohesiveFaultSystem::MidpointVector   *reaction)
    {
      const double setup_start = MPI_Wtime();
      const auto parts = Utilities::MPI::gather(system.comm, evaluation.jacobian);
      const auto increments = Utilities::MPI::gather(system.comm, owned_increments);
      std::vector<Number> update(system.n);
      CohesiveFaultSystem::Values gradient;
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
            // Test the increment as it will be delivered. Small polishes
            // can fall below a double ulp of a smooth phase correction.
            std::copy_n(direct.result.begin(), system.n, update.begin());
            double final_relative = direct.check_condensed_residual(update, prescribed, reaction ? &gradient : nullptr, system.sim.get_pcout());
            unsigned int refinements = 0;
            while (final_relative > CohesiveFaultSystem::prescribed_row_tolerance && std::isfinite(final_relative) && refinements < 3)
              {
                direct.refine_condensed_result(update, prescribed);
                final_relative = direct.check_condensed_residual(update, prescribed, reaction ? &gradient : nullptr, system.sim.get_pcout());
                ++refinements;
              }
            system.sim.get_pcout() << "   Growing UMFPACK factorizations " << direct.factorizations
                                   << ", prescribed solves 1"
                                   << ", maximum true relative residual " << direct.max_relative_residual
                                   << " (border force scaled by G), final condensed free residual "
                                   << final_relative << ", residual polishes " << refinements << ", setup " << solve_start - setup_start
                                   << " s, solve " << MPI_Wtime() - solve_start << " s" << std::endl;
            AssertThrow(std::isfinite(final_relative) && final_relative <= CohesiveFaultSystem::prescribed_row_tolerance,
                        ExcNonlinearSolverNoConvergence());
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
      if (reaction)
        {
          gradient = Utilities::MPI::broadcast(system.comm, gradient);
          *reaction = system.midpoint_vector();
          for (const Index i : system.owned)
            (*reaction)[i] = gradient[i];
          reaction->update_ghost_values();
        }
      return update;
    }
  }

  std::vector<long double>
  CohesiveFaultSystem::solve_refined_direct_correction(const Evaluation             &evaluation,
                                                       const std::map<Index,double> &prescribed_increments) const
  {
    AssertThrow(!distributed && hanging_nodes.n_constraints()==0,
                ExcMessage("Extended precision increments require a direct solve on a conforming mesh."));
    return solve_direct_correction<long double>(*this, evaluation, prescribed_increments, nullptr);
  }

  CohesiveFaultSystem::MidpointVector
  CohesiveFaultSystem::solve_prescribed_rows(const Evaluation             &evaluation,
                                             const std::map<Index,double> &prescribed_increments,
                                             MidpointVector               *reaction) const
  {
    if (distributed)
      return FaultStageKrylov(*this, evaluation).solve_prescribed_rows(prescribed_increments, reaction);

    const auto update = solve_direct_correction<double>(*this, evaluation, prescribed_increments, reaction);
    auto correction = midpoint_vector();
    for (const Index i : owned)
      correction[i] = update[i];
    distribute_hanging_values(correction);
    return correction;
  }

  namespace
  {
    using Matrix = CohesiveFaultSystem::Matrix;
    using MidpointVector = CohesiveFaultSystem::MidpointVector;
    using Vector = LinearAlgebra::Vector;
    using BlockVector = LinearAlgebra::BlockVector;

    // Store the two border derivatives on the owners of the physical rows.
    // In particular, the rank that owns one scalar border resistance never
    // receives a list of all bulk DoFs contributing to that border.
    Matrix collect_owned_rows(const CohesiveFaultSystem &system, const Matrix &local)
    {
      const Index n = system.n, n_friction_rows = system.friction_dofs;
      IndexSet remote(n);
      for (const auto &[ij, value] : local)
        if (value != 0.)
          {
            const Index row = ij.first < n ? ij.first : ij.second;
            AssertIndexRange(row,n);
            if (!system.owned.is_element(row))
              remote.add_index(row);
          }
      remote.compress();
      const auto owners = Utilities::MPI::compute_index_owner(system.owned, remote, system.comm);
      Matrix owned;
      std::map<unsigned int,Matrix> outgoing;
      for (const auto &[ij, value] : local)
        if (value != 0.)
          {
            // [A B; C I]. Store C^T after the columns of B.
            const bool border_test = ij.first >= n;
            const Index row = border_test ? ij.second : ij.first;
            const Index column = border_test ? ij.first + n_friction_rows : ij.second;
            Matrix &entries = system.owned.is_element(row)
                              ? owned : outgoing[owners[remote.index_within_set(row)]];
            entries[ {row,column}] += value;
          }
      const auto incoming = Utilities::MPI::some_to_some(system.comm, outgoing);
      for (const auto &[rank, entries] : incoming)
        for (const auto &[ij, value] : entries)
          owned[ij] += value;
      return owned;
    }

  }

  namespace internal
  {
    // The constrained matrix and the right preconditioner both need the
    // current working set. Keep their work vectors in the correction solver.
    template <typename Destination>
    struct Action
    {
      std::function<void(Destination &, const Destination &)> vmult;
    };

    // On closed walls sum_i (B u)_i = 0 in the independent pressure basis.
    // Extend the RHS to the omitted pressure test, approximate the Schur
    // inverse by the scaled pressure mass inverse, and restore the datum.
    struct PressureMassInverse
    {
      const Vector &inverse_diagonal;
      Index datum;

      void vmult(Vector &dst, const Vector &src) const
      {
        const IndexSet owned = src.locally_owned_elements();
        const MPI_Comm comm = src.get_mpi_communicator();
        double local_sum = 0.;
        for (const Index i : owned)
          if (i != datum)
            local_sum += src[i];
        const double gauge_rhs = -Utilities::MPI::sum(local_sum, comm);
        const double shift = Utilities::MPI::sum(
                               owned.is_element(datum) ? gauge_rhs * inverse_diagonal[datum] : 0., comm);
        for (const Index i : owned)
          dst[i] = i == datum || inverse_diagonal[i] == 0. ? 0. : src[i] * inverse_diagonal[i] - shift;
        dst.compress(VectorOperation::insert);
      }
    };

  }

  namespace
  {
    // A local subdomain factorization or triangular solve can fail on just
    // one owner. Agree on that failure before any rank enters the next
    // Arnoldi product or norm. The outer simulator may retry the duration.
    template <typename Operation>
    void apply_local_inverse_collectively(const CohesiveFaultSystem &system,
                                          const Operation           &operation)
    {
      std::string error;
      try
        {
          operation();
        }
      catch (const std::exception &failure)
        {
          error = failure.what();
        }
      const auto processes = Utilities::MPI::n_mpi_processes(system.comm);
      const auto failed_rank = Utilities::MPI::min(error.empty() ? processes :
                                                   Utilities::MPI::this_mpi_process(system.comm),
                                                   system.comm);
      if (failed_rank < processes)
        {
          error = Utilities::MPI::broadcast(system.comm, error, failed_rank);
          system.sim.get_pcout() << "   Growing subdomain preconditioner failed on rank "
                                 << failed_rank << ": " << error << std::endl;
          throw ExcNonlinearSolverNoConvergence();
        }
    }
  }

  struct internal::CondensedFaultStageOperator
  {
    const CohesiveFaultSystem &system;
    const CohesiveFaultSystem::Evaluation &evaluation;
    const std::vector<IndexSet> partition;
    LinearAlgebra::BlockSparseMatrix bulk;
    LinearAlgebra::SparseMatrix velocity_metric;
    LinearAlgebra::PreconditionILU velocity_inverse;
    Vector pressure_mass_inverse;
    Index datum;
    struct BorderEntry
    {
      Index row, border;
      double value;
    };
    std::vector<BorderEntry> force_to_bulk, bulk_to_force;
    const double setup_start = MPI_Wtime();
    double setup_seconds;

    CondensedFaultStageOperator(const CohesiveFaultSystem &s, const CohesiveFaultSystem::Evaluation &e)
      : system(s),
        evaluation(e),
        partition {s.owned.get_view(0, s.nv),
                  s.owned.get_view(s.nv, s.phase_begin),
                  s.owned.get_view(s.phase_begin, s.n)
    },
    pressure_mass_inverse(partition[1], s.comm)
    {
      const Matrix entries = collect_owned_rows(s, e.jacobian);
      const Index n_friction_rows = s.friction_dofs;
      BlockDynamicSparsityPattern graph(3,3);
      for (unsigned int i = 0; i < 3; ++i)
        for (unsigned int j = 0; j < 3; ++j)
          graph.block(i,j).reinit(partition[i].size(), partition[j].size(), partition[i]);
      graph.collect_sizes();
      for (const auto &[ij, value] : entries)
        if (ij.second < s.n)
          graph.add(ij.first, ij.second);
        else if (ij.second < s.n + n_friction_rows)
          force_to_bulk.push_back({ij.first, ij.second - s.n, value});
        else
          bulk_to_force.push_back({ij.first, ij.second - s.n - n_friction_rows, value});
      for (const Index i : s.owned)
        graph.add(i,i);
      bulk.reinit(partition, graph, s.comm);
      velocity_metric.reinit(partition[0], partition[0], graph.block(0,0), s.comm);
      for (const auto &[ij, value] : entries)
        if (ij.second < s.n)
          {
            bulk.set(ij.first, ij.second, value);
            if (ij.first < s.nv && ij.second < s.nv && !s.fixed.count(ij.first) &&
                !s.hanging_nodes.is_constrained(ij.first))
              velocity_metric.set(ij.first, ij.second, value);
          }
      Index local_datum = s.n;
      for (const Index i : s.owned)
        {
          if (i < s.nv && (s.fixed.count(i) || s.hanging_nodes.is_constrained(i)))
            velocity_metric.set(i,i,1.);
          if (i >= s.nv && i < s.phase_begin && s.fixed.count(i))
            local_datum = i;
        }
      datum = Utilities::MPI::min(local_datum,s.comm) - s.nv;
      AssertThrow(datum < partition[1].size(), ExcInternalError());
      bulk.compress(VectorOperation::insert);
      velocity_metric.compress(VectorOperation::insert);
      apply_local_inverse_collectively(s, [&]()
      {
        velocity_inverse.initialize(velocity_metric);
      });

      // The stage velocity metric is 2 B eps(v):eps(u). Its Schur mass
      // therefore carries 1/(2 B); pressure is already scaled by G.
      auto mass = s.midpoint_vector();
      for (const auto &[id, cell] : s.cells)
        for (const auto &point : cell.points)
          for (unsigned int j = 0; j < cell.indices.size(); ++j)
            if (cell.indices[j] >= s.nv && cell.indices[j] < s.phase_begin)
              mass[cell.indices[j]] += point.area * point.shapes[j].pressure / (2. * s.B);
      s.finish_assembly(mass);
      for (const Index i : partition[1])
        if (mass[s.nv+i] > 0.)
          pressure_mass_inverse[i] = 1. / mass[s.nv+i];
      pressure_mass_inverse.compress(VectorOperation::insert);

      setup_seconds = MPI_Wtime() - setup_start;
    }

    BlockVector owned_copy(const MidpointVector &ghosted) const
    {
      BlockVector v(partition,system.comm);
      for (const Index i : system.owned)
        v[i] = ghosted[i];
      v.compress(VectorOperation::insert);
      return v;
    }

    MidpointVector ghosted_copy(const BlockVector &v) const
    {
      auto ghosted = system.midpoint_vector();
      for (const Index i : system.owned)
        ghosted[i] = v[i];
      ghosted.update_ghost_values();
      return ghosted;
    }

    void apply(BlockVector &dst, const BlockVector &src) const
    {
      bulk.vmult(dst,src);
      // The solved scalar equation has zero residual. Its linearized row
      // C dx + df = 0 gives df = -C dx, so the tangent is A - B C.
      std::vector<double> moments(system.friction_dofs,0.);
      for (const auto &entry : bulk_to_force)
        moments[entry.border] += entry.value * src[entry.row];
      Utilities::MPI::sum(moments, system.comm, moments);
      for (const auto &entry : force_to_bulk)
        dst[entry.row] = static_cast<double>(dst[entry.row]) - entry.value * moments[entry.border];
      dst.compress(VectorOperation::insert);
    }

    struct CorrectionSolver;
  };

  // Krylov workspace for one frozen linearization and its prescribed rows.
  struct internal::CondensedFaultStageOperator::CorrectionSolver
  {
    explicit CorrectionSolver(const CondensedFaultStageOperator &linearization)
      : op(linearization),
        schur_inverse {op.pressure_mass_inverse, op.datum}
    {
      // FGMRES retains both an orthogonal vector and its preconditioned
      // image for each basis slot. Permit a wider restart only on residual
      // polishing. Target 64 MiB of entries on the largest rank, allowing
      // the three vectors needed for one direction on very large partitions.
      const auto largest_partition = Utilities::MPI::max(s.owned.n_elements(),s.comm);
      constexpr std::size_t basis_bytes = 64u * 1024u * 1024u;
      const std::size_t slots = basis_bytes / (sizeof(double) * largest_partition);
      const std::size_t affordable_directions = slots >= 3 ? (slots-1)/2 : 1;
      max_basis = static_cast<unsigned int>(std::min<std::size_t>({s.n, 700u, affordable_directions}));
    }

    const CondensedFaultStageOperator &op;
    const CohesiveFaultSystem &s = op.system;
    const std::vector<IndexSet> &partition = op.partition;
    BlockVector result {partition,s.comm}, masked {partition,s.comm}, load {partition,s.comm};
    BlockVector product {partition,s.comm}, lift {partition,s.comm};
    const BlockVector residual = op.owned_copy(op.evaluation.residual);
    const PressureMassInverse schur_inverse;
    using StokesInverse = aspect::internal::BlockSchurPreconditioner<Action<Vector>, PressureMassInverse,
          LinearAlgebra::SparseMatrix, BlockVector>;
    LinearAlgebra::SparseMatrix free_phase_metric;
    LinearAlgebra::PreconditionILU phase_inverse;
    unsigned int max_basis, iterations = 0, solves = 0, polishes = 0;
    double physical_scale = 0., largest_true_relative_residual = 0.;
    std::array<double,3> max_free_residual = {};
    static constexpr double relative_tolerance = CohesiveFaultSystem::prescribed_row_tolerance;
    const double start = MPI_Wtime();

    const BlockVector &solve_prescribed_rows(const std::map<Index,double> &fixed);
    const BlockVector &reaction(const std::map<Index,double> &fixed);
    void report() const;
  };

  const BlockVector &
  internal::CondensedFaultStageOperator::CorrectionSolver::solve_prescribed_rows(const std::map<Index,double> &fixed)
  {
    ++solves;
    const auto clear_fixed = [&](BlockVector &v)
    {
      for (const auto &[i, bound] : fixed)
        v[i] = 0.;
      v.compress(VectorOperation::insert);
    };
    const Action<BlockVector> constrained_tangent
    {
      [&](BlockVector &dst, const BlockVector &src)
      {
        masked = src;
        clear_fixed(masked);
        op.apply(dst, masked);
        for (const auto &[i, bound] : fixed)
          dst[i] = src[i];
        dst.compress(VectorOperation::insert);
      }
    };

    // With one local ILU sweep the velocity residual can stall under mesh
    // refinement. Use ASPECT's inexact A-block solve inside flexible
    // GMRES. Check the full correction with the outer true residual.
    const Action<Vector> ilu_sweep
    {
      [&](Vector &dst, const Vector &src)
      {
        apply_local_inverse_collectively(s, [&]()
        {
          op.velocity_inverse.vmult(dst,src);
        });
      }
    };
    // Prescribed rows in the velocity metric are identities. Their columns
    // can still enter free rows, so use the nonsymmetric inner solver.
    const aspect::internal::InverseVelocityBlock<Action<Vector>, Vector, LinearAlgebra::SparseMatrix>
    velocity_solve(op.velocity_metric, ilu_sweep, true, false, 0.05);

    // A pressure test can have a nonzero gradient on a prescribed wall.
    // Zero its contribution in the velocity inverse's Dirichlet rows.
    const Action<Vector> constrained_velocity_inverse
    {
      [&](Vector &dst, const Vector &src)
      {
        masked.block(0) = src;
        for (const auto &[i, bound] : fixed)
          if (i < s.nv)
            masked.block(0)[i] = 0.;
        masked.block(0).compress(VectorOperation::insert);
        apply_local_inverse_collectively(s, [&]()
        {
          velocity_solve.vmult(dst,masked.block(0));
        });
      }
    };
    const StokesInverse stokes_inverse(constrained_velocity_inverse, schur_inverse, op.bulk.block(0,1));
    bool has_free_phase = false;
    const Action<BlockVector> preconditioner
    {
      [&](BlockVector &dst, const BlockVector &src)
      {
        stokes_inverse.vmult(dst,src);
        if (has_free_phase)
          apply_local_inverse_collectively(s, [&]()
          {
            phase_inverse.vmult(dst.block(2),src.block(2));
          });
        for (const auto &[i, bound] : fixed)
          dst[i] = src[i];
        dst.compress(VectorOperation::insert);
      }
    };

    const std::array<unsigned int,3> restart = {{70,280,max_basis}};
    auto bound_mask = s.midpoint_vector();
    Index local_free = partition[2].n_elements();
    for (const auto &[i, value] : fixed)
      if (i >= s.phase_begin)
        {
          bound_mask[i] = 1.;
          --local_free;
        }
    has_free_phase = Utilities::MPI::sum(local_free,s.comm) > 0;
    if (has_free_phase)
      {
        bound_mask.update_ghost_values();
        if (free_phase_metric.m() == 0)
          {
            const Index count = partition[2].size();
            DynamicSparsityPattern graph(count,count,partition[2]);
            for (const auto &[indices, value] : s.fracture.stiffness)
              graph.add(indices.first, indices.second);
            for (const Index i : partition[2])
              graph.add(i,i);
            free_phase_metric.reinit(partition[2],partition[2],graph,s.comm);
          }
        free_phase_metric = 0.;
        for (const auto &[ij, value] : s.fracture.stiffness)
          if (!bound_mask[s.phase_begin+ij.first] && !bound_mask[s.phase_begin+ij.second])
            free_phase_metric.set(ij.first,ij.second,value + (ij.first == ij.second ? s.fracture.mass.at(ij.first) : 0.));
        for (const Index i : partition[2])
          if (bound_mask[s.phase_begin+i])
            free_phase_metric.set(i,i,1.);
        free_phase_metric.compress(VectorOperation::insert);
        // Precondition the free phase coefficients with SIPG plus the positive
        // lumped mass, independently of the crack-density curvature. Its inverse
        // resolves the smooth modes missed by purely diagonal scaling.
        const LinearAlgebra::PreconditionILU::AdditionalData ilu(2);
        apply_local_inverse_collectively(s, [&]()
        {
          phase_inverse.initialize(free_phase_metric,ilu);
        });
      }
    lift = 0.;
    for (const auto &[i, value] : fixed)
      lift[i] = value;
    lift.compress(VectorOperation::insert);
    op.apply(product,lift);
    // Affine wall, gauge and active-bound lifts enter all FREE rows,
    // including the condensed response to a nonzero prescribed motion.
    load.equ(-1.,residual);
    load -= product;
    clear_fixed(load);
    const double scale = load.l2_norm();
    // Use the separate terms in the lifted load as a backward-error
    // scale when a nonzero prescribed increment cancels the residual.
    clear_fixed(product);
    masked = residual;
    clear_fixed(masked);
    const double lift_norm = product.l2_norm(), residual_norm = masked.l2_norm();
    AssertThrow(std::isfinite(scale) && std::isfinite(lift_norm) && std::isfinite(residual_norm),
                ExcNonlinearSolverNoConvergence());
    physical_scale = std::max({scale,lift_norm,residual_norm});
    result = 0.;
    if (scale > 0.)
      {
        // Normalize before Arnoldi to handle roundoff-sized continuity
        // corrections. Recompute the true residual from the constrained
        // operator; the Krylov estimate alone cannot authorize a step.
        load *= 1./scale;
        product = load;
        double true_norm = 1.;
        for (unsigned int refinement = 0; refinement < 3 && true_norm > relative_tolerance;
             ++refinement)
          {
            polishes += (refinement > 0);
            BlockVector correction(partition,s.comm);
            product *= 1./true_norm;
            SolverControl control(700,relative_tolerance * .2);
            const SolverFGMRES<BlockVector>::AdditionalData arnoldi(
              std::min(restart[refinement],max_basis),
              dealii::LinearAlgebra::OrthogonalizationStrategy::modified_gram_schmidt);
            SolverFGMRES<BlockVector> solver(control,arnoldi);
            try
              {
                solver.solve(constrained_tangent,correction,product,preconditioner);
              }
            catch (const SolverControl::NoConvergence &)
              {
                // The independently formed residual below decides success.
              }
            iterations += control.last_step();
            result.add(true_norm,correction);
            constrained_tangent.vmult(product,result);
            product.sadd(-1.,1.,load);
            true_norm = product.l2_norm();
            if (!std::isfinite(true_norm))
              break;
          }
        if (!(true_norm <= relative_tolerance))
          {
            s.sim.get_pcout() << "   Growing Krylov failed on prescribed solve " << solves
                              << ", true relative residual " << true_norm
                              << ", required " << relative_tolerance << std::endl;
            throw ExcNonlinearSolverNoConvergence();
          }
        largest_true_relative_residual = std::max(largest_true_relative_residual,true_norm);
        result *= scale;
      }
    result += lift;

    return result;
  }

  // Reconstruct the unmasked physical reaction and gate the delivered correction.
  const BlockVector &internal::CondensedFaultStageOperator::CorrectionSolver::reaction(const std::map<Index,double> &fixed)
  {
    op.apply(product,result);
    product += residual;
    masked = product;
    for (const auto &[i, bound] : fixed)
      masked[i] = 0.;
    masked.compress(VectorOperation::insert);
    const double free_norm = masked.l2_norm();
    const double relative = physical_scale > 0. ? free_norm / physical_scale : free_norm;
    if (!(relative <= relative_tolerance))
      {
        s.sim.get_pcout() << "   Growing Krylov returned a lifted correction with free-row residual "
                          << relative << ", required " << relative_tolerance << std::endl;
        throw ExcNonlinearSolverNoConvergence();
      }
    largest_true_relative_residual = std::max(largest_true_relative_residual,relative);
    for (unsigned int block = 0; block < 3; ++block)
      max_free_residual[block] = std::max(max_free_residual[block],masked.block(block).l2_norm());

    return product;
  }

  void internal::CondensedFaultStageOperator::CorrectionSolver::report() const
  {
    const double setup = Utilities::MPI::max(op.setup_seconds,s.comm);
    const double solve_time = Utilities::MPI::max(MPI_Wtime()-start,s.comm);
    s.sim.get_pcout() << "   Growing FGMRES iterations " << iterations
                      << ", prescribed solves " << solves
                      << ", maximum true relative residual " << largest_true_relative_residual
                      << " (scaled stage rows, required " << relative_tolerance << ")"
                      << ", free residuals [hv,p/G,phase] [" << max_free_residual[0] << ","
                      << max_free_residual[1] << "," << max_free_residual[2] << "]"
                      << ", residual polishes " << polishes << ", setup " << setup << " s, solve " << solve_time << " s" << std::endl;
  }

  CohesiveFaultSystem::MidpointVector
  FaultStageKrylov::solve_prescribed_rows(const std::map<Index,double> &prescribed_increments,
                                          MidpointVector               *reaction) const
  {
    const auto &s = op->system;
    std::map<Index,double> fixed = prescribed_increments;
    for (const auto &line : s.hanging_nodes.get_lines())
      if (s.owned.is_element(line.index))
        fixed[line.index] = 0.;
    internal::CondensedFaultStageOperator::CorrectionSolver linear(*op);
    const auto &result = linear.solve_prescribed_rows(fixed);
    const auto &gradient = linear.reaction(fixed);
    if (reaction)
      *reaction = op->ghosted_copy(gradient);
    linear.report();
    auto correction = op->ghosted_copy(result);
    s.distribute_hanging_values(correction);
    return correction;
  }

  FaultStageKrylov::FaultStageKrylov(const CohesiveFaultSystem             &system,
                                     const CohesiveFaultSystem::Evaluation &evaluation)
    : op(std::make_unique<internal::CondensedFaultStageOperator>(system,evaluation))
  {}

  FaultStageKrylov::~FaultStageKrylov() = default;

  CohesiveFaultSystem::MidpointVector
  FaultStageKrylov::apply(const CohesiveFaultSystem::MidpointVector &direction) const
  {
    auto src = op->owned_copy(direction);
    BlockVector dst(op->partition,op->system.comm);
    op->apply(dst,src);
    return op->ghosted_copy(dst);
  }
}
