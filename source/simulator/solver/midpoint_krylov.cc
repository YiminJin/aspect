/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/simulator/solver/midpoint_krylov.h>

#include <aspect/simulator.h>
#include <aspect/simulator/solver/block_stokes_preconditioner.h>

#include <deal.II/lac/block_sparsity_pattern.h>
#include <deal.II/lac/solver_gmres.h>

namespace aspect::GrowingFault
{
  namespace
  {
    using Index = MidpointSystem::Index;
    using Matrix = MidpointSystem::Matrix;
    using StageVector = MidpointSystem::StageVector;
    using Vector = LinearAlgebra::Vector;
    using BlockVector = LinearAlgebra::BlockVector;

    // Store the two strip derivatives on the owners of the physical rows.
    // In particular, the rank that owns one scalar strip resistance never
    // receives a list of all bulk DoFs contributing to that strip.
    Matrix collect_owned_rows(const MidpointSystem &system, const Matrix &local)
    {
      const Index n = system.n, strips = system.angles.size();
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
            const bool strip_test = ij.first >= n;
            const Index row = strip_test ? ij.second : ij.first;
            const Index column = strip_test ? ij.first + strips : ij.second;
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
    void apply_local_inverse_collectively(const MidpointSystem &system,
                                          const Operation      &operation)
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

    // Return a global extremum with ties broken by the physical DoF index.
    // Each rank only scans its owned phase coefficients.
    Index winning_index(const double local_value,
                        const double winning_value,
                        const Index  local_index,
                        const Index  sentinel,
                        const MPI_Comm comm)
    {
      return Utilities::MPI::min(local_value == winning_value ? local_index : sentinel, comm);
    }
  }

  struct internal::CondensedMidpointOperator
  {
    const MidpointSystem &system;
    const MidpointSystem::Evaluation &evaluation;
    const std::vector<IndexSet> partition;
    LinearAlgebra::BlockSparseMatrix bulk;
    LinearAlgebra::SparseMatrix velocity_metric;
    LinearAlgebra::PreconditionILU velocity_inverse;
    Vector pressure_mass_inverse;
    Index datum;
    struct BorderEntry
    {
      Index row, strip;
      double value;
    };
    std::vector<BorderEntry> force_to_bulk, bulk_to_force;
    const double setup_start = MPI_Wtime();
    double setup_seconds;

    CondensedMidpointOperator(const MidpointSystem &s, const MidpointSystem::Evaluation &e)
      : system(s),
        evaluation(e),
        partition {s.owned.get_view(0, s.nv),
                  s.owned.get_view(s.nv, s.phase_begin),
                  s.owned.get_view(s.phase_begin, s.n)
    },
    pressure_mass_inverse(partition[1], s.comm)
    {
      const Matrix entries = collect_owned_rows(s, e.jacobian);
      const Index strips = s.angles.size();
      BlockDynamicSparsityPattern graph(3,3);
      for (unsigned int i = 0; i < 3; ++i)
        for (unsigned int j = 0; j < 3; ++j)
          graph.block(i,j).reinit(partition[i].size(), partition[j].size(), partition[i]);
      graph.collect_sizes();
      for (const auto &[ij, value] : entries)
        if (ij.second < s.n)
          graph.add(ij.first, ij.second);
        else if (ij.second < s.n + strips)
          force_to_bulk.push_back({ij.first, ij.second - s.n, value});
        else
          bulk_to_force.push_back({ij.first, ij.second - s.n - strips, value});
      for (const Index i : s.owned)
        graph.add(i,i);
      bulk.reinit(partition, graph, s.comm);
      velocity_metric.reinit(partition[0], partition[0], graph.block(0,0), s.comm);
      for (const auto &[ij, value] : entries)
        if (ij.second < s.n)
          {
            bulk.set(ij.first, ij.second, value);
            if (ij.first < s.nv && ij.second < s.nv && !s.fixed.count(ij.first) &&
                !s.hanging_nodes.count(ij.first))
              velocity_metric.set(ij.first, ij.second, value);
          }
      Index local_datum = s.n;
      for (const Index i : s.owned)
        {
          if (i < s.nv && (s.fixed.count(i) || s.hanging_nodes.count(i)))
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
      auto mass = s.stage_vector();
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

    BlockVector owned_copy(const StageVector &stage) const
    {
      BlockVector v(partition,system.comm);
      for (const Index i : system.owned)
        v[i] = stage[i];
      v.compress(VectorOperation::insert);
      return v;
    }

    StageVector stage_copy(const BlockVector &v) const
    {
      auto stage = system.stage_vector();
      for (const Index i : system.owned)
        stage[i] = v[i];
      stage.update_ghost_values();
      return stage;
    }

    void apply(BlockVector &dst, const BlockVector &src) const
    {
      bulk.vmult(dst,src);
      // The solved scalar equation has zero residual. Its linearized row
      // C dx + df = 0 gives df = -C dx, so the tangent is A - B C.
      std::vector<double> moments(system.angles.size(),0.);
      for (const auto &entry : bulk_to_force)
        moments[entry.strip] += entry.value * src[entry.row];
      Utilities::MPI::sum(moments, system.comm, moments);
      for (const auto &entry : force_to_bulk)
        dst[entry.row] = static_cast<double>(dst[entry.row]) - entry.value * moments[entry.strip];
      dst.compress(VectorOperation::insert);
    }

    struct CorrectionSolver;
  };

  // Workspace for one frozen linearization. A change of prescribed rows
  // retains the bulk operator, sparsity, velocity ILU and Arnoldi budget.
  struct internal::CondensedMidpointOperator::CorrectionSolver
  {
    explicit CorrectionSolver(const CondensedMidpointOperator &linearization)
      : op(linearization),
        schur_inverse {op.pressure_mass_inverse, op.datum},
        stokes_inverse(constrained_velocity_inverse, schur_inverse, op.bulk.block(0,1))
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

    const CondensedMidpointOperator &op;
    const MidpointSystem &s = op.system;
    const std::vector<IndexSet> &partition = op.partition;
    BlockVector result {partition,s.comm}, masked {partition,s.comm}, load {partition,s.comm};
    BlockVector product {partition,s.comm}, lift {partition,s.comm};
    const BlockVector residual = op.owned_copy(op.evaluation.residual);
    // BlockSchurPreconditioner owns a distributed temporary. Retain it
    // across all prescribed solves and bind the velocity mask for each call.
    Action<Vector> constrained_velocity_inverse;
    const PressureMassInverse schur_inverse;
    using StokesInverse = aspect::internal::BlockSchurPreconditioner<Action<Vector>, PressureMassInverse,
          LinearAlgebra::SparseMatrix, BlockVector>;
    const StokesInverse stokes_inverse;
    LinearAlgebra::SparseMatrix free_phase_metric;
    LinearAlgebra::PreconditionILU phase_inverse;
    unsigned int max_basis, iterations = 0, solves = 0, polishes = 0;
    double physical_scale = 0., largest_true_relative_residual = 0.;
    std::array<double,3> max_free_residual = {};
    static constexpr double relative_tolerance = 8.e-13;
    const double start = MPI_Wtime();

    const BlockVector &solve_prescribed_rows(const std::map<Index,double> &fixed,
                                             const BlockVector            *initial_guess);
    const BlockVector &reaction(const std::map<Index,double> &fixed);
    void report(const bool obstacle) const;
  };

  const BlockVector &
  internal::CondensedMidpointOperator::CorrectionSolver::solve_prescribed_rows(const std::map<Index,double> &fixed,
                                                                               const BlockVector            *initial_guess)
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

    // A pressure test can have a nonzero gradient on a prescribed wall.
    // Zero its contribution in the velocity inverse's Dirichlet rows.
    constrained_velocity_inverse.vmult = [this,&fixed](Vector &dst, const Vector &src)
    {
      masked.block(0) = src;
      for (const auto &[i, bound] : fixed)
        if (i < s.nv)
          masked.block(0)[i] = 0.;
      masked.block(0).compress(VectorOperation::insert);
      apply_local_inverse_collectively(s, [&]()
      {
        op.velocity_inverse.vmult(dst,masked.block(0));
      });
    };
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
    auto bound_mask = s.stage_vector();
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
        // Precondition the free phase coefficients with the positive
        // SIPG-plus-mass metric on the current working set. Its inverse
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
    physical_scale = std::max({scale,product.l2_norm(),masked.l2_norm()});
    result = 0.;
    if (scale > 0.)
      {
        // Normalize before Arnoldi to handle roundoff-sized continuity
        // corrections. Recompute the true residual from the constrained
        // operator; the Krylov estimate alone cannot authorize a step.
        load *= 1./scale;
        product = load;
        double true_norm = 1.;
        if (initial_guess)
          {
            // Changing one obstacle usually leaves a good initial guess.
            // Retain only its free part, and discard a guess worse than zero.
            result = *initial_guess;
            clear_fixed(result);
            result *= 1. / scale;
            constrained_tangent.vmult(product,result);
            product.sadd(-1.,1.,load);
            true_norm = product.l2_norm();
            if (!(true_norm < 1.))
              {
                result = 0.;
                product = load;
                true_norm = 1.;
              }
          }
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

  // Form the physical reaction only when the caller needs it. Blocking a
  // trial never required this additional distributed matrix-vector product.
  const BlockVector &internal::CondensedMidpointOperator::CorrectionSolver::reaction(const std::map<Index,double> &fixed)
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

  void internal::CondensedMidpointOperator::CorrectionSolver::report(const bool obstacle) const
  {
    const double setup = Utilities::MPI::max(op.setup_seconds,s.comm);
    const double solve_time = Utilities::MPI::max(MPI_Wtime()-start,s.comm);
    s.sim.get_pcout() << "   Growing FGMRES iterations " << iterations
                      << (obstacle ? ", active-set passes " : ", prescribed solves ") << solves
                      << ", maximum true relative residual " << largest_true_relative_residual
                      << " (scaled stage rows, required " << relative_tolerance << ")"
                      << ", free residuals [hv,p/G,phase] [" << max_free_residual[0] << ","
                      << max_free_residual[1] << "," << max_free_residual[2] << "]"
                      << ", residual polishes " << polishes << ", setup " << setup << " s, solve " << solve_time << " s" << std::endl;
  }

  MidpointSystem::StageVector
  MidpointKrylov::solve_prescribed_rows(const std::map<Index,double> &prescribed_increments,
                                        StageVector                  *reaction) const
  {
    const auto &s = op->system;
    std::map<Index,double> fixed = prescribed_increments;
    for (const auto &[i, masters] : s.hanging_nodes)
      if (s.owned.is_element(i))
        fixed[i] = 0.;
    internal::CondensedMidpointOperator::CorrectionSolver linear(*op);
    const auto &result = linear.solve_prescribed_rows(fixed,nullptr);
    const auto &gradient = linear.reaction(fixed);
    if (reaction)
      *reaction = op->stage_copy(gradient);
    linear.report(false);
    auto correction = op->stage_copy(result);
    s.distribute_hanging_values(correction);
    return correction;
  }

  MidpointSystem::StageVector
  MidpointSystem::solve_distributed_obstacle(const Evaluation    &evaluation,
                                             const StageVector   &x,
                                             const FreePhaseRows *hint,
                                             FreePhaseRows       *free_rows) const
  {
    const internal::CondensedMidpointOperator tangent(*this,evaluation);
    std::map<Index,double> prescribed;
    for (const Index i : owned)
      if (hanging_nodes.count(i))
        prescribed[i] = 0.;
      else if (fixed.count(i))
        prescribed[i] = fixed.at(i) - x[i];
      else if (i >= phase_begin && (x[i] == lower[i] || x[i] == upper[i])
               && !(hint && lower[i] != upper[i] && hint->count(i)))
        prescribed[i] = 0.;

    internal::CondensedMidpointOperator::CorrectionSolver linear(tangent);
    BlockVector feasible(tangent.partition,comm);
    for (Index pass = 0; pass < 4 * (n - phase_begin) + 20; ++pass)
      {
        const auto &result = linear.solve_prescribed_rows(prescribed,pass > 0 ? &feasible : nullptr);
        double local_alpha = 1.;
        Index local_blocking = n;
        double local_bound = 0.;
        for (const Index j : tangent.partition[2])
          {
            const Index i = phase_begin + j;
            if (prescribed.count(i))
              continue;
            const auto [fraction, bound] = MidpointSystem::blocking_phase_increment(feasible[i], result[i],
                                                                                    lower[i] - x[i], upper[i] - x[i]);
            if (fraction < local_alpha)
              {
                local_alpha = fraction;
                local_blocking = i;
                local_bound = bound;
              }
          }
        const double alpha = Utilities::MPI::min(local_alpha,comm);
        const Index blocking = winning_index(local_alpha,alpha,local_blocking,n,comm);
        if (blocking != n)
          {
            feasible.sadd(1.-alpha,alpha,result);
            if (local_blocking == blocking)
              {
                feasible[blocking] = local_bound;
                prescribed[blocking] = local_bound;
              }
            feasible.compress(VectorOperation::insert);
            continue;
          }

        feasible = result;
        const auto &gradient = linear.reaction(prescribed);
        double local_violation = 1.e-12;
        Index local_release = n;
        for (const auto &[i, bound] : prescribed)
          if (i >= phase_begin && lower[i] != upper[i])
            {
              const bool at_lower = bound == lower[i] - x[i];
              const double violation = MidpointSystem::phase_multiplier_violation(at_lower, gradient[i], mass[i]);
              if (violation > local_violation)
                {
                  local_violation = violation;
                  local_release = i;
                }
            }
        const double largest = Utilities::MPI::max(local_violation,comm);
        const Index release = winning_index(local_violation,largest,local_release,n,comm);
        if (release == n)
          {
            linear.report(true);
            if (free_rows)
              for (const Index j : tangent.partition[2])
                {
                  const Index i = phase_begin+j;
                  if (!prescribed.count(i) && lower[i] != upper[i])
                    free_rows->insert(i);
                }
            StageVector correction = tangent.stage_copy(feasible);
            distribute_hanging_values(correction);
            return correction;
          }
        prescribed.erase(release);
      }
    sim.get_pcout() << "   Growing Krylov exhausted the linear obstacle working-set passes." << std::endl;
    throw ExcNonlinearSolverNoConvergence();
  }

  MidpointKrylov::MidpointKrylov(const MidpointSystem             &system,
                                 const MidpointSystem::Evaluation &evaluation)
    : op(std::make_unique<internal::CondensedMidpointOperator>(system,evaluation))
  {}

  MidpointKrylov::~MidpointKrylov() = default;

  MidpointSystem::StageVector MidpointKrylov::apply(const MidpointSystem::StageVector &direction) const
  {
    auto src = op->owned_copy(direction);
    BlockVector dst(op->partition,op->system.comm);
    op->apply(dst,src);
    return op->stage_copy(dst);
  }

}
