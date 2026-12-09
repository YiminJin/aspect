/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/rheology/curve_rate_state.h>
#include <aspect/time_stepping/step_interval.h>
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/reconstructed_fault/nodal_cohesive_transfer.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/simulator/assemblers/stokes.h>
#include <aspect/phase_field/bernstein_bounds.h>
#include <aspect/material_model/rheology/fault_maxwell.h>
#include <numeric>
#include <aspect/simulator.h>
#include <aspect/gravity_model/interface.h>
#include <aspect/time_stepping/fault_rsf.h>
#include <deal.II/dofs/dof_tools.h>

namespace aspect::GrowingFault
{
  namespace
  {
    // The 2-D displacement has zero out-of-plane strain. Its 3-D deviator
    // includes zz, which contributes to native stress, energy and tangent.
    Stress plane_strain(const SymmetricTensor<2, 2> &d)
    {
      Stress embedded;
      embedded[0][0] = d[0][0];
      embedded[1][1] = d[1][1];
      embedded[0][1] = d[0][1];
      return deviator(embedded);
    }

    // Evaluate both trial and test functions in the conforming Q2/Q1 basis.
    // If x = P y interpolates a hanging DoF from independent coefficients y,
    // the shapes on this cell become N P. The same shapes thus assemble
    // P^T R, P^T J P, both strip borders, and reactions on prescribed masters.
    void apply_hanging_node_interpolation(FaultStageSystem::Cell            &cell,
                                          const AffineConstraints<double> &hanging_nodes)
    {
      const auto is_dependent = [&](const auto row) { return hanging_nodes.is_constrained(row); };
      if (std::none_of(cell.indices.begin(), cell.indices.end(), is_dependent))
        return;

      using Index = FaultStageSystem::Index;
      std::map<Index,std::vector<std::pair<unsigned int,double>>> terms;
      for (unsigned int j = 0; j < cell.indices.size(); ++j)
        {
          const auto *entries = hanging_nodes.get_constraint_entries(cell.indices[j]);
          if (entries == nullptr)
            terms[cell.indices[j]].emplace_back(j, 1.);
          else
            for (const auto &[master, weight] : *entries)
              terms[master].emplace_back(j, weight);
        }

      cell.indices.clear();
      for (const auto &term : terms)
        cell.indices.push_back(term.first);
      for (auto &point : cell.points)
        {
          std::vector<FaultStageSystem::Shape> shapes;
          shapes.reserve(terms.size());
          for (const auto &term : terms)
            {
              auto &shape = shapes.emplace_back();
              for (const auto &[j, weight] : term.second)
                {
                  shape.strain += weight * point.shapes[j].strain;
                  shape.div += weight * point.shapes[j].div;
                  shape.pressure += weight * point.shapes[j].pressure;
                  shape.phase += weight * point.shapes[j].phase;
                }
            }
          point.shapes.swap(shapes);
        }
    }

    void cache_pressure_divergence(FaultStageSystem::Cell       &cell,
                                   const FaultStageSystem::Index nv,
                                   const FaultStageSystem::Index phase_begin)
    {
      for (unsigned int j=0; j<cell.indices.size(); ++j)
        if (cell.indices[j]<nv)
          cell.velocity_shapes.push_back(j);
        else if (cell.indices[j]<phase_begin)
          cell.pressure_shapes.push_back(j);
      std::vector<double> pressures(cell.pressure_shapes.size()), divergences(cell.velocity_shapes.size());
      cell.pressure_divergence.reinit(pressures.size(),divergences.size());
      for (const auto &point : cell.points)
        {
          for (unsigned int p=0; p<pressures.size(); ++p)
            pressures[p] = point.shapes[cell.pressure_shapes[p]].pressure;
          for (unsigned int u=0; u<divergences.size(); ++u)
            divergences[u] = point.shapes[cell.velocity_shapes[u]].div;
          // For x=(h*u,p/G), the native momentum row is R_u/G and the
          // continuity row is h*R_p. Both off-diagonal blocks thus take S=1.
          Assemblers::assemble_pressure_divergence(pressures,divergences,1.,point.area,
                                                   [&](const unsigned int p, const unsigned int u, const double entry, const double)
          {
            cell.pressure_divergence(p,u) += entry;
          });
        }
    }

    // Use the same native cell integral for B and its transpose, including
    // on wall/gauge masters. The linear solver imposes those values later.
    template <typename Operation>
    void for_each_pressure_velocity_entry(const FaultStageSystem::Cell &cell, const Operation &operation)
    {
      for (unsigned int i=0; i<cell.pressure_shapes.size(); ++i)
        for (unsigned int j=0; j<cell.velocity_shapes.size(); ++j)
          {
            const double value = cell.pressure_divergence(i,j);
            if (value != 0.)
              operation(cell.indices[cell.pressure_shapes[i]],cell.indices[cell.velocity_shapes[j]],value);
          }
    }

  }

  void SectionTransfer::add(const unsigned int strip,
                            const double       area_over_length,
                            const double       free_shear_rate,
                            const double       point_mobility)
  {
    free_rate[strip] += area_over_length * free_shear_rate;
    mobility[strip] += area_over_length * point_mobility;
  }

  void SectionTransfer::sum(const MPI_Comm comm)
  {
    Utilities::MPI::sum(free_rate, comm, free_rate);
    Utilities::MPI::sum(mobility, comm, mobility);
  }

  FaultStageSystem::StageVector FaultStageSystem::stage_vector() const
  {
    return StageVector(partitioners);
  }

  void FaultStageSystem::finish_assembly(StageVector &values) const
  {
    if (distributed)
      values.compress(VectorOperation::add);
    else
      {
        // Preserve the small-system reference reduction and its summation
        // order. Full imports and all-row reductions are direct-solver only.
        Values dense(n);
        for (const auto i : relevant)
          dense[i] = values[i];
        Utilities::MPI::sum(dense, comm, dense);
        for (const auto i : owned)
          values[i] = dense[i];
      }
    values.update_ghost_values();
  }

  void FaultStageSystem::distribute_hanging_values(StageVector &values) const
  {
    // deal.II imports the independent masters, including those on a remote
    // rank. Its reconstruction writes the owners; refresh the stage ghosts.
    values.zero_out_ghost_values();
    hanging_nodes.distribute(values);
    values.update_ghost_values();
  }

  void FaultStageSystem::initialize_geometric_constraints()
  {
    hanging_nodes.reinit(owned, relevant);
    if (sim.get_triangulation().has_hanging_nodes())
      {
        const auto &dofs = sim.get_dof_handler();
        AffineConstraints<double> geometric(dofs.locally_owned_dofs(), sim.introspection().index_sets.system_relevant_set);
        DoFTools::make_hanging_node_constraints(dofs, geometric);
        geometric.close();
        // Velocity and pressure have the same indices in both layouts.
        // The selected discontinuous phase block has no geometric lines.
        for (const auto &line : geometric.get_lines())
          if (line.index < phase_begin)
            hanging_nodes.add_constraint(line.index, line.entries, 0.);
        // Only the rank-zero reference matrix needs the remote slave slots.
        if (!distributed)
          hanging_nodes.make_consistent_in_parallel(owned, relevant, comm);
      }
    hanging_nodes.close();
  }

  FaultStageSystem::FaultStageSystem(const SimulatorAccess<2>         &simulator,
                                     const StripMaterialHistory<2>    &m,
                                     const LinearAlgebra::BlockVector &solution)
    : sim(simulator),
      material(m),
      comm(sim.get_mpi_communicator()),
      h(.5 * sim.get_timestep()),
      G(m.maxwell().G),
      B(m.maxwell().relaxation(h)),
      Kf(sim.get_parameters().surface_energy_model.fracture_energy / (sim.get_parameters().surface_energy_model.geometry.normalization()
                                                                      *sim.get_parameters().surface_energy_model.length_scale)),
      field(m.phase_field()),
      phase_block(sim.introspection().block_indices.compositional_fields[field]),
      solution_phase_begin(solution.get_block_indices().block_start(phase_block)),
      nv(solution.block(0).size()),
      phase_begin(nv + solution.block(1).size()),
      n(phase_begin + solution.block(phase_block).size()),
      friction_dofs(prescribed_cohesive_curve(sim) ?
                    prescribed_cohesive_curve(sim)->curve_at(sim.get_time()-h).labels().size() : m.history().sections.size()),
      distributed(sim.get_parameters().use_distributed_growing_fault_solver(n + friction_dofs)),
      owned(n),
      relevant(n),
      fracture(sim, field),
      friction_pressures(prescribed_cohesive_curve(sim) ? SectionPressures() : m.section_pressures())
  {
    AssertThrow(h > 0., ExcMessage("Midpoint mechanics needs a positive stage duration."));
    // Both admissibility bounds depend on this attempt's half-duration and
    // hold on every rank. Let the time-step manager retry from the same parent.
    if (h * G > m.maxwell().eta)
      throw ExcNonlinearSolverNoConvergence();
    const auto &manager = sim.get_timestepping_manager();
    const auto *controller = manager.has_matching_active_plugin<TimeStepping::FaultRSF<2>>() ?
                             &manager.get_matching_active_plugin<TimeStepping::FaultRSF<2>>() : nullptr;
    for (unsigned int k = 0; k < friction_pressures.values.size(); ++k)
      {
        double slip_fraction = std::numeric_limits<double>::infinity();
        if (controller)
          {
            const auto [fraction, distance] = controller->slip_budget(m.friction(), k);
            if (fraction > 0. && std::isfinite(distance))
              slip_fraction = fraction;
          }
        strip_attempts.push_back({h, friction_pressures.values[k], slip_fraction});
        if (!m.friction().admits_strip_attempt(k, strip_attempts.back()))
          {
            sim.get_pcout() << "   Strip " << k << " has no monotonicity certificate at midpoint duration "
                            << h << " s." << std::endl;
            throw ExcNonlinearSolverNoConvergence();
          }
      }
    sim.get_pcout() << "   Growing fault midpoint linear solver: "
                    << (distributed ? "distributed Krylov" : "UMFPACK direct factorization (separate velocity and pressure blocks)")
                    << ", bordered size " << n + friction_dofs
                    << ", MPI ranks " << Utilities::MPI::n_mpi_processes(comm) << std::endl;
    initialize_stage_fields();
    initialize_geometric_constraints();
    impose_stage_constraints();
    cache_native_shapes();
  }

  FaultStageSystem::Index FaultStageSystem::stage_row(const Index solution_row) const
  {
    return solution_row < phase_begin ? solution_row : phase_begin + (solution_row - solution_phase_begin);
  }

  double FaultStageSystem::to_stage_units(const Index row, const double value) const
  {
    if (row < nv)
      return h * value;
    if (row < phase_begin)
      return value / G;
    return value;
  }

  double FaultStageSystem::solution_value(const StageVector &x, const Index row) const
  {
    if (row < nv)
      return x[row] / h;
    if (row < phase_begin)
      return G * x[row];
    return 2. * x[row] - lower[row];
  }

  void FaultStageSystem::initialize_stage_fields()
  {
    const auto &intro = sim.introspection();
    const auto &old = material.incoming_phase_field();
    const std::array<unsigned int, 3> blocks = {{0, 1, phase_block}};
    Index stage_begin = 0;
    for (const unsigned int block : blocks)
      {
        const auto &block_owned = intro.index_sets.system_partitioning[block];
        const IndexSet block_relevant = distributed ? intro.index_sets.system_relevant_partitioning[block] :
                                        complete_index_set(block_owned.size());
        owned.add_indices(block_owned, stage_begin);
        relevant.add_indices(block_relevant, stage_begin);
        partitioners.push_back(std::make_shared<dealii::Utilities::MPI::Partitioner>(block_owned, block_relevant, comm));
        stage_begin += block_owned.size();
      }
    initial = stage_vector();
    for (const unsigned int block : blocks)
      {
        const Index begin = stage_row(old.get_block_indices().block_start(block));
        const double scale = to_stage_units(begin, 1.);
        for (const Index i : intro.index_sets.system_partitioning[block])
          initial[begin + i] = scale * old.block(block)[i];
      }
    initial.update_ghost_values();
    lower = initial;
    upper = initial;
    unsigned int infeasible = 0;
    for (const auto i : intro.index_sets.system_partitioning[phase_block])
      {
        const Index row = phase_begin + i;
        const double growth_limit = .5 * (1. + lower[row]);
        infeasible |= !(lower[row] <= growth_limit);
        upper[row] = material.phase_is_fixed() ? lower[row] : growth_limit;
      }
    AssertThrow(!Utilities::MPI::max(infeasible, comm), ExcMessage("Infeasible incoming Bernstein obstacle in growing fault."));
    upper.update_ghost_values();
    mass = stage_vector();
    for (const auto &[row, value] : fracture.mass)
      mass[phase_begin + row] = value;
    finish_assembly(mass);
  }

  void FaultStageSystem::impose_stage_constraints()
  {
    const auto &intro = sim.introspection();
    const auto constraints = sim.get_stage_stokes_constraints(TimeStepping::StepInterval(sim).midpoint());

    const auto boundary = DoFTools::extract_boundary_dofs(sim.get_dof_handler(), intro.component_masks.velocities);
    unsigned int invalid = 0;
    for (const auto i : boundary)
      if (intro.index_sets.system_partitioning[0].is_element(i))
        invalid |= !constraints.is_constrained(i);
    std::map<Index, double> owned_constraints;
    for (const auto &line : constraints.get_lines())
      {
        if (line.index < phase_begin && hanging_nodes.is_constrained(line.index))
          continue;
        if (line.index < nv && intro.index_sets.system_partitioning[0].is_element(line.index))
          {
            invalid |= !line.entries.empty();
            owned_constraints[line.index] = to_stage_units(line.index, line.inhomogeneity);
          }
        if (line.index >= nv && line.index < phase_begin && intro.index_sets.system_partitioning[1].is_element(line.index - nv))
          {
            invalid |= !line.entries.empty();
            owned_constraints[line.index] = to_stage_units(line.index, line.inhomogeneity);
          }
        if (line.index >= solution_phase_begin && line.index < solution_phase_begin + n - phase_begin)
          invalid = 1;
      }
    AssertThrow(!Utilities::MPI::max(invalid, comm), ExcMessage("Midpoint mechanics requires fully prescribed wall velocity with simple prescribed values, at most one pressure datum and unconstrained DG phase."));
    const auto first_local_datum = owned_constraints.lower_bound(nv);
    const auto n_local_data = static_cast<unsigned int>(std::distance(first_local_datum, owned_constraints.end()));
    const unsigned int n_data = Utilities::MPI::sum(n_local_data, comm);
    AssertThrow(n_data <= 1, ExcMessage("Midpoint fault supports one prescribed physical pressure datum."));
    if (n_data == 0)
      {
        // Pin the smallest independent pressure index, irrespective of its owner.
        Index local_gauge = phase_begin;
        for (const auto i : intro.index_sets.system_partitioning[1])
          if (!hanging_nodes.is_constrained(nv + i))
            {
              local_gauge = nv + i;
              break;
            }
        const Index gauge_index = Utilities::MPI::min(local_gauge, comm);
        AssertThrow(gauge_index < phase_begin, ExcMessage("Midpoint pressure space has no independent gauge coefficient."));
        if (owned.is_element(gauge_index))
          owned_constraints.emplace(gauge_index, 0.);
      }
    const auto datum = owned_constraints.lower_bound(nv);
    const double gauge = Utilities::MPI::sum(datum == owned_constraints.end() ? 0. : initial[datum->first] - datum->second, comm);
    for (const auto i : intro.index_sets.system_partitioning[1])
      initial[nv + i] -= gauge;
    for (const auto &[i, v] : owned_constraints)
      initial[i] = v;
    distribute_hanging_values(initial);
    if (distributed)
      fixed = std::move(owned_constraints);
    else
      for (auto part : Utilities::MPI::all_gather(comm, owned_constraints))
        fixed.merge(part);
  }

  void FaultStageSystem::cache_native_shapes()
  {
    const auto &intro = sim.introspection();
    const auto &fe = sim.get_fe();
    const auto c = intro.component_indices.compositional_fields[field];
    unsigned int nonzero_gravity = 0;
    double flux = 0., flux_scale = 0.;
    const auto *curve = prescribed_cohesive_curve(sim);
    if (curve)
      AssertThrow(material.phase_is_fixed(),ExcMessage("A prescribed cohesive curve needs frozen damage production."));
    else
      for (const auto &s : material.history().sections)
        {
          angles.push_back(s.angle);
          formed.push_back(s.formed);
        }
    eligible.assign(angles.size(), 0);
    std::vector<Index> ids(fe.n_dofs_per_cell());
    for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto &rule = material.native_quadrature(cell->id());
          FEValues<2> values(sim.get_mapping(), fe, rule, update_values | update_gradients | update_JxW_values | update_quadrature_points);
          values.reinit(cell);
          cell->get_dof_indices(ids);
          auto &data = cells[cell->id()];
          std::vector<unsigned int> local;
          for (unsigned int j = 0; j < ids.size(); ++j)
            if (ids[j] < phase_begin || fe.system_to_component_index(j).first == c)
              {
                local.push_back(j);
                data.indices.push_back(stage_row(ids[j]));
              }
          for (unsigned int q = 0; q < rule.size(); ++q)
            {
              const auto &parcel = material.transported_parent(cell->id())[q];
              Sample p {curve ? std::nullopt : std::optional<unsigned int>(material.sections().cells.at(cell->id()).section[q]), values.quadrature_point(q), values.JxW(q), parcel.phase, parcel.accepted_phase, 0., {}};
              nonzero_gravity |= sim.get_gravity_model().gravity_vector(p.position) != Tensor<1, 2>();
              for (const auto j : local)
                {
                  p.shapes.push_back({plane_strain(values[intro.extractors.velocities].symmetric_gradient(j, q)),
                                      values[intro.extractors.velocities].divergence(j, q), values[intro.extractors.pressure].value(j, q),
                                      values.shape_value_component(j, q, c)
                                     });
                  if (ids[j] < nv)
                    {
                      const double term = p.area * p.shapes.back().div * (initial[ids[j]] / h);
                      flux += term;
                      flux_scale += std::abs(term);
                    }
                }
              data.points.push_back(std::move(p));
            }
          if (hanging_nodes.n_constraints() != 0)
            apply_hanging_node_interpolation(data, hanging_nodes);
          cache_pressure_divergence(data,nv,phase_begin);
        }
    const unsigned int gravity_owners = Utilities::MPI::sum(nonzero_gravity, comm);
    AssertThrow(gravity_owners == 0, ExcMessage("Growing fault mechanics requires zero gravity at every native integration point; nonzero on " +
                                                std::to_string(gravity_owners) + " of " + std::to_string(Utilities::MPI::n_mpi_processes(comm)) + " ranks."));
    flux = Utilities::MPI::sum(flux, comm);
    flux_scale = Utilities::MPI::sum(flux_scale, comm);
    // Sum of all Q1 continuity tests is the constant test. Its integral
    // equals the prescribed net wall flux regardless of the interior values.
    AssertThrow(std::abs(flux) <= 1.e-12 * flux_scale, ExcMessage("Incompatible prescribed net velocity flux: " + Utilities::to_string(flux) + " m^2/s."));
  }

  MaterialModel::Rheology::SectionRoot
  FaultStageSystem::solve_strip(const unsigned int id, const double free_rate, const double mobility) const
  {
    // Each rank uses identical reduced mechanical inputs and replicated law
    // history. A missing bracket therefore rejects this attempt on all ranks.
    try
      {
        return material.friction().solve_strip_at_stage(id, free_rate, mobility, strip_attempts[id], friction_work);
      }
    catch (const MaterialModel::Rheology::ExcInadmissibleStrip &exc)
      {
        sim.get_pcout() << "   Midpoint friction rejected strip " << id << " with free rate "
                        << free_rate << " m/s, mobility " << mobility << " m/(Pa s) and dt "
                        << 2.*h << " s: " << exc.what() << std::endl;
        throw ExcNonlinearSolverNoConvergence();
      }
  }

  namespace
  {
    bool finite_tensor(const Stress &tensor)
    {
      for (unsigned int i = 0; i < Stress::n_independent_components; ++i)
        if (!std::isfinite(tensor.access_raw_entry(i)))
          return false;
      return true;
    }
  }

  void FaultStageSystem::evaluate_owned_cells(const std::function<void(const CellId &, const Cell &)> &evaluate) const
  {
    // A configuration error takes precedence if different owners encounter
    // different failures; agree on one reporting rank before broadcasting.
    const auto processes = Utilities::MPI::n_mpi_processes(comm);
    const auto rank = Utilities::MPI::this_mpi_process(comm);
    unsigned int priority = 2 * processes;
    std::string diagnostic;
    for (const auto &[id, cell] : cells)
      {
        try
          {
            evaluate(id, cell);
          }
        catch (const ExcCohesivePhaseDomain &exception)
          {
            priority = processes + rank;
            diagnostic = exception.what();
          }
        catch (const ExcNonlinearSolverNoConvergence &exception)
          {
            priority = processes + rank;
            diagnostic = exception.what();
          }
        catch (const std::exception &exception)
          {
            priority = rank;
            diagnostic = exception.what();
          }
        if (priority < 2 * processes)
          {
            diagnostic = "cell " + id.to_string() + ": " + diagnostic;
            break;
          }
      }
    const auto first = Utilities::MPI::min(priority, comm);
    if (first < 2 * processes)
      {
        const auto owner = first % processes;
        diagnostic = Utilities::MPI::broadcast(comm, diagnostic, owner);
        AssertThrow(first >= processes, ExcMessage("Midpoint point evaluation failed on rank " + std::to_string(owner) + ", " + diagnostic));
        sim.get_pcout() << "   Midpoint trial rejected on rank " << owner << ", " << diagnostic << std::endl;
        throw ExcNonlinearSolverNoConvergence();
      }
  }

  FaultStageSystem::Evaluation FaultStageSystem::assemble_stage(const StageVector &stage_fields,
                                                            const EvaluationMode mode) const
  {
    const bool tangent = mode == EvaluationMode::linearization;
    const bool publish = mode == EvaluationMode::candidate_recovery;
    const auto &maxwell = material.maxwell();
    const auto &parent = material.history();
    const auto *nodal = prescribed_cohesive_curve(sim);
    const auto curve = nodal ? nodal->curve_at(sim.get_time()-h) : MaterialFaultTrace<2>();
    const Stress curve_plane = nodal ? nodal->plane(curve) : Stress();
    const unsigned int n_strips = nodal ? 0 : angles.size();
    std::optional<NodalCohesiveTransfer> nodes;
    if (nodal) nodes.emplace(curve);
    dealii::Vector<double> node_rate, node_force;
    FullMatrix<double> force_derivative;
    std::vector<Stress> planes(n_strips);
    Values lengths(n_strips);
    for (unsigned int k = 0; k < n_strips; ++k)
      {
        planes[k] = material.sections().shear(angles[k]);
        lengths[k] = material.sections().length(k, angles[k]);
      }
    Evaluation evaluation;
    evaluation.residual = stage_vector();
    // Integrate free rates and mobilities with physical area/current length.
    // The root then supplies one signed traction to every point in the strip.
    SectionTransfer transfer(n_strips);
    struct Trial
    {
      Stress strain_increment;
      double phase = 0.;
      MaterialFaultTrace<2>::Projection foot {};
    };
    std::map<CellId, std::vector<Trial>> trials;
    evaluate_owned_cells([&](const CellId &id, const Cell &cell)
    {
      // Pressure now acts through the cached mixed block. Still reject a
      // nonfinite trial on its owning cell before a prescribed row can mask it.
      for (const auto p : cell.pressure_shapes)
        AssertThrow(std::isfinite(stage_fields[cell.indices[p]]), ExcNonlinearSolverNoConvergence());
      auto &states = trials[id];
      for (unsigned int q = 0; q < cell.points.size(); ++q)
        {
          const auto &point = cell.points[q];
          const auto k = point.strip;
          Trial trial;
          trial.phase = point.incoming_phase;
          double divergence = 0.;
          for (unsigned int j = 0; j < cell.indices.size(); ++j)
            {
              const double v = stage_fields[cell.indices[j]];
              trial.strain_increment += v * point.shapes[j].strain;
              divergence += v * point.shapes[j].div;
              if (cell.indices[j] >= phase_begin)
                trial.phase += (v-lower[cell.indices[j]]) * point.shapes[j].phase;
            }
          const auto &incoming = material.transported_parent(id)[q];
          AssertThrow(finite_tensor(incoming.stress) && finite_tensor(incoming.cohesive_strain),
                      ExcMessage("Nonfinite transported parent in midpoint point law."));
          if (nodal) trial.foot = curve.project(point.position);
          const auto free = maxwell.response(incoming, trial.strain_increment, trial.phase, h, nodal ? curve_plane : planes[*k], 0., 0.,
                                             CohesiveMaxwell::ResponseMode::physical);
          AssertThrow(std::isfinite(free.rate) && std::isfinite(free.fraction)
                      && std::isfinite(divergence),
                      ExcNonlinearSolverNoConvergence());
          if (nodes)
            nodes->add(trial.foot,point.area,free.rate,free.fraction/(G*B*h));
          else
            transfer.add(*k, point.area / lengths[*k], free.rate, free.fraction / (G * B * h));
          states.push_back(trial);
        }
    });
    if (nodes)
      {
        nodes->sum(comm);
        if (const auto *rsf=dynamic_cast<const MaterialModel::Rheology::CurveRateState *>(&material.friction()))
          {
            const auto integrate=[&](const dealii::Vector<double> &v,dealii::Vector<double> &Q,FullMatrix<double> &H)
            {
              rsf->integrate(curve,v,h,material.curve_compression(),Q,H);
            };
            if (!nodes->solve_signed_curve(integrate,node_rate,node_force,force_derivative))
              throw ExcNonlinearSolverNoConvergence();
          }
        else
          {
            const auto impedance=material.friction().linear_impedance();
            AssertThrow(impedance,ExcMessage("A prescribed cohesive curve requires a signed curve law."));
            const double eta=*impedance;
            force_derivative=nodes->inverse_rate_operator(eta);
            node_rate.reinit(nodes->mass.m());
            force_derivative.vmult(node_rate,nodes->load);
            node_force=node_rate;
            node_force*=eta;
            force_derivative*=eta;
          }
      }
    else transfer.sum(comm);
    for (unsigned int k = 0; k < n_strips; ++k)
      {
        AssertThrow(std::isfinite(transfer.free_rate[k]) && std::isfinite(transfer.mobility[k]), ExcNonlinearSolverNoConvergence());
        const auto root = solve_strip(k, transfer.free_rate[k], transfer.mobility[k]);
        AssertThrow(std::isfinite(root.rate) && std::isfinite(root.resistance) && std::isfinite(root.slope),
                    ExcNonlinearSolverNoConvergence());
        evaluation.roots.push_back(root);
      }
    // In exact arithmetic the weighted sum of the returned point rates is V.
    // In cold creep even the rounding error of the scalar resistance can be
    // much larger than V/M. Recover that low part of the traction before
    // forming the native endpoint tensors and shear inventories.
    Values traction_remainder(n_strips);
    long double signed_work_roundoff = 0.;
    if (publish && !nodal)
      {
        std::vector<long double> native_rate(n_strips), magnitude(n_strips);
        std::vector<unsigned int> count(n_strips);
        evaluate_owned_cells([&](const CellId &id, const Cell &cell)
        {
          for (unsigned int q = 0; q < cell.points.size(); ++q)
            {
              const auto &point = cell.points[q];
              const auto k = point.strip.value();
              const auto &trial = trials.at(id)[q];
              const auto &old = material.transported_parent(id)[q];
              const auto &root = evaluation.roots[k];
              const auto response = maxwell.response(old, trial.strain_increment, trial.phase, h, planes[k], root.resistance,
                                                     0., CohesiveMaxwell::ResponseMode::physical);
              const long double weight = point.area / lengths[k];
              native_rate[k] += weight * response.rate;
              magnitude[k] += weight * (std::abs(response.rate) + 2.*std::abs(root.resistance) * response.fraction / (G * B * h)
                                        + 4.*std::abs(old.cohesive_strain * planes[k]) / h);
              ++count[k];
            }
        });
        Utilities::MPI::sum(native_rate, comm, native_rate);
        Utilities::MPI::sum(magnitude, comm, magnitude);
        Utilities::MPI::sum(count, comm, count);
        for (unsigned int k = 0; k < n_strips; ++k)
          {
            const long double defect = evaluation.roots[k].rate - native_rate[k];
            // n positive-weight additions, plus the 32-epsilon root certificate.
            const long double budget = (64. + 4.*count[k]) * std::numeric_limits<double>::epsilon()
                                       * (magnitude[k] + std::abs(evaluation.roots[k].rate));
            AssertThrow(std::isfinite(defect) && std::isfinite(budget) && std::abs(defect) <= budget, ExcMessage("Native transfer disagrees with the signed section root."));
            // Convert the native rate reconstruction budget to signed work
            // (J/m). Include summation of the point work over the whole mesh.
            signed_work_roundoff += 2.*h * lengths[k] * std::abs(evaluation.roots[k].resistance)
                                    * (magnitude[k] + std::abs(evaluation.roots[k].rate));
            if (transfer.mobility[k] > 0.)
              traction_remainder[k] = defect / transfer.mobility[k];
          }
        const auto points = std::accumulate(count.begin(), count.end(), types::global_dof_index(0));
        signed_work_roundoff *= (64. + 4.*points) * std::numeric_limits<double>::epsilon();
      }
    std::vector<unsigned int> admitted(n_strips, 0);
    unsigned int detached = 0;
    if (publish)
      {
        evaluation.candidate.sections = parent.sections;
        if (!friction_pressures.stations.empty())
          evaluation.candidate.friction_pressures = friction_pressures;
      }
    evaluate_owned_cells([&](const CellId &id, const Cell &cell)
    {
      const auto &states = trials.at(id);
      const auto &history = parent.cells.at(id);
      const unsigned int size = cell.indices.size();
      FullMatrix<double> block(tangent ? size : 0, tangent ? size : 0);
      std::vector<double> slip_load(size), slip_test(size);
      for_each_pressure_velocity_entry(cell,[&](const Index p, const Index u, const double entry)
      {
        evaluation.residual[p] += entry * stage_fields[u];
        evaluation.residual[u] += entry * stage_fields[p];
        if (tangent)
          {
            evaluation.jacobian[ {p,u}] += entry;
            evaluation.jacobian[ {u,p}] += entry;
          }
      });
      for (unsigned int q = 0; q < cell.points.size(); ++q)
        {
          const auto &point = cell.points[q];
          const auto k = point.strip;
          const auto &slip_plane = nodal ? curve_plane : planes[*k];
          const auto &trial = states[q];
          const auto &accepted = history[q];
          const auto &old = material.transported_parent(id)[q];
          const auto &foot=trial.foot;
          const double f = !nodal ? evaluation.roots[*k].resistance :
                           (foot.active ? foot.interpolate(node_force[foot.first_vertex],node_force[foot.first_vertex+1]) : 0.);
          const auto response = maxwell.response(old, trial.strain_increment, trial.phase, h, slip_plane, f,
                                                 nodal ? 0. : traction_remainder[*k], tangent ? CohesiveMaxwell::ResponseMode::linearized
                                                 : CohesiveMaxwell::ResponseMode::physical);
          if (publish)
            {
              // The converged stage lies halfway between the transported parcel
              // and the candidate endpoint for both native tensors.
              using MaterialModel::Rheology::MaxwellStageCoefficients;
              PointHistory endpoint_state {{
                  MaxwellStageCoefficients::endpoint(old.stress, response.stress),
                  MaxwellStageCoefficients::endpoint(old.cohesive_strain, response.cohesive_strain)
                },
                old.signed_shear + 2.*h * response.rate, old.absolute_shear + 2.*h *std::abs(response.rate)
              };
              AssertThrow(std::isfinite(accepted.signed_shear) && std::isfinite(accepted.absolute_shear),
                          ExcMessage("Nonfinite shear inventory in accepted material history."));
              AssertThrow(finite_tensor(endpoint_state.stress) && finite_tensor(endpoint_state.cohesive_strain)
                          && std::isfinite(endpoint_state.signed_shear) && std::isfinite(endpoint_state.absolute_shear),
                          ExcNonlinearSolverNoConvergence());
              evaluation.candidate.cells[id].push_back(endpoint_state);
              if (!nodal)
                {
                  admitted[*k] |= (formed[*k] || eligible[*k]) && trial.phase > 0.;
                  detached |= !formed[*k] && !eligible[*k] && (endpoint_state.absolute_shear != 0. || endpoint_state.cohesive_strain.norm() != 0.);
                }
              // An inadmissible immutable phase is a history/input error. An
              // inadmissible trial endpoint below remains a recoverable failure.
              try
                {
                  physical_phase(point.incoming_phase);
                }
              catch (const ExcCohesivePhaseDomain &exception)
                {
                  AssertThrow(false, ExcMessage(std::string("Invalid accepted phase: ") + exception.what()));
                }
              const double phase1 = 2.*trial.phase - point.incoming_phase;
              const double cohesive = maxwell.cohesive_energy(endpoint_state.cohesive_strain, phase1);
              const double incoming_cohesive = maxwell.cohesive_energy(old.cohesive_strain, point.incoming_phase);
              const double change = cohesive - incoming_cohesive;
              // Compare storage at each tensor's own phase before local production.
              const double transport = point.area * ((old.stress - accepted.stress) * (old.stress + accepted.stress) / (4.*G)
                                                     + (incoming_cohesive - maxwell.cohesive_energy(accepted.cohesive_strain, point.accepted_phase)));
              auto &b = evaluation.ledger;
              b.bulk += point.area * (endpoint_state.stress * endpoint_state.stress) / (4.*G);
              b.cohesive += point.area * cohesive;
              b.transport_energy += transport;
              b.storage_change += transport + point.area * ((endpoint_state.stress * endpoint_state.stress - old.stress * old.stress) / (4.*G) + change);
              b.bulk_loss += point.area * 2.*h * (response.stress * response.stress) / (2.*maxwell.eta);
              const auto reaction = 2.*maxwell.degradation(trial.phase).locked_fraction() * response.force * slip_plane;
              b.cohesive_loss += point.area * 2.*h * G / maxwell.eta * (reaction * response.cohesive_strain);
              b.adjoint_defect += point.area * 2.*h * f * response.rate;
              b.compliance_remainder += point.area * (reaction * (endpoint_state.cohesive_strain - old.cohesive_strain) - change - response.driving * (phase1 - point.incoming_phase));
            }
          for (unsigned int j = 0; j < size; ++j)
            {
              const auto &v = point.shapes[j];
              const auto row = cell.indices[j];
              double &entry = evaluation.residual[row];
              if (row < nv)
                {
                  // z=h*u and momentum/G give viscosity B in the cell action.
                  // Both strains are 3-D deviators, so their product already
                  // includes the plane-strain -div(v)*div(z)/3 correction.
                  const double intact = Assemblers::viscous_strain_rate_work(B, v.strain, trial.strain_increment);
                  const double parent_load = (B/G) * (old.stress * v.strain);
                  entry = std::fma(point.area, intact + parent_load, entry);
                  // Accumulate this weak load directly. Subtracting two
                  // prestressed total tensors can erase a small slip force.
                  slip_test[j] = -2. * (slip_plane * v.strain);
                  slip_load[j] = std::fma(point.area * response.slip_strain, slip_test[j], slip_load[j]);
                }
              else if (row >= phase_begin)
                entry = std::fma(point.area, -v.phase * response.driving / Kf, entry);
            }
          if (!tangent)
            continue;
          const auto resistance_derivative = maxwell.derivative(response, {}, 0., h, slip_plane, 1.);
          for (unsigned int j = 0; j < size; ++j)
            {
              const auto &v = point.shapes[j];
              const auto row = cell.indices[j];
              if (row >= nv && row < phase_begin)
                continue;
              const auto field_derivative = maxwell.derivative(response, v.strain, v.phase, h, slip_plane, 0.);
              // The last row represents df = condensed slope * integral(dw|f).
              // Its Schur complement is the cross-cell, cross-rank derivative.
              const double force_column = point.area * (slip_test[j] * resistance_derivative.slip_strain - v.phase * resistance_derivative.driving / Kf);
              if (nodes)
                {
                  if (foot.active)
                    {
                      // Apply the implicit force derivative to integral N dr|f dA, including the
                      // variation of native mobility in dr|f. The border diagonal is I.
                      const unsigned int l=foot.first_vertex;
                      evaluation.jacobian[ {row,n+l}]+=(1.-foot.xi)*force_column;
                      evaluation.jacobian[ {row,n+l+1}]+=foot.xi*force_column;
                      for (unsigned int a=0; a<node_rate.size(); ++a)
                        evaluation.jacobian[ {n+a,row}]-=foot.interpolate(force_derivative(a,l),force_derivative(a,l+1))*point.area*field_derivative.rate;
                    }
                }
              else
                {
                  evaluation.jacobian[ {n + *k, row}] -= evaluation.roots[*k].slope * point.area / lengths[*k] * field_derivative.rate;
                  evaluation.jacobian[ {row, n + *k}] += force_column;
                }
              for (unsigned int i = 0; i < size; ++i)
                {
                  const auto &test = point.shapes[i];
                  if (cell.indices[i] < nv)
                    {
                      const double intact = Assemblers::viscous_strain_rate_work(B, test.strain, v.strain);
                      block(i, j) += point.area * std::fma(slip_test[i], field_derivative.slip_strain, intact);
                    }
                  else if (cell.indices[i] >= phase_begin)
                    block(i, j) -= point.area * (test.phase * field_derivative.driving / Kf);
                }
            }
        }
      for (const auto j : cell.velocity_shapes)
        evaluation.residual[cell.indices[j]] += slip_load[j];
      if (tangent)
        for (unsigned int i = 0; i < size; ++i)
          for (unsigned int j = 0; j < size; ++j)
            if (block(i, j) != 0.)
              evaluation.jacobian[ {cell.indices[i], cell.indices[j]}] += block(i, j);
    });
    const auto endpoint = [&](const Index i)
    {
      return 2.*stage_fields[i] - lower[i];
    };
    fracture.add_residual_and_tangent(stage_fields.block(2), evaluation.residual.block(2),
                                      tangent ? &evaluation.jacobian : nullptr, phase_begin);
    if (publish)
      {
        const auto incoming = [&](const Index i)
        {
          return lower.block(2)[i];
        };
        const auto accepted = [&](const Index i)
        {
          return sim.get_old_solution().block(phase_block)[i];
        };
        double incoming_energy = 0., transported = 0.;
        fracture.add_energy_and_change(incoming, accepted, Kf, incoming_energy, transported);
        evaluation.ledger.transport_energy += transported;
        evaluation.ledger.storage_change += transported;
        fracture.add_energy_and_change([&](const Index i)
        {
          return endpoint(phase_begin + i);
        }, incoming,
        Kf, evaluation.ledger.fracture, evaluation.ledger.storage_change);
      }
    finish_assembly(evaluation.residual);
    // A direct factorization imports all rows. The distributed solve
    // counts each physical row exactly once, on its owner.
    const IndexSet &norm_rows = distributed ? owned : relevant;
    double squared = 0.;
    for (const auto i : norm_rows)
      if (i < phase_begin)
        {
          if (!fixed.count(i))
            squared += evaluation.residual[i] * evaluation.residual[i];
        }
      else
        {
          const double projected = PhaseField::projected_gradient(stage_fields[i], evaluation.residual[i],
                                                                  mass[i], lower[i], upper[i]);
          if (std::isfinite(evaluation.residual[i]) && std::isfinite(projected))
            evaluation.ledger.kkt = std::max(evaluation.ledger.kkt, std::abs(projected));
          else
            evaluation.ledger.kkt = std::numeric_limits<double>::infinity();
        }
    evaluation.ledger.mechanical = std::sqrt(distributed ? Utilities::MPI::sum(squared, comm) : squared);
    if (distributed)
      evaluation.ledger.kkt = Utilities::MPI::max(evaluation.ledger.kkt, comm);
    if (publish)
      {
        AssertThrow(!Utilities::MPI::max(detached, comm), ExcMessage("Detached exterior cohesive history requires a formation law."));
        if (!nodal) Utilities::MPI::max(admitted, comm, admitted);
        auto &b = evaluation.ledger;
        for (auto *v :
             {
               &b.bulk, &b.cohesive, &b.transport_energy, &b.storage_change, &b.bulk_loss, &b.cohesive_loss, &b.adjoint_defect, &b.compliance_remainder, &b.fracture
             })
          *v = Utilities::MPI::sum(*v, comm);
        for (unsigned int k = 0; k < n_strips; ++k)
          {
            auto &s = evaluation.candidate.sections[k];
            s.angle = angles[k];
            s.formed = formed[k] || admitted[k];
            s.rate = evaluation.roots[k].rate;
            s.resistance = evaluation.roots[k].resistance;
            s.slip += 2.*h * s.rate;
            AssertThrow(std::isfinite(s.angle) && std::isfinite(s.slip), ExcNonlinearSolverNoConvergence());
            b.friction_work += 2.*h * lengths[k] * s.rate * s.resistance;
          }
        if (nodes)
          {
            dealii::Vector<double> moments(node_rate.size());
            nodes->mass.vmult(moments,node_rate);
            b.friction_work=2.*h*(node_force*moments);
            signed_work_roundoff=1.e-11*std::max(1.e-12,std::abs(b.friction_work));
            auto &endpoint = evaluation.candidate;
            endpoint.vertex_rates.assign(node_rate.begin(), node_rate.end());
            endpoint.vertex_tractions.assign(node_force.begin(), node_force.end());
            endpoint.vertex_slip = parent.vertex_slip;
            for (unsigned int i=0; i<node_rate.size(); ++i)
              endpoint.vertex_slip[i] += 2.*h*node_rate[i];
            evaluation.nodal_rates=node_rate;
            for (const auto &label:curve.labels())
              evaluation.nodal_stations.push_back(label.position);
          }
        b.adjoint_defect -= b.friction_work;
        AssertThrow(std::isfinite(b.adjoint_defect) && std::isfinite(signed_work_roundoff)
                    && std::abs(b.adjoint_defect) <= signed_work_roundoff,
                    ExcMessage("Native friction work disagrees with signed strip work at the returned midpoint."));
        for (const auto &[i, v] : fixed)
          if (i < nv) b.prescribed_velocity_work += 2.*G * v * evaluation.residual[i];
        for (const auto i : norm_rows)
          if (i >= phase_begin)
            b.phase_work += Kf * (endpoint(i) - lower[i]) * evaluation.residual[i];
        if (distributed)
          {
            b.prescribed_velocity_work = Utilities::MPI::sum(b.prescribed_velocity_work, comm);
            b.phase_work = Utilities::MPI::sum(b.phase_work, comm);
          }
        for (const double value :
        {
          b.bulk, b.cohesive, b.fracture, b.prescribed_velocity_work, b.bulk_loss, b.cohesive_loss,
                  b.friction_work, b.compliance_remainder, b.phase_work, b.storage_change, b.transport_energy
        })
        AssertThrow(std::isfinite(value), ExcNonlinearSolverNoConvergence());
        evaluation.candidate.step = parent.step + 1;
        evaluation.candidate.time = sim.get_time();
      }
    return evaluation;
  }

  void FaultStageSystem::restore_continuity(StageVector &x) const
  {
    Evaluation projection;
    projection.residual = stage_vector();
    // The midpoint wall values are already imposed on x. Measure the actual
    // weak divergence in every independent Q1 pressure row, including the
    // omitted gauge row. Its integration scale uses the unsigned terms of
    // the same mapped integral, before their cancellation.
    const auto assemble_continuity_residual = [&](StageVector &residual, const char *stage)
    {
      auto scale = stage_vector();
      residual = 0.;
      for (const auto &[id, cell] : cells)
        {
          for_each_pressure_velocity_entry(cell,[&](const Index p, const Index u, const double entry)
          {
            residual[p] += entry * x[u];
          });
          for (const auto &point : cell.points)
            {
              double absolute_sum = 0.;
              for (const auto j : cell.velocity_shapes)
                absolute_sum += std::abs(point.shapes[j].div * x[cell.indices[j]]);
              for (const auto i : cell.pressure_shapes)
                scale[cell.indices[i]] += std::abs(point.area * point.shapes[i].pressure) * absolute_sum;
            }
        }
      finish_assembly(residual);
      finish_assembly(scale);
      const double norm = residual.block(1).l2_norm();
      const double terms = scale.block(1).l2_norm();
      AssertThrow(std::isfinite(norm) && std::isfinite(terms), ExcMessage("Nonfinite midpoint continuity integral."));
      sim.get_pcout() << "   Midpoint continuity " << stage << " projection: residual " << norm
                      << " m^2, unsigned assembly scale " << terms << " m^2." << std::endl;
      // Allow roundoff from the Q2 divergence, quadrature and shared-row sums.
      return norm <= 64. * std::numeric_limits<double>::epsilon() * terms;
    };
    // An auxiliary Krylov correction relative to a roundoff-sized load can
    // fail its true-residual test even for a solenoidal displacement. Keep
    // the small direct reference solve and the full Newton tests unchanged.
    if (assemble_continuity_residual(projection.residual, "before") && distributed)
      return;

    for (const auto &[id, cell] : cells)
      {
        const unsigned int size = cell.indices.size();
        FullMatrix<double> block(size, size);
        for_each_pressure_velocity_entry(cell,[&](const Index p, const Index u, const double entry)
        {
          projection.jacobian[ {p,u}] += entry;
          projection.jacobian[ {u,p}] += entry;
        });
        for (const auto &p : cell.points)
          {
            for (const auto i : cell.velocity_shapes)
              {
                const auto &v = p.shapes[i];
                for (const auto j : cell.velocity_shapes)
                  {
                    const auto &u = p.shapes[j];
                    // 3-D deviatoric product plus div-div/3 recovers
                    // the full symmetric gradient of the Stokes metric.
                    block(i, j) += p.area * (2.*B * (v.strain * u.strain + v.div * u.div / 3.));
                  }
              }
          }
        for (unsigned int i = 0; i < size; ++i)
          for (unsigned int j = 0; j < size; ++j)
            if (block(i, j) != 0.)
              projection.jacobian[ {cell.indices[i], cell.indices[j]}] += block(i, j);
      }
    std::map<Index,double> prescribed;
    for (const Index i : owned)
      if (i >= phase_begin)
        prescribed[i] = 0.;
      else if (const auto wall_or_gauge = fixed.find(i); wall_or_gauge != fixed.end())
        prescribed[i] = wall_or_gauge->second - x[i];
    const auto delta = solve_prescribed_rows(projection, prescribed);
    for (const Index i : owned)
      if (i < phase_begin)
        x[i] += delta[i];
    x.update_ghost_values();
    // Report the projection defect; the coupled physical residual controls acceptance.
    (void)assemble_continuity_residual(projection.residual, "after");
  }

  void FaultStageSystem::use_phase_search_metric(Evaluation &e) const
  {
    // Keep the coupled mechanics tangent and replace the physical phase rows
    // by the same SIPG plus lumped mass used for the projected correction.
    for (auto it = e.jacobian.begin(); it != e.jacobian.end();)
      if (it->first.first >= phase_begin && it->first.first < n)
        it = e.jacobian.erase(it);
      else ++it;
    for (const auto &[ij, value] : fracture.stiffness)
      e.jacobian[ {phase_begin + ij.first, phase_begin + ij.second}] += value;
    for (const auto &[i, value] : fracture.mass)
      e.jacobian[ {phase_begin + i, phase_begin + i}] += value;
  }

  void FaultStageSystem::write_candidate_fields(const StageVector          &x,
                                              LinearAlgebra::BlockVector &solution) const
  {
    const auto &intro = sim.introspection();
    const auto c = intro.component_indices.compositional_fields[field];
    std::vector<Index> ids(sim.get_fe().n_dofs_per_cell());
    unsigned int invalid = 0;
    for (const Index i : owned)
      invalid |= !std::isfinite(solution_value(x, i));
    for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          cell->get_dof_indices(ids);
          PhaseField::BernsteinPatch<2> patch;
          for (unsigned int j = 0; j < patch.size(); ++j)
            {
              const auto i = stage_row(ids[sim.get_fe().component_to_system_index(c, j)]);
              patch[j] = solution_value(x, i);
              invalid |= x[i] < lower[i] || x[i] > upper[i];
            }
          const auto bounds = PhaseField::enclosure<2>(patch);
          const double tolerance = 128.*std::numeric_limits<double>::epsilon();
          invalid |= !(bounds.first >= -tolerance && bounds.second <= 1. + tolerance);
        }
    AssertThrow(!Utilities::MPI::max(invalid, comm), ExcMessage("Midpoint field conversion produced a nonfinite value or violated endpoint phase bounds or irreversibility."));
    for (const unsigned int block :
    {
      0u, 1u, phase_block
    })
    {
      LinearAlgebra::Vector values(intro.index_sets.system_partitioning[block], comm);
      const Index begin = solution.get_block_indices().block_start(block);
      for (const auto j : values.locally_owned_elements())
        values[j] = solution_value(x, stage_row(begin + j));
      values.compress(VectorOperation::insert);
      solution.block(block) = values;
    }
  }

}
