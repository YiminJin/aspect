/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/time_stepping/step_interval.h>
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/simulator/assemblers/stokes.h>
#include <aspect/phase_field/bernstein_bounds.h>
#include <aspect/material_model/rheology/fault_maxwell.h>
#include <aspect/simulator.h>
#include <aspect/gravity_model/interface.h>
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
    // P^T R, P^T J P, both curve borders, and reactions on prescribed masters.
    void apply_hanging_node_interpolation(CohesiveFaultSystem::Cell       &cell,
                                          const AffineConstraints<double> &hanging_nodes)
    {
      const auto is_dependent = [&](const auto row)
      {
        return hanging_nodes.is_constrained(row);
      };
      if (std::none_of(cell.indices.begin(), cell.indices.end(), is_dependent))
        return;

      using Index = CohesiveFaultSystem::Index;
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
          std::vector<CohesiveFaultSystem::Shape> shapes;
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

    void cache_pressure_divergence(CohesiveFaultSystem::Cell        &cell,
                                   const CohesiveFaultSystem::Index nv,
                                   const CohesiveFaultSystem::Index phase_begin)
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
    void for_each_pressure_velocity_entry(const CohesiveFaultSystem::Cell &cell, const Operation &operation)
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

  CohesiveFaultSystem::MidpointVector CohesiveFaultSystem::midpoint_vector() const
  {
    return MidpointVector(partitioners);
  }

  void CohesiveFaultSystem::finish_assembly(MidpointVector &values) const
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

  void CohesiveFaultSystem::distribute_hanging_values(MidpointVector &values) const
  {
    // deal.II imports the independent masters, including those on a remote
    // rank. Its reconstruction writes the owners; refresh the stage ghosts.
    values.zero_out_ghost_values();
    hanging_nodes.distribute(values);
    values.update_ghost_values();
  }

  void CohesiveFaultSystem::initialize_geometric_constraints()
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

  CohesiveFaultSystem::CohesiveFaultSystem(const SimulatorAccess<2>         &simulator,
                                           const CohesiveCurveHistory<2>    &m,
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
      friction_dofs(m.stationary_layout() ? m.stationary_layout()->rule.cuts.size() : m.history().vertex_rates.size()),
      distributed(sim.get_parameters().use_distributed_growing_fault_solver(n + friction_dofs)),
      owned(n),
      relevant(n),
      fracture(sim, field)
  {
    AssertThrow(h > 0., ExcMessage("Midpoint mechanics needs a positive stage duration."));
    if (h * G > m.maxwell().eta)
      throw ExcNonlinearSolverNoConvergence();
    sim.get_pcout() << "   Growing fault midpoint linear solver: "
                    << (distributed ? "distributed Krylov" : "UMFPACK direct factorization (separate velocity and pressure blocks)")
                    << ", bordered size " << n + friction_dofs
                    << ", MPI ranks " << Utilities::MPI::n_mpi_processes(comm) << std::endl;
    initialize_midpoint_fields();
    initialize_geometric_constraints();
    impose_midpoint_constraints();
    cache_native_shapes();
    if (material.stationary_layout())
      cache_cut_shapes();
  }

  CohesiveFaultSystem::Index CohesiveFaultSystem::stage_row(const Index solution_row) const
  {
    return solution_row < phase_begin ? solution_row : phase_begin + (solution_row - solution_phase_begin);
  }

  double CohesiveFaultSystem::to_stage_units(const Index row, const double value) const
  {
    if (row < nv)
      return h * value;
    if (row < phase_begin)
      return value / G;
    return value;
  }

  double CohesiveFaultSystem::solution_value(const MidpointVector &fields, const Index row) const
  {
    if (row < nv)
      return fields[row] / h;
    if (row < phase_begin)
      return G * fields[row];
    if (material.stationary_layout() && material.stationary_layout()->band.seed)
      return fields[row]; // Already the separately equilibrated endpoint.
    return 2. * fields[row] - lower[row];
  }

  void CohesiveFaultSystem::initialize_midpoint_fields()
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
    initial_fields = midpoint_vector();
    for (const unsigned int block : blocks)
      {
        const Index begin = stage_row(old.get_block_indices().block_start(block));
        const double scale = to_stage_units(begin, 1.);
        for (const Index i : intro.index_sets.system_partitioning[block])
          initial_fields[begin + i] = scale * old.block(block)[i];
      }
    if (material.stationary_layout())
      {
        // A new step, including a retry, starts at zero displacement
        // increment with the accepted endpoint pressure as its guess.
        initial_fields.block(0)=0.;
        std::vector<Index> ids(sim.get_fe().n_dofs_per_cell());
        for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              cell->get_dof_indices(ids);
              const auto &parent=material.history().stationary->cells.at(cell->id());
              unsigned int j=0;
              for (const auto row : ids)
                if (row<phase_begin)
                  {
                    if (row>=nv && owned.is_element(row))
                      initial_fields[row]=parent.fields.at(j);
                    ++j;
                  }
            }
      }
    initial_fields.update_ghost_values();
    lower = initial_fields;
    upper = initial_fields;
    unsigned int infeasible = 0;
    for (const auto i : intro.index_sets.system_partitioning[phase_block])
      {
        const Index row = phase_begin + i;
        const double growth_limit = material.stationary_layout() && material.stationary_layout()->band.seed ? 1. : .5 * (1. + lower[row]);
        infeasible |= !(lower[row] <= growth_limit);
        upper[row] = material.phase_is_fixed() ? lower[row] : growth_limit;
      }
    AssertThrow(!Utilities::MPI::max(infeasible, comm), ExcMessage("Infeasible incoming Bernstein obstacle in growing fault."));
    upper.update_ghost_values();
    mass = midpoint_vector();
    for (const auto &[row, value] : fracture.mass)
      mass[phase_begin + row] = value;
    finish_assembly(mass);
  }

  void CohesiveFaultSystem::impose_midpoint_constraints()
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
    if (material.stationary_layout())
      {
        for (const auto &[row,value] : owned_constraints)
          invalid |= (!material.stationary_layout()->band.seed || row>=nv) && value!=0.;
        AssertThrow(!Utilities::MPI::max(invalid,comm),
                    ExcMessage("Stationary elastic cuts require homogeneous walls and zero pressure datum."));
      }
    const auto first_local_datum = owned_constraints.lower_bound(nv);
    const auto n_local_data = static_cast<unsigned int>(std::distance(first_local_datum, owned_constraints.end()));
    const unsigned int n_data = Utilities::MPI::sum(n_local_data, comm);
    AssertThrow(n_data <= 1, ExcMessage("Midpoint fault supports one prescribed physical pressure datum."));
    if (n_data == 0)
      {
        Index local_gauge = phase_begin;
        if (const auto *layout=material.stationary_layout())
          {
            // Keep the same physical Q1 pressure datum after repartition.
            const Point<2> origin(layout->lines[0].front(),layout->lines[1].front());
            for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
              if (cell->is_locally_owned() && cell->vertex(0)==origin)
                {
                  std::vector<Index> ids(sim.get_fe().n_dofs_per_cell());
                  cell->get_dof_indices(ids);
                  local_gauge=ids[sim.get_fe().component_to_system_index(intro.component_indices.pressure,0)];
                }
          }
        else
          // Pin the smallest independent pressure index, irrespective of its owner.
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
    const double gauge = Utilities::MPI::sum(datum == owned_constraints.end() ? 0. : initial_fields[datum->first] - datum->second, comm);
    for (const auto i : intro.index_sets.system_partitioning[1])
      initial_fields[nv + i] -= gauge;
    for (const auto &[i, v] : owned_constraints)
      initial_fields[i] = v;
    distribute_hanging_values(initial_fields);
    if (distributed)
      fixed = std::move(owned_constraints);
    else
      for (auto part : Utilities::MPI::all_gather(comm, owned_constraints))
        fixed.merge(part);
  }

  void CohesiveFaultSystem::cache_native_shapes()
  {
    const auto &intro = sim.introspection();
    const auto &fe = sim.get_fe();
    const auto c = intro.component_indices.compositional_fields[field];
    unsigned int nonzero_gravity = 0;
    unsigned int invalid_force = 0;
    double flux = 0., flux_scale = 0.;
    std::vector<Index> ids(fe.n_dofs_per_cell());
    for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          Quadrature<2> panels;
          const auto layout=material.stationary_layout();
          if (layout && layout->band.seed)
            {
              std::vector<Point<2>> points;
              std::vector<double> weights;
              const QGauss<1> normal(8);
              const double width=cell->vertex(1)[0]-cell->vertex(0)[0];
              for (const auto &sample : layout->samples.at(cell->id()))
                if (sample.index%4==0)
                  for (unsigned int q=0; q<normal.size(); ++q)
                    {
                      points.emplace_back(sample.unit[0],normal.point(q)[0]);
                      weights.push_back(layout->rule.cuts[sample.cut].ds/width*normal.weight(q));
                    }
              panels=Quadrature<2>(points,weights);
            }
          const auto &rule = panels.size() ? panels : material.native_quadrature(cell->id());
          FEValues<2> values(sim.get_mapping(), fe, rule, update_values | update_gradients | update_JxW_values | update_quadrature_points);
          values.reinit(cell);
          cell->get_dof_indices(ids);
          auto &data = cells[cell->id()];
          std::vector<unsigned int> local;
          for (unsigned int j = 0; j < ids.size(); ++j)
            if (ids[j] < phase_begin || (!material.stationary_layout() && fe.system_to_component_index(j).first == c))
              {
                local.push_back(j);
                data.indices.push_back(stage_row(ids[j]));
              }
          if (layout)
            {
              data.midpoint_load.resize(local.size());
              data.endpoint_load.resize(local.size());
              data.initial_load.resize(local.size());
              data.elasticity.reinit(local.size(),local.size());
            }
          for (unsigned int q = 0; q < rule.size(); ++q)
            {
              Sample p {values.quadrature_point(q), values.JxW(q), 0., 0., {}};
              if (!material.stationary_layout())
                {
                  const auto &parcel = material.transported_parent(cell->id())[q];
                  p.incoming_phase=parcel.phase;
                  p.accepted_phase=parcel.accepted_phase;
                }
              nonzero_gravity |= sim.get_gravity_model().gravity_vector(p.position) != Tensor<1, 2>();
              for (const auto j : local)
                {
                  p.shapes.push_back({plane_strain(values[intro.extractors.velocities].symmetric_gradient(j, q)),
                                      values[intro.extractors.velocities].divergence(j, q), values[intro.extractors.pressure].value(j, q),
                                      values.shape_value_component(j, q, c)
                                     });
                  if (ids[j] < nv)
                    {
                      const double term = p.area * p.shapes.back().div * (initial_fields[ids[j]] / h);
                      flux += term;
                      flux_scale += std::abs(term);
                    }
                }
              if (layout)
                {
                  // Sample the force and its test function in the very same
                  // whole-cell rule. Its point ordering need not be QGauss's.
                  const auto stage=layout->band.body_force(p.position,sim.get_time()-h);
                  const auto end=layout->band.body_force(p.position,sim.get_time());
                  if (layout->band.seed)
                    invalid_force |= stage.norm_square()!=0 || end.norm_square()!=0;
                  invalid_force |= !(std::isfinite(stage.norm_square()) && std::isfinite(end.norm_square()));
                  for (unsigned int i=0; i<local.size(); ++i)
                    if (data.indices[i]<nv)
                      {
                        const auto &test=p.shapes[i].strain;
                        const auto value=values[intro.extractors.velocities].value(local[i],q);
                        data.midpoint_load[i]+=p.area*(stage*value)/G;
                        data.endpoint_load[i]+=p.area*(end*value)/G;
                        // Solved sections carry a nonconstant native stress.
                        // Their reference load uses the fitted shear tests.
                        if (!layout->band.section)
                          data.initial_load[i]+=p.area*(2.*layout->band.initial_shear/G)*(layout->plane*test);
                        for (unsigned int j=0; j<local.size(); ++j)
                          if (data.indices[j]<nv)
                            data.elasticity(i,j)+=p.area*Assemblers::viscous_strain_rate_work(B,test,p.shapes[j].strain);
                      }
                }
              data.points.push_back(std::move(p));
            }
          if (hanging_nodes.n_constraints() != 0)
            apply_hanging_node_interpolation(data, hanging_nodes);
          cache_pressure_divergence(data,nv,phase_begin);
        }
    if (material.stationary_layout())
      AssertThrow(!Utilities::MPI::max(invalid_force,comm),ExcMessage("Stationary body force must be finite and zero with a finite seed."));
    const unsigned int gravity_owners = Utilities::MPI::sum(nonzero_gravity, comm);
    AssertThrow(gravity_owners == 0, ExcMessage("Growing fault mechanics requires zero gravity at every native integration point; nonzero on " +
                                                std::to_string(gravity_owners) + " of " + std::to_string(Utilities::MPI::n_mpi_processes(comm)) + " ranks."));
    flux = Utilities::MPI::sum(flux, comm);
    flux_scale = Utilities::MPI::sum(flux_scale, comm);
    // Sum of all Q1 continuity tests is the constant test. Its integral
    // equals the prescribed net wall flux regardless of the interior values.
    AssertThrow(std::abs(flux) <= 1.e-12 * flux_scale, ExcMessage("Incompatible prescribed net velocity flux: " + Utilities::to_string(flux) + " m^2/s."));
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

  void CohesiveFaultSystem::evaluate_owned_cells(const std::function<void(const CellId &, const Cell &)> &evaluate) const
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

  void CohesiveFaultSystem::assemble_pressure(const Cell &cell, const MidpointVector &fields,
                                              const bool tangent, Evaluation &evaluation) const
  {
    for_each_pressure_velocity_entry(cell,[&](const Index p, const Index u, const double entry)
    {
      evaluation.residual[p] += entry * fields[u];
      evaluation.residual[u] += entry * fields[p];
      if (tangent)
        {
          evaluation.jacobian[ {p,u}] += entry;
          evaluation.jacobian[ {u,p}] += entry;
        }
    });
  }

  CohesiveFaultSystem::Evaluation
  CohesiveFaultSystem::assemble(const MidpointVector &fields, const EvaluationMode mode) const
  {
    Evaluation evaluation;
    evaluation.residual = midpoint_vector();
    if (material.stationary_layout())
      {
        assemble_stationary(fields,mode,evaluation);
        finish_residual(fields,evaluation);
        return evaluation;
      }

    const auto curve = material.curve_at(sim.get_time()-h);
    const Stress slip_plane = PrescribedCohesiveCurve::plane(curve);
    NodalCohesiveTransfer transfer(curve);

    const auto trials = gather_bulk_contributions(fields, curve, slip_plane, transfer);
    const auto solution = solve_curve_balance(curve, transfer);
    assemble_bulk_response(fields, mode, slip_plane, trials, solution, evaluation);
    finish_residual(fields, evaluation);
    if (mode == EvaluationMode::endpoint_recovery)
      finish_endpoint_recovery(fields, curve, transfer, solution, evaluation);
    return evaluation;
  }

  CohesiveFaultSystem::CellTrials
  CohesiveFaultSystem::gather_bulk_contributions(const MidpointVector        &fields,
                                                 const MaterialFaultTrace<2> &curve,
                                                 const Stress                &slip_plane,
                                                 NodalCohesiveTransfer       &transfer) const
  {
    const auto &maxwell = material.maxwell();
    CellTrials trials;
    evaluate_owned_cells([&](const CellId &id, const Cell &cell)
    {
      // Pressure now acts through the cached mixed block. Still reject a
      // nonfinite trial on its owning cell before a prescribed row can mask it.
      for (const auto p : cell.pressure_shapes)
        AssertThrow(std::isfinite(fields[cell.indices[p]]), ExcNonlinearSolverNoConvergence());
      auto &states = trials[id];
      for (unsigned int q = 0; q < cell.points.size(); ++q)
        {
          const auto &point = cell.points[q];
          PointTrial trial;
          trial.phase = point.incoming_phase;
          double divergence = 0.;
          for (unsigned int j = 0; j < cell.indices.size(); ++j)
            {
              const double v = fields[cell.indices[j]];
              trial.strain_increment += v * point.shapes[j].strain;
              divergence += v * point.shapes[j].div;
              if (cell.indices[j] >= phase_begin)
                trial.phase += (v-lower[cell.indices[j]]) * point.shapes[j].phase;
            }
          const auto &incoming = material.transported_parent(id)[q];
          AssertThrow(finite_tensor(incoming.stress) && finite_tensor(incoming.cohesive_strain),
                      ExcMessage("Nonfinite transported parent in midpoint point law."));
          trial.foot = curve.project(point.position);
          const auto free = maxwell.response(incoming, trial.strain_increment, trial.phase, h, slip_plane, 0.,
                                             CohesiveMaxwell::ResponseMode::physical);
          AssertThrow(std::isfinite(free.rate) && std::isfinite(free.fraction)
                      && std::isfinite(divergence),
                      ExcNonlinearSolverNoConvergence());
          transfer.add(trial.foot,point.area,free.rate,free.fraction/(G*B*h));
          states.push_back(trial);
        }
    });
    // Sum the free shear moments and mobility once across the owned cells.
    transfer.sum(comm);
    return trials;
  }

  CohesiveFaultSystem::CurveSolution
  CohesiveFaultSystem::solve_curve_balance(const MaterialFaultTrace<2> &curve,
                                           const NodalCohesiveTransfer &transfer) const
  {
    // Eliminate the vertex rates V and tractions f from M V + K f = b
    // and M f = Q(V). The field Jacobian needs the implicit traction response.
    CurveSolution solution;
    const auto &law = material.friction();
    if (const auto impedance = law.linear_impedance())
      {
        const double eta = *impedance;
        solution.traction_derivative = transfer.inverse_rate_operator(eta);
        solution.rates.reinit(transfer.mass.m());
        solution.traction_derivative.vmult(solution.rates, transfer.load);
        solution.tractions = solution.rates;
        solution.tractions *= eta;
        solution.traction_derivative *= eta;
      }
    else
      {
        const auto integrate = [&](const dealii::Vector<double> &rates,
                                   dealii::Vector<double>       &moments,
                                   FullMatrix<double>           &tangent)
        {
          NodalCohesiveTransfer::integrate_resistance(curve, law, rates, h, material.curve_compression(), moments, tangent);
        };
        if (!transfer.solve_signed_curve(integrate, solution.rates, solution.tractions, solution.traction_derivative))
          throw ExcNonlinearSolverNoConvergence();
      }
    return solution;
  }

  void CohesiveFaultSystem::assemble_bulk_response(const MidpointVector &fields,
                                                   const EvaluationMode mode,
                                                   const Stress         &slip_plane,
                                                   const CellTrials     &trials,
                                                   const CurveSolution  &solution,
                                                   Evaluation           &evaluation) const
  {
    const bool tangent = mode == EvaluationMode::linearization;
    const bool recover = mode == EvaluationMode::endpoint_recovery;
    const auto &maxwell = material.maxwell();
    const auto &parent = material.history();
    evaluate_owned_cells([&](const CellId &id, const Cell &cell)
    {
      const auto &states = trials.at(id);
      const auto &history = parent.cells.at(id);
      const unsigned int size = cell.indices.size();
      FullMatrix<double> block(tangent ? size : 0, tangent ? size : 0);
      std::vector<double> slip_load(size), slip_test(size);
      assemble_pressure(cell,fields,tangent,evaluation);
      for (unsigned int q = 0; q < cell.points.size(); ++q)
        {
          const auto &point = cell.points[q];
          const auto &trial = states[q];
          const auto &accepted = history[q];
          const auto &old = material.transported_parent(id)[q];
          const auto &foot=trial.foot;
          const double f = foot.active ? foot.interpolate(solution.tractions) : 0.;
          const auto response = maxwell.response(old, trial.strain_increment, trial.phase, h, slip_plane, f,
                                                 tangent ? CohesiveMaxwell::ResponseMode::linearized
                                                 : CohesiveMaxwell::ResponseMode::physical);
          if (recover)
            {
              // The converged midpoint lies halfway between the transported parcel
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
              evaluation.trial_history.cells[id].push_back(endpoint_state);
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
              auto &b = evaluation.step_diagnostics;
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
              if (foot.active)
                {
                  // Apply the implicit force derivative to integral N dr|f dA, including the
                  // variation of native mobility in dr|f. The border diagonal is I.
                  const unsigned int l=foot.first_vertex;
                  const auto weights=foot.shape_values();
                  for (unsigned int b=0; b<2; ++b)
                    evaluation.jacobian[ {row,n+l+b}]+=weights[b]*force_column;
                  for (unsigned int a=0; a<solution.rates.size(); ++a)
                    evaluation.jacobian[ {n+a,row}]-=foot.interpolate(solution.traction_derivative(a,l),solution.traction_derivative(a,l+1))*point.area*field_derivative.rate;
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
    fracture.add_residual_and_tangent(fields.block(2), evaluation.residual.block(2),
                                      tangent ? &evaluation.jacobian : nullptr, phase_begin);
    if (recover)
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
        evaluation.step_diagnostics.transport_energy += transported;
        evaluation.step_diagnostics.storage_change += transported;
        fracture.add_energy_and_change([&](const Index i)
        {
          return solution_value(fields, phase_begin + i);
        }, incoming,
        Kf, evaluation.step_diagnostics.fracture, evaluation.step_diagnostics.storage_change);
      }
  }

  void CohesiveFaultSystem::finish_residual(const MidpointVector &fields, Evaluation &evaluation) const
  {
    finish_assembly(evaluation.residual);
    auto &diagnostics = evaluation.step_diagnostics;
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
          const double projected = PhaseField::projected_gradient(fields[i], evaluation.residual[i],
                                                                  mass[i], lower[i], upper[i]);
          if (std::isfinite(evaluation.residual[i]) && std::isfinite(projected))
            diagnostics.kkt = std::max(diagnostics.kkt, std::abs(projected));
          else
            diagnostics.kkt = std::numeric_limits<double>::infinity();
        }
    diagnostics.mechanical = std::sqrt(distributed ? Utilities::MPI::sum(squared, comm) : squared);
    if (distributed)
      diagnostics.kkt = Utilities::MPI::max(diagnostics.kkt, comm);
  }

  void CohesiveFaultSystem::finish_endpoint_recovery(const MidpointVector        &fields,
                                                     const MaterialFaultTrace<2> &curve,
                                                     const NodalCohesiveTransfer &transfer,
                                                     const CurveSolution         &solution,
                                                     Evaluation                  &evaluation) const
  {
    const auto &parent = material.history();
    const IndexSet &norm_rows = distributed ? owned : relevant;
    auto &b = evaluation.step_diagnostics;
    for (auto *v :
         {
           &b.bulk, &b.cohesive, &b.transport_energy, &b.storage_change, &b.bulk_loss, &b.cohesive_loss, &b.adjoint_defect, &b.compliance_remainder, &b.fracture
         })
      *v = Utilities::MPI::sum(*v, comm);
    dealii::Vector<double> moments(solution.rates.size());
    transfer.mass.vmult(moments,solution.rates);
    b.friction_work=2.*h*(solution.tractions*moments);
    const double signed_work_roundoff=1.e-11*std::max(1.e-12,std::abs(b.friction_work));
    auto &curve_history = evaluation.trial_history;
    curve_history.vertex_rates.assign(solution.rates.begin(), solution.rates.end());
    curve_history.vertex_tractions.assign(solution.tractions.begin(), solution.tractions.end());
    curve_history.vertex_slip = parent.vertex_slip;
    for (unsigned int i=0; i<solution.rates.size(); ++i)
      curve_history.vertex_slip[i] += 2.*h*solution.rates[i];
    evaluation.nodal_rates=solution.rates;
    for (const auto &label:curve.labels())
      evaluation.nodal_stations.push_back(label.position);
    b.adjoint_defect -= b.friction_work;
    AssertThrow(std::isfinite(b.adjoint_defect) && std::isfinite(signed_work_roundoff)
                && std::abs(b.adjoint_defect) <= signed_work_roundoff,
                ExcMessage("Native friction work disagrees with signed curve work at the returned midpoint."));
    for (const auto &[i, v] : fixed)
      if (i < nv) b.prescribed_velocity_work += 2.*G * v * evaluation.residual[i];
    for (const auto i : norm_rows)
      if (i >= phase_begin)
        b.phase_work += Kf * (solution_value(fields, i) - lower[i]) * evaluation.residual[i];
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
    evaluation.trial_history.step = parent.step + 1;
    evaluation.trial_history.time = sim.get_time();
  }

  void CohesiveFaultSystem::restore_continuity(MidpointVector &fields) const
  {
    Evaluation projection;
    projection.residual = midpoint_vector();
    // The fields already satisfy the midpoint wall values. Measure the actual
    // weak divergence in every independent Q1 pressure row, including the
    // omitted gauge row. Its integration scale uses the unsigned terms of
    // the same mapped integral, before their cancellation.
    const auto assemble_continuity_residual = [&](MidpointVector &residual, const char *stage)
    {
      auto scale = midpoint_vector();
      residual = 0.;
      for (const auto &[id, cell] : cells)
        {
          for_each_pressure_velocity_entry(cell,[&](const Index p, const Index u, const double entry)
          {
            residual[p] += entry * fields[u];
          });
          for (const auto &point : cell.points)
            {
              double absolute_sum = 0.;
              for (const auto j : cell.velocity_shapes)
                absolute_sum += std::abs(point.shapes[j].div * fields[cell.indices[j]]);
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
        prescribed[i] = wall_or_gauge->second - fields[i];
    const auto delta = solve_prescribed_rows(projection, prescribed);
    for (const Index i : owned)
      if (i < phase_begin)
        fields[i] += delta[i];
    fields.update_ghost_values();
    // Report the projection defect; the coupled physical residual controls acceptance.
    (void)assemble_continuity_residual(projection.residual, "after");
  }

  void CohesiveFaultSystem::use_phase_search_metric(Evaluation &e) const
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

  void CohesiveFaultSystem::write_trial_solution(const MidpointVector       &fields,
                                                 LinearAlgebra::BlockVector &solution) const
  {
    const auto &intro = sim.introspection();
    const auto c = intro.component_indices.compositional_fields[field];
    std::vector<Index> ids(sim.get_fe().n_dofs_per_cell());
    unsigned int invalid = 0;
    for (const Index i : owned)
      invalid |= !std::isfinite(solution_value(fields, i));
    for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          cell->get_dof_indices(ids);
          PhaseField::BernsteinPatch<2> patch;
          for (unsigned int j = 0; j < patch.size(); ++j)
            {
              const auto i = stage_row(ids[sim.get_fe().component_to_system_index(c, j)]);
              patch[j] = solution_value(fields, i);
              invalid |= fields[i] < lower[i] || fields[i] > upper[i];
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
        values[j] = solution_value(fields, stage_row(begin + j));
      values.compress(VectorOperation::insert);
      solution.block(block) = values;
    }
  }

}
