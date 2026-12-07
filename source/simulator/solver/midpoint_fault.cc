/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/simulator/solver/midpoint_system.h>
#include <aspect/simulator/solver/midpoint_krylov.h>
#include <aspect/simulator/solver/midpoint_fault.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/phase_field/bernstein_bounds.h>
#include <numeric>
#include <aspect/simulator.h>
#include <aspect/gravity_model/interface.h>
#include <deal.II/base/parsed_function.h>
#include <deal.II/base/scope_exit.h>
#include <aspect/time_stepping/fault_rsf.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/numerics/vector_tools_constraints.h>
#include <deal.II/numerics/vector_tools_boundary.h>
#include <deal.II/lac/sparse_direct.h>

namespace aspect::GrowingFault
{
  template <int dim>
  void parse_midpoint_wall_velocity(ParameterHandler &prm, Parameters<dim> &parameters)
  {
    prm.enter_subsection("Boundary velocity model");
    const auto entries = Utilities::split_string_list(prm.get("Prescribed velocity boundary indicators"));
    bool uses_function = false;
    for (const auto &entry : entries)
      {
        const auto parts = Utilities::split_string_list(entry, ':');
        AssertThrow(parts.size() == 2, ExcMessage("Expected a boundary indicator and velocity plugin separated by ':'."));
        AssertThrow(parts[1] == "function" || parts[1] == "zero velocity",
                    ExcMessage("Growing fault cannot evaluate wall velocity plugin '" + parts[1] +
                               "' at the attempted midpoint."));
        uses_function |= parts[1] == "function";
      }
    if (uses_function)
      {
        prm.enter_subsection("Function");
        const auto coordinates = Utilities::Coordinates::string_to_coordinate_system(prm.get("Coordinate system"));
        auto function = std::make_shared<Functions::ParsedFunction<dim>>(dim);
        function->parse_parameters(prm);
        const double unit = parameters.convert_to_years ? year_in_seconds : 1.;
        // Growth requires a Cartesian box, for which the release velocity
        // function rejects spherical unit vectors. Its arguments may still
        // be expressed in depth or spherical coordinates.
        parameters.midpoint_wall_velocity =
          [function, coordinates, unit](const GeometryModel::Interface<dim> &geometry,
                                        const Point<dim>                   &position,
                                        const double                        seconds)
        {
          if (function->get_time() != seconds / unit)
            function->set_time(seconds / unit);
          const auto point = geometry.cartesian_to_other_coordinates(position, coordinates);
          const auto arguments = Utilities::convert_array_to_point<dim>(point.get_coordinates());
          Tensor<1, dim> velocity;
          for (unsigned int d = 0; d < dim; ++d)
            velocity[d] = function->value(arguments, d) / unit;
          return velocity;
        };
        prm.leave_subsection();
      }
    prm.leave_subsection();
  }

  template void parse_midpoint_wall_velocity(ParameterHandler &, Parameters<2> &);
  template void parse_midpoint_wall_velocity(ParameterHandler &, Parameters<3> &);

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
    void apply_hanging_node_interpolation(MidpointSystem::Cell               &cell,
                                          const MidpointSystem::HangingNodes &hanging_nodes)
    {
      if (std::none_of(cell.indices.begin(), cell.indices.end(),
                       [&](const auto i) {return hanging_nodes.count(i);}))
        return;

      using Index = MidpointSystem::Index;
      std::map<Index,std::vector<std::pair<unsigned int,double>>> terms;
      for (unsigned int j = 0; j < cell.indices.size(); ++j)
        {
          const auto line = hanging_nodes.find(cell.indices[j]);
          if (line == hanging_nodes.end())
            terms[cell.indices[j]].emplace_back(j, 1.);
          else
            for (const auto &[master, weight] : line->second)
              terms[master].emplace_back(j, weight);
        }

      cell.indices.clear();
      for (const auto &term : terms)
        cell.indices.push_back(term.first);
      for (auto &point : cell.points)
        {
          std::vector<MidpointSystem::Shape> shapes;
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

    // Interpolate at the attempted midpoint in the same boundary order and
    // component masks as Simulator::compute_current_velocity_boundary_constraints.
    // Leave the ordinary boundary manager and its endpoint clock untouched.
    AffineConstraints<double> midpoint_velocity_constraints(const SimulatorAccess<2> &sim, const double time)
    {
      const auto &manager = sim.get_boundary_velocity_manager();
      const auto &intro = sim.introspection();
      AffineConstraints<double> walls(sim.get_dof_handler().locally_owned_dofs(), intro.index_sets.system_relevant_set);
      const auto &mapping = sim.get_mapping();
      const auto &dofs = sim.get_dof_handler();
      for (const auto id : manager.get_zero_boundary_velocity_indicators())
        VectorTools::interpolate_boundary_values(mapping, dofs, id, Functions::ZeroFunction<2>(intro.n_components),
                                                 walls, intro.component_masks.velocities);
      const auto &tangential = manager.get_tangential_boundary_velocity_indicators();
      if (!tangential.empty())
        VectorTools::compute_no_normal_flux_constraints(dofs, intro.component_indices.velocities[0], tangential,
                                                        walls, mapping);

      const auto &ids = manager.get_active_plugin_boundary_indicators();
      const auto &names = manager.get_active_plugin_names();
      for (const auto id : manager.get_prescribed_boundary_velocity_indicators())
        {
          unsigned int functions = 0;
          for (unsigned int i = 0; i < names.size(); ++i)
            if (ids[i] == id && names[i] == "function")
              ++functions;
          Utilities::VectorFunctionFromVelocityFunctionObject<2> velocity(intro.n_components,
                                                                          [&](const Point<2> &point)
          {
            return functions == 0 ? Tensor<1, 2>() :
                   functions * sim.get_parameters().midpoint_wall_velocity(sim.get_geometry_model(), point, time);
          });
          VectorTools::interpolate_boundary_values(mapping, dofs, id, velocity, walls, manager.get_component_mask(id));
        }
      walls.close();
      return walls;
    }

  }

  MidpointSystem::StageVector MidpointSystem::stage_vector() const
  {
    return StageVector(partitioners);
  }

  void MidpointSystem::finish_assembly(StageVector &values) const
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

  void MidpointSystem::distribute_hanging_values(StageVector &values) const
  {
    values.update_ghost_values();
    for (const auto &[slave, terms] : hanging_nodes)
      if (owned.is_element(slave))
        {
          values[slave] = 0.;
          for (const auto &[master, weight] : terms)
            values[slave] += weight * values[master];
        }
    // A remote slave may be needed even if this rank has no hanging nodes.
    values.update_ghost_values();
  }

  MidpointSystem::MidpointSystem(const SimulatorAccess<2>         &simulator,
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
      nv(solution.block(0).size()),
      phase_begin(nv + solution.block(1).size()),
      n(phase_begin + solution.block(phase_block).size()),
      distributed(sim.get_parameters().use_distributed_growing_fault_solver(n + m.history().sections.size())),
      owned(n),
      relevant(n),
      fracture(sim, field),
      friction_pressures(m.section_pressures()),
      // A derived plugin may override the virtual strip solve. Only the
      // built-in law uses the selectable algorithms and its own slip distance.
      rsf(typeid(m.friction()) == typeid(MaterialModel::Rheology::RateStateHistory)
          ? &static_cast<const MaterialModel::Rheology::RateStateHistory &>(m.friction()) : nullptr),
      slip_fractions(friction_pressures.values.size(), std::numeric_limits<double>::infinity())
  {
    AssertThrow(h > 0., ExcMessage("Midpoint mechanics needs a positive stage duration."));
    // Both admissibility bounds depend on this attempt's half-duration and
    // hold on every rank. Let the time-step manager retry from the same parent.
    if (h * G > m.maxwell().eta)
      throw ExcNonlinearSolverNoConvergence();
    const auto &manager = sim.get_timestepping_manager();
    const auto *controller = rsf && manager.has_matching_active_plugin<TimeStepping::FaultRSF<2>>() ?
                             &manager.get_matching_active_plugin<TimeStepping::FaultRSF<2>>() : nullptr;
    for (unsigned int k = 0; k < slip_fractions.size(); ++k)
      {
        if (controller)
          {
            const auto [fraction, distance] = controller->slip_budget(*rsf, k);
            if (fraction > 0. && std::isfinite(distance))
              slip_fractions[k] = fraction;
          }
        const double pressure = friction_pressures.values[k];
        if (!(rsf ? rsf->admits_duration(h, pressure, slip_fractions[k]) :
              m.friction().admits_duration(h, pressure)))
          {
            sim.get_pcout() << "   Strip " << k << " has no monotonicity certificate at midpoint duration "
                            << h << " s." << std::endl;
            throw ExcNonlinearSolverNoConvergence();
          }
      }
    const auto &old = sim.get_old_solution();
    const auto &fe = sim.get_fe();
    const auto &intro = sim.introspection();
    const auto c = intro.component_indices.compositional_fields[field];
    const auto offset = solution.get_block_indices().block_start(phase_block);
    sim.get_pcout() << "   Growing fault midpoint linear solver: "
                    << (distributed ? "distributed Krylov" : "UMFPACK direct factorization (separate velocity and pressure blocks)")
                    << ", bordered size " << n + m.history().sections.size()
                    << ", MPI ranks " << Utilities::MPI::n_mpi_processes(comm) << std::endl;
    Index stage_begin = 0;
    for (const unsigned int block : {0u, 1u, phase_block})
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
    for (const unsigned int block : {0u, 1u, phase_block})
      for (const auto i : intro.index_sets.system_partitioning[block])
        {
          const Index block_begin = block == 0 ? 0 : block == 1 ? nv : phase_begin;
          const double stage_scale = block == 0 ? h : block == 1 ? 1. / G : 1.;
          initial[block_begin + i] = old.block(block)[i] * stage_scale;
        }
    initial.update_ghost_values();
    lower = initial;
    upper = initial;
    unsigned int infeasible = 0;
    for (const auto i : intro.index_sets.system_partitioning[phase_block])
      {
        const Index row = phase_begin + i;
        upper[row] = .5 * (1. + lower[row]);
        infeasible |= !(lower[row] <= upper[row]);
      }
    AssertThrow(!Utilities::MPI::max(infeasible, comm), ExcMessage("Infeasible incoming Bernstein obstacle in growing fault."));
    upper.update_ghost_values();
    mass = stage_vector();
    for (const auto &[row, value] : fracture.mass)
      mass[phase_begin + row] = value;
    finish_assembly(mass);

    const double parent_time = m.history().step == 0 ? sim.get_parameters().start_time : m.history().time;
    const auto walls = midpoint_velocity_constraints(sim, parent_time + h);
    if (sim.get_triangulation().has_hanging_nodes())
      {
        // Current constraints have already folded the endpoint's Dirichlet
        // data into their hanging rows. Start with the geometric relations,
        // so the masters can receive the wall data at the attempted midpoint.
        const auto &dofs = sim.get_dof_handler();
        AffineConstraints<double> geometric(dofs.locally_owned_dofs(), intro.index_sets.system_relevant_set);
        DoFTools::make_hanging_node_constraints(dofs, geometric);
        geometric.close();
        for (const auto &line : geometric.get_lines())
          if (line.index < phase_begin && (distributed || owned.is_element(line.index)))
            hanging_nodes.emplace(line.index, line.entries);
        if (!distributed)
          for (auto part : Utilities::MPI::all_gather(comm, hanging_nodes))
            hanging_nodes.merge(part);
      }
    const auto &constraints = sim.get_current_constraints();
    const auto boundary = DoFTools::extract_boundary_dofs(sim.get_dof_handler(), intro.component_masks.velocities);
    unsigned int invalid = 0;
    for (const auto i : boundary)
      if (intro.index_sets.system_partitioning[0].is_element(i))
        invalid |= !constraints.is_constrained(i) || !walls.is_constrained(i);
    std::map<Index, double> owned_constraints;
    for (const auto &line : constraints.get_lines())
      {
        if (hanging_nodes.count(line.index))
          continue;
        if (line.index < nv && intro.index_sets.system_partitioning[0].is_element(line.index))
          {
            invalid |= !line.entries.empty();
            const double velocity = walls.is_constrained(line.index) ? walls.get_inhomogeneity(line.index) : line.inhomogeneity;
            owned_constraints[line.index] = h * velocity;
          }
        if (line.index >= nv && line.index < phase_begin && intro.index_sets.system_partitioning[1].is_element(line.index - nv))
          {
            invalid |= !line.entries.empty();
            owned_constraints[line.index] = line.inhomogeneity / G;
          }
        if (line.index >= offset && line.index < offset + n - phase_begin)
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
          if (!hanging_nodes.count(nv + i))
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

    unsigned int nonzero_gravity = 0;
    double flux = 0., flux_scale = 0.;
    const auto &sections = m.sections();
    for (const auto &s : m.history().sections)
      {
        angles.push_back(s.angle);
        formed.push_back(s.formed);
      }
    eligible.assign(angles.size(), 0);
    std::vector<Index> ids(fe.n_dofs_per_cell());
    for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto &rule = sections.cells.at(cell->id());
          FEValues<2> values(sim.get_mapping(), fe, rule.quadrature, update_values | update_gradients | update_JxW_values | update_quadrature_points);
          values.reinit(cell);
          cell->get_dof_indices(ids);
          auto &data = cells[cell->id()];
          std::vector<unsigned int> local;
          for (unsigned int j = 0; j < ids.size(); ++j)
            if (ids[j] < phase_begin || fe.system_to_component_index(j).first == c)
              {
                local.push_back(j);
                data.indices.push_back(ids[j] < phase_begin ? ids[j] : phase_begin + ids[j] - offset);
              }
          for (unsigned int q = 0; q < rule.quadrature.size(); ++q)
            {
              Sample p {rule.section[q], values.quadrature_point(q), values.JxW(q), 0., 0., {}};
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
                  if (ids[j] >= phase_begin)
                    p.old_phase += p.shapes.back().phase * old[ids[j]];
                }
              data.points.push_back(std::move(p));
            }
          if (!hanging_nodes.empty())
            apply_hanging_node_interpolation(data, hanging_nodes);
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
  MidpointSystem::solve_strip(const unsigned int id, const double free_rate, const double mobility) const
  {
    const double pressure = friction_pressures.values[id];
    if (!rsf)
      return material.friction().solve_strip(id, free_rate, mobility, h, pressure);

    // Each rank uses identical reduced mechanical inputs and replicated law
    // history. A missing bracket therefore rejects this attempt on all ranks.
    try
      {
        return rsf->solve_strip(id, free_rate, mobility, h, pressure, material.friction_solver(),
                                slip_fractions[id], &friction_work);
      }
    catch (const MaterialModel::Rheology::ExcInadmissibleStrip &exc)
      {
        sim.get_pcout() << "   Midpoint friction rejected strip " << id << " with free rate "
                        << free_rate << " m/s, mobility " << mobility << " m/(Pa s) and dt "
                        << 2.*h << " s: " << exc.what() << std::endl;
        throw ExcNonlinearSolverNoConvergence();
      }
  }

  MidpointSystem::Evaluation MidpointSystem::assemble_stage(const StageVector &stage_fields,
                                                            const bool         tangent,
                                                            const bool         publish) const
  {
    const auto &maxwell = material.maxwell();
    const auto &parent = material.history();
    const auto &geometry = material.sections();
    const unsigned int n_strips = angles.size();
    std::vector<Stress> planes(n_strips);
    Values lengths(n_strips);
    for (unsigned int k = 0; k < n_strips; ++k)
      {
        planes[k] = geometry.shear(angles[k]);
        lengths[k] = geometry.length(k, angles[k]);
      }
    Evaluation evaluation;
    evaluation.residual = stage_vector();
    // Integrate free rates and mobilities with physical area/current length.
    // The root then supplies one signed traction to every point in the strip.
    SectionTransfer transfer(n_strips);
    struct Trial
    {
      Stress strain_increment;
      double divergence = 0., scaled_pressure = 0., phase = 0.;
    };
    std::map<CellId, std::vector<Trial>> trials;
    for (const auto &[id, cell] : cells)
      {
        auto &states = trials[id];
        for (unsigned int q = 0; q < cell.points.size(); ++q)
          {
            const auto &point = cell.points[q];
            const auto k = point.strip;
            Trial trial;
            for (unsigned int j = 0; j < cell.indices.size(); ++j)
              {
                const double v = stage_fields[cell.indices[j]];
                trial.strain_increment += v * point.shapes[j].strain;
                trial.divergence += v * point.shapes[j].div;
                trial.scaled_pressure += v * point.shapes[j].pressure;
                trial.phase += v * point.shapes[j].phase;
              }
            const auto free = maxwell.response(material.transported_parent(id)[q], trial.strain_increment, trial.phase, h, planes[k], 0.);
            transfer.add(k, point.area / lengths[k], free.rate, free.fraction / (G * B * h));
            states.push_back(trial);
          }
      }
    transfer.sum(comm);
    for (unsigned int k = 0; k < n_strips; ++k)
      evaluation.roots.push_back(solve_strip(k, transfer.free_rate[k], transfer.mobility[k]));
    // In exact arithmetic the weighted sum of the returned point rates is V.
    // In cold creep even the rounding error of the scalar resistance can be
    // much larger than V/M. Recover that low part of the traction before
    // forming the native endpoint tensors and shear inventories.
    Values traction_remainder(n_strips);
    long double signed_work_roundoff = 0.;
    if (publish)
      {
        std::vector<long double> native_rate(n_strips), magnitude(n_strips);
        std::vector<unsigned int> count(n_strips);
        for (const auto &[id, cell] : cells)
          for (unsigned int q = 0; q < cell.points.size(); ++q)
            {
              const auto &point = cell.points[q];
              const auto k = point.strip;
              const auto &trial = trials.at(id)[q];
              const auto &old = material.transported_parent(id)[q];
              const auto &root = evaluation.roots[k];
              const auto response = maxwell.response(old, trial.strain_increment, trial.phase, h, planes[k], root.resistance);
              const long double weight = point.area / lengths[k];
              native_rate[k] += weight * response.rate;
              magnitude[k] += weight * (std::abs(response.rate) + 2.*std::abs(root.resistance) * response.fraction / (G * B * h)
                                        + 4.*std::abs(old.cohesive_strain * planes[k]) / h);
              ++count[k];
            }
        Utilities::MPI::sum(native_rate, comm, native_rate);
        Utilities::MPI::sum(magnitude, comm, magnitude);
        Utilities::MPI::sum(count, comm, count);
        for (unsigned int k = 0; k < n_strips; ++k)
          {
            const long double defect = evaluation.roots[k].rate - native_rate[k];
            // n positive-weight additions, plus the 32-epsilon root certificate.
            const long double budget = (64. + 4.*count[k]) * std::numeric_limits<double>::epsilon()
                                       * (magnitude[k] + std::abs(evaluation.roots[k].rate));
            AssertThrow(std::abs(defect) <= budget, ExcMessage("Native transfer disagrees with the signed section root."));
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
    for (const auto &[id, cell] : cells)
      {
        const auto &states = trials.at(id);
        const auto &history = parent.cells.at(id);
        const unsigned int size = cell.indices.size();
        FullMatrix<double> block(tangent ? size : 0, tangent ? size : 0);
        for (unsigned int q = 0; q < cell.points.size(); ++q)
          {
            const auto &point = cell.points[q];
            const auto k = point.strip;
            const auto &slip_plane = planes[k];
            const auto &trial = states[q];
            const auto &accepted = history[q];
            const auto &old = material.transported_parent(id)[q];
            const double f = evaluation.roots[k].resistance;
            const auto response = maxwell.response(old, trial.strain_increment, trial.phase, h, slip_plane, f, traction_remainder[k]);
            if (publish)
              {
                // The converged stage lies halfway between the transported parcel
                // and the candidate endpoint for both native tensors.
                PointHistory endpoint_state {{2.*response.stress - old.stress, 2.*response.cohesive_strain - old.cohesive_strain},
                  accepted.signed_shear + 2.*h * response.rate, accepted.absolute_shear + 2.*h *std::abs(response.rate)
                };
                evaluation.candidate.cells[id].push_back(endpoint_state);
                admitted[k] |= (formed[k] || eligible[k]) && trial.phase > 0.;
                detached |= !formed[k] && !eligible[k] && (endpoint_state.absolute_shear != 0. || endpoint_state.cohesive_strain.norm() != 0.);
                const double phase1 = 2.*trial.phase - point.old_phase;
                const double cohesive = maxwell.cohesive_energy(endpoint_state.cohesive_strain, phase1);
                const double incoming_cohesive = maxwell.cohesive_energy(old.cohesive_strain, point.old_phase);
                const double change = cohesive - incoming_cohesive;
                // Both endpoints below use the accepted phase. Separate the net
                // energy carried with the rock from work in the local update.
                const double transport = point.area * ((old.stress - accepted.stress) * (old.stress + accepted.stress) / (4.*G)
                                                        + (incoming_cohesive - maxwell.cohesive_energy(accepted.cohesive_strain, point.old_phase)));
                auto &b = evaluation.ledger;
                b.bulk += point.area * (endpoint_state.stress * endpoint_state.stress) / (4.*G);
                b.cohesive += point.area * cohesive;
                b.transport_energy += transport;
                b.storage_change += transport + point.area * ((endpoint_state.stress * endpoint_state.stress - old.stress * old.stress) / (4.*G) + change);
                b.bulk_loss += point.area * 2.*h * (response.stress * response.stress) / (2.*maxwell.eta);
                const auto reaction = 2.*(1. - response.fraction) * response.force * slip_plane;
                b.cohesive_loss += point.area * 2.*h * G / maxwell.eta * (reaction * response.cohesive_strain);
                b.adjoint_defect += point.area * 2.*h * f * response.rate;
                b.compliance_remainder += point.area * (reaction * (endpoint_state.cohesive_strain - old.cohesive_strain) - change - response.driving * (phase1 - point.old_phase));
              }
            const auto resistance_derivative = maxwell.derivative(response, {}, 0., h, slip_plane, 1.);
            for (unsigned int j = 0; j < size; ++j)
              {
                const auto &v = point.shapes[j];
                const auto row = cell.indices[j];
                // Preserve the single rounding of each weighted test contribution
                // in the direct reference, including when scattering into ghost rows.
                double &entry = evaluation.residual[row];
                entry = std::fma(point.area,
                                 response.stress * v.strain / G - trial.scaled_pressure * v.div
                                 - v.pressure * trial.divergence - v.phase * response.driving / Kf,
                                 entry);
                if (!tangent)
                  continue;
                const auto field_derivative = maxwell.derivative(response, v.strain, v.phase, h, slip_plane, 0.);
                // The last row represents df = condensed slope * integral(dw|f).
                // Its Schur complement is the cross-cell, cross-rank derivative.
                evaluation.jacobian[ {n + k, row}] -= evaluation.roots[k].slope * point.area / lengths[k] * field_derivative.rate;
                evaluation.jacobian[ {row, n + k}] += point.area * (resistance_derivative.stress * v.strain / G - v.phase * resistance_derivative.driving / Kf);
                for (unsigned int i = 0; i < size; ++i)
                  {
                    const auto &test = point.shapes[i];
                    block(i, j) += point.area * (field_derivative.stress * test.strain / G
                                                 - v.pressure * test.div
                                                 - test.pressure * v.div
                                                 - test.phase * field_derivative.driving / Kf);
                  }
              }
          }
        if (tangent)
          for (unsigned int i = 0; i < size; ++i)
            for (unsigned int j = 0; j < size; ++j)
              if (block(i, j) != 0.)
                evaluation.jacobian[ {cell.indices[i], cell.indices[j]}] += block(i, j);
      }
    const auto endpoint = [&](const Index i)
    {
      return 2.*stage_fields[i] - lower[i];
    };
    for (const auto &[row, value] : fracture.mass)
      {
        const auto i = phase_begin + row;
        evaluation.residual[i] += value;
        if (publish)
          {
            evaluation.ledger.fracture += Kf * value * endpoint(i);
            evaluation.ledger.storage_change += Kf * value * (endpoint(i) - lower[i]);
          }
      }
    for (const auto &[indices, value] : fracture.stiffness)
      {
        const auto i = phase_begin + indices.first, j = phase_begin + indices.second;
        double &entry = evaluation.residual[i];
        entry = std::fma(value, stage_fields[j], entry);
        if (tangent)
          evaluation.jacobian[ {i, j}] += value;
        if (publish)
          {
            evaluation.ledger.fracture += .5 * Kf * value * endpoint(i) * endpoint(j);
            evaluation.ledger.storage_change += .5 * Kf * value * (endpoint(i) * endpoint(j) - lower[i] * lower[j]);
          }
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
        Utilities::MPI::max(admitted, comm, admitted);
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
            b.friction_work += 2.*h * lengths[k] * s.rate * s.resistance;
          }
        b.adjoint_defect -= b.friction_work;
        AssertThrow(std::abs(b.adjoint_defect) <= signed_work_roundoff,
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
        evaluation.candidate.step = parent.step + 1;
        evaluation.candidate.time = sim.get_time();
      }
    return evaluation;
  }

  void MidpointSystem::restore_continuity(StageVector &x) const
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
        for (const auto &point : cell.points)
          {
            double divergence = 0., absolute_sum = 0.;
            for (unsigned int j = 0; j < cell.indices.size(); ++j)
              if (cell.indices[j] < nv)
                {
                  const double term = point.shapes[j].div * x[cell.indices[j]];
                  divergence += term;
                  absolute_sum += std::abs(term);
                }
            for (unsigned int i = 0; i < cell.indices.size(); ++i)
              if (cell.indices[i] >= nv && cell.indices[i] < phase_begin)
                {
                  const double weight = point.area * point.shapes[i].pressure;
                  residual[cell.indices[i]] -= weight * divergence;
                  scale[cell.indices[i]] += std::abs(weight) * absolute_sum;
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
        for (const auto &p : cell.points)
          {
            for (unsigned int i = 0; i < size; ++i)
              {
                const auto &v = p.shapes[i];
                if (cell.indices[i] >= phase_begin)
                  continue;
                for (unsigned int j = 0; j < size; ++j)
                  if (cell.indices[j] < phase_begin)
                    {
                      const auto &u = p.shapes[j];
                      // 3-D deviatoric product plus div-div/3 recovers
                      // the full symmetric gradient of the Stokes metric.
                      block(i, j) += p.area * (2.*B * (v.strain * u.strain + v.div * u.div / 3.) - v.div * u.pressure - v.pressure * u.div);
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
    assemble_continuity_residual(projection.residual, "after");
  }

  void MidpointSystem::use_phase_search_metric(Evaluation &e) const
  {
    for (auto it = e.jacobian.begin(); it != e.jacobian.end();)
      if (it->first.first >= phase_begin && it->first.first < n)
        it = e.jacobian.erase(it);
      else ++it;
    for (const auto &[ij, value] : fracture.stiffness)
      e.jacobian[ {phase_begin + ij.first, phase_begin + ij.second}] += value;
    for (const auto &[i, value] : fracture.mass)
      e.jacobian[ {phase_begin + i, phase_begin + i}] += value;
  }

  namespace
  {
    using Index = MidpointSystem::Index;
    using PrescribedRows = std::map<Index,double>;

    // Rank-zero bordered linearization [A B; C I] for one prescribed solve.
    class DirectMidpointCorrection
    {
      public:
        DirectMidpointCorrection(const MidpointSystem                      &system,
                                 const MidpointSystem::Evaluation          &evaluation,
                                 const std::vector<MidpointSystem::Matrix> &parts)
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
          for (const auto &line : system.hanging_nodes)
            entries[ {line.first, line.first}] = 1.;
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
          SparseDirectUMFPACK direct;
          direct.initialize(matrix);
          direct.vmult(result, rhs);
          ++factorizations;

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

        // Evaluate original physical rows of the bordered system, including
        // the auxiliary strip response. Identity rows used to solve a set
        // never enter the multiplier sign test.
        Vector<double> physical_residual(const Vector<double> &bordered, const Index first_row) const
        {
          Vector<double> gradient(n);
          for (Index i = first_row; i < n; ++i)
            gradient[i] = residual[i];
          for (const auto &[ij, v] : entries)
            if (ij.first >= first_row && ij.first < n)
              gradient[ij.first] += v * bordered[ij.second];
          return gradient;
        }

        // Reconstruct the strip increments from the delivered bulk solution
        // independently of the factorization. Use the separate free parent
        // load, lift action, and their sum for the backward-error scale.
        double check_condensed_residual(const PrescribedRows    &prescribed,
                                        MidpointSystem::Values *reaction) const
        {
          Vector<double> condensed(result), lift(rows);
          for (const auto &[i, value] : prescribed)
            lift[i] = value;
          for (Index k = n; k < rows; ++k)
            condensed[k] = 0.;
          for (const auto &[ij, value] : entries)
            if (ij.first >= n && ij.second < n)
              {
                condensed[ij.first] -= value * result[ij.second];
                lift[ij.first] -= value * lift[ij.second];
              }
          Vector<double> free_error = physical_residual(condensed, 0);
          if (reaction)
            reaction->assign(free_error.begin(), free_error.end());
          Vector<double> lift_load(n), parent_load(n);
          for (Index i = 0; i < n; ++i)
            if (prescribed.count(i))
              free_error[i] = 0.;
            else
              parent_load[i] = residual[i];
          for (const auto &[ij, value] : entries)
            if (ij.first < n && !prescribed.count(ij.first))
              lift_load[ij.first] += value * lift[ij.second];
          double scale = std::max(parent_load.l2_norm(), lift_load.l2_norm());
          lift_load += parent_load;
          scale = std::max(scale, lift_load.l2_norm());
          const double final_error = free_error.l2_norm();
          return scale > 0. ? final_error / scale : final_error;
        }

        const Index n, rows;
        const double G;
        const MidpointSystem::StageVector &residual;
        Vector<double> result;
        unsigned int factorizations = 0;
        double max_relative_residual = 0.;

      private:
        MidpointSystem::Matrix entries;
        SparsityPattern sparsity;
        SparseMatrix<double> matrix;
        Vector<double> rhs, linear_residual;
    };

    // Propagate a rank-zero factorization failure before broadcasting fields.
    MidpointSystem::StageVector solve_direct_correction(const MidpointSystem             &system,
                                                        const MidpointSystem::Evaluation &evaluation,
                                                        const PrescribedRows             &owned_increments,
                                                        MidpointSystem::StageVector      *reaction)
    {
      const double setup_start = MPI_Wtime();
      const auto parts = Utilities::MPI::gather(system.comm, evaluation.jacobian);
      const auto increments = Utilities::MPI::gather(system.comm, owned_increments);
      MidpointSystem::Values update(system.n), gradient;
      std::pair<std::string,bool> failure;
      if (Utilities::MPI::this_mpi_process(system.comm) == 0)
        try
          {
            DirectMidpointCorrection direct(system, evaluation, parts);
            const double solve_start = MPI_Wtime();
            PrescribedRows prescribed;
            for (const auto &part : increments)
              prescribed.insert(part.begin(), part.end());
            direct.solve_prescribed_rows(prescribed);
            const double final_relative = direct.check_condensed_residual(prescribed, reaction ? &gradient : nullptr);
            system.sim.get_pcout() << "   Growing UMFPACK factorizations " << direct.factorizations
                                   << ", prescribed solves 1"
                                   << ", maximum true relative residual " << direct.max_relative_residual
                                   << " (border force scaled by G), final condensed free residual "
                                   << final_relative << ", setup " << solve_start - setup_start
                                   << " s, solve " << MPI_Wtime() - solve_start << " s" << std::endl;
            std::copy_n(direct.result.begin(), system.n, update.begin());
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

  MidpointSystem::StageVector MidpointSystem::solve_prescribed_rows(const Evaluation             &evaluation,
                                                                    const std::map<Index,double> &prescribed_increments,
                                                                    StageVector                 *reaction) const
  {
    if (distributed)
      return MidpointKrylov(*this, evaluation).solve_prescribed_rows(prescribed_increments, reaction);

    return solve_direct_correction(*this, evaluation, prescribed_increments, reaction);
  }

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

  void MidpointSystem::write_candidate_fields(const StageVector          &x,
                                              LinearAlgebra::BlockVector &solution) const
  {
    const auto &intro = sim.introspection();
    const auto c = intro.component_indices.compositional_fields[field];
    const auto offset = solution.get_block_indices().block_start(phase_block);
    std::vector<Index> ids(sim.get_fe().n_dofs_per_cell());
    unsigned int invalid = 0;
    for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          cell->get_dof_indices(ids);
          PhaseField::BernsteinPatch<2> patch;
          for (unsigned int j = 0; j < patch.size(); ++j)
            {
              const auto i = phase_begin + ids[sim.get_fe().component_to_system_index(c, j)] - offset;
              patch[j] = 2.*x[i] - lower[i];
              invalid |= x[i] < lower[i] || x[i] > upper[i];
            }
          const auto bounds = PhaseField::enclosure<2>(patch);
          const double tolerance = 128.*std::numeric_limits<double>::epsilon();
          invalid |= bounds.first < -tolerance || bounds.second > 1. + tolerance;
        }
    AssertThrow(!Utilities::MPI::max(invalid, comm), ExcMessage("Midpoint endpoint failed phase bounds or irreversibility."));
    for (const unsigned int b :
    {
      0u, 1u, phase_block
    })
    {
      LinearAlgebra::Vector owned(intro.index_sets.system_partitioning[b], comm);
      for (const auto j : owned.locally_owned_elements())
        if (b == 0)
          owned[j] = x[j] / h;
        else if (b == 1)
          owned[j] = G * x[nv + j];
        else
          owned[j] = 2.*x[phase_begin + j] - lower[phase_begin + j];
      owned.compress(VectorOperation::insert);
      solution.block(b) = owned;
    }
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
          if (error > budget || (rate != 0. && error >= std::abs(rate)))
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
        if (!system.owned.is_element(i) || system.fixed.count(i) || system.hanging_nodes.count(i)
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
      if (system.rsf)
        sim.get_pcout() << "   Growing RSF work: evaluations=" << system.friction_work.evaluations
                        << " refreshes=" << system.friction_work.refreshes
                        << " fallbacks=" << system.friction_work.fallbacks << std::endl;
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
        auto stage = system.assemble_stage(x, can_correct, false);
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
            auto returned = system.assemble_stage(x, false, true);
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
                    physical = system.assemble_stage(trial, false, false);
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
    auto &material = *fault.strips;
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
    material.stage_candidate(std::move(next), ledger);
    control.check(ledger.iterations, ledger.mechanical);
    return control;
  }

}
