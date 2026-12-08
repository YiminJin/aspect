/*
  This file is part of ASPECT, distributed under the GNU General Public
  License version 2 or later. See the file LICENSE for details.
*/

#include <aspect/time_stepping/step_interval.h>
#include <aspect/reconstructed_fault/loading_reference.h>
#include <aspect/simulator/solver/fault_compression_observer.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/rheology/fault_maxwell.h>
#include <aspect/boundary_velocity/interface.h>
#include <aspect/simulator/assemblers/fault_stress.h>
#include <aspect/simulator/assemblers/stokes.h>
#include <aspect/simulator.h>
#include <aspect/prescribed_dilation/interface.h>
#include <aspect/mesh_refinement/interface.h>
#include <aspect/material_model/phase_field_fault/prescribed_contact_region.h>
#include <deal.II/fe/fe_tools.h>
#include <deal.II/numerics/vector_tools.h>

namespace aspect
{
  template <int dim>
  void Simulator<dim>::prepare_mature_stokes_stage ()
  {
    const double stage_time = TimeStepping::StepInterval(SimulatorAccess<dim>(*this)).midpoint();
    const auto stage = compute_stage_stokes_constraints(stage_time);
    boundary_traction_manager.prepare_stokes_stage(stage_time);
    pressure_scaling = compute_pressure_scaling_factor();

    // ASPECT solves for p/pressure_scaling. Under a balanced loading lift
    // it also solves for u-u_ref. Apply both changes of variables to the
    // physical stage constraints, including already-eliminated masters.
    const auto &partition = introspection.index_sets;
    const auto nv = introspection.system_dofs_per_block[0];
    const auto n_stokes = nv + introspection.system_dofs_per_block[1];
    unsigned int prescribed_pressure = 0;
    for (const auto &line : stage.get_lines())
      if (line.index >= nv && line.index < n_stokes && line.entries.empty() && !constraints.is_constrained(line.index) &&
          dof_handler.locally_owned_dofs().is_element(line.index))
        ++prescribed_pressure;
    const auto *reference = FaultLoadingReference<dim>::get(boundary_velocity_manager);
    LinearAlgebra::BlockVector lift;
    if (reference)
      {
        LinearAlgebra::BlockVector owned(partition.system_partitioning, mpi_communicator);
        const Utilities::VectorFunctionFromVelocityFunctionObject<dim> velocity(
          introspection.n_components, [reference](const Point<dim> &x)
        {
          return reference->velocity(x);
        });
        VectorTools::interpolate(*mapping, dof_handler, velocity, owned, introspection.component_masks.velocities);
        lift.reinit(partition.system_partitioning, partition.system_relevant_partitioning, mpi_communicator);
        lift = owned;
      }

    AffineConstraints<double> combined(dof_handler.locally_owned_dofs(), partition.system_relevant_set);
    for (const auto &line : current_constraints.get_lines())
      if (line.index >= n_stokes)
        combined.add_constraint(line.index, line.entries, line.inhomogeneity);
    for (const auto &line : stage.get_lines())
      if (line.index < n_stokes)
        {
          double value = line.inhomogeneity;
          const double row_scale = line.index < nv ? 1. : pressure_scaling;
          if (reference && line.index < nv)
            value -= lift(line.index);
          auto entries = line.entries;
          for (auto &[master, weight] : entries)
            {
              AssertThrow(master < n_stokes, ExcMessage("Mature Stokes stage constraint refers to a non-Stokes component."));
              if (reference && master < nv)
                value += weight * lift(master);
              weight *= (master < nv ? 1. : pressure_scaling) / row_scale;
            }
          combined.add_constraint(line.index, entries, value / row_scale);
        }
    combined.close();

    // The active interior region may move between the endpoint and midpoint.
    // The assembled sparsity must include rows released at the stage and
    // any new master couplings. Pure changes of value reuse the pattern.
    bool pattern_changed = false;
    for (const auto &line : current_constraints.get_lines())
      if (line.index < n_stokes)
        {
          const auto *entries = combined.get_constraint_entries(line.index);
          pattern_changed |= !entries || *entries != line.entries;
        }
    for (const auto &line : combined.get_lines())
      if (line.index < n_stokes && !line.entries.empty())
        pattern_changed |= !current_constraints.is_constrained(line.index);
    current_constraints = std::move(combined);
    dynamic_cast<const MaterialModel::PhaseFieldFault<dim> &>(*material_model).check_stage_pressure_datum(
      Utilities::MPI::sum(prescribed_pressure, mpi_communicator));
    if (Utilities::MPI::max(static_cast<unsigned int>(pattern_changed), mpi_communicator))
      {
        setup_system_matrix(partition.system_partitioning);
        setup_system_preconditioner(partition.system_partitioning);
      }
    rebuild_stokes_matrix = rebuild_stokes_preconditioner = true;

    // The first section residual needs the prescribed stage velocity and
    // the physical pressure datum even before the first bulk iteration.
    LinearAlgebra::BlockVector initial(partition.stokes_partitioning, mpi_communicator);
    initial.block(0) = current_linearization_point.block(0);
    initial.block(1) = current_linearization_point.block(1);
    initial.block(1) /= pressure_scaling;
    IndexSet rows(dof_handler.n_dofs());
    rows.add_range(0, n_stokes);
    current_constraints.get_view(rows).distribute(initial);
    initial.block(1) *= pressure_scaling;
    current_linearization_point.block(0) = initial.block(0);
    current_linearization_point.block(1) = initial.block(1);
  }



  namespace
  {
    // Only a finite opening can be an artifact of applying new wall values
    // to the initial bulk predictor. Later openings use ordinary recovery.
    class ExcOpenFaultTrial : public ExcNonlinearSolverNoConvergence
    {};

    // Both directions of the boundary-spanning slip transfer use this measure.
    constexpr unsigned int section_quadrature_order = 8;

    // Each Q8 sample contributes to its two adjacent Q1 labels. The no-flux
    // ends of the Helmholtz filter add no boundary term.
    template <int dim>
    void add_filter_matrix(const typename FaultStokesCoupling<dim>::BulkPoint &point,
                           const MaterialFaultTrace<dim>                     &trace,
                           const double                                       length,
                           std::vector<double>                               &diagonal,
                           std::vector<double>                               &upper)
    {
      const auto &foot = point.transfer.foot;
      const unsigned int j = foot.first_vertex;
      const double w = point.volume*point.transfer.chi;
      const double N[2] = {1.-foot.xi,foot.xi};
      for (unsigned int i=0; i<2; ++i)
        diagonal[j+i] += w*N[i]*N[i];
      upper[j] += w*N[0]*N[1];
      const auto stiffness = [&](const unsigned int k, const double weight)
      {
        const double ratio = length/trace.segment(k).length;
        const double entry = weight*ratio*ratio;
        diagonal[k] += entry;
        diagonal[k+1] += entry;
        upper[k] -= entry;
      };
      // At a vertex plane the two one-sided derivatives have equal weight.
      using Side = typename FaultStokesCoupling<dim>::BulkPoint::GradientTrace;
      if (point.gradient_trace==Side::left_vertex || point.gradient_trace==Side::right_vertex)
        {
          const unsigned int vertex=j+(point.gradient_trace==Side::right_vertex);
          if (vertex>0) stiffness(vertex-1,.5*w);
          if (vertex+1<diagonal.size()) stiffness(vertex,.5*w);
        }
      else if (point.gradient_trace==Side::segment)
        stiffness(j,w);
    }

    void factor_section_matrix(std::vector<double>       &diagonal,
                               const std::vector<double> &upper)
    {
      for (unsigned int j=0; j<diagonal.size(); ++j)
        {
          AssertThrow(std::isfinite(diagonal[j]) && diagonal[j]>0.,
                      ExcMessage("Unresolved material station in fault section matrix."));
          if (j+1<diagonal.size())
            diagonal[j+1] -= (upper[j]/diagonal[j])*upper[j];
        }
    }

    // Both section solvers solve for an increment about a rate field that
    // already contains its imposed values. A fixed increment is zero, so
    // eliminating its column leaves the neighboring right hand sides intact.
    void fix_rate_correction(const unsigned int   vertex,
                             std::vector<double> &diagonal,
                             std::vector<double> &upper)
    {
      diagonal[vertex] = 1.;
      if (vertex>0)
        upper[vertex-1] = 0.;
      if (vertex<upper.size())
        upper[vertex] = 0.;
    }

    void solve_factored_section(const std::vector<double> &diagonal,
                                const std::vector<double> &upper,
                                std::vector<double>       &rhs)
    {
      for (unsigned int j=1; j<diagonal.size(); ++j)
        rhs[j] -= (upper[j-1]/diagonal[j-1])*rhs[j-1];
      rhs.back() /= diagonal.back();
      for (unsigned int j=rhs.size()-1; j>0; --j)
        rhs[j-1]=(rhs[j-1]-upper[j-1]*rhs[j])/diagonal[j-1];
    }


  }

  template <int dim>
  FaultStokesCoupling<dim>::FaultStokesCoupling(MaterialModel::PhaseFieldFault<dim> &material)
    : material(material)
  {}

  template <int dim>
  void FaultStokesCoupling<dim>::initialize()
  {
    auto &signals = this->get_signals();
    signals.set_assemblers.connect([this](const SimulatorAccess<dim> &sim, Assemblers::Manager<dim> &assemblers)
    {
      // For the 3-D deviator in plane strain the velocity matrix needs
      // -2*kappa/3 div(u) div(v), even with incompressible continuity.
      AssertThrow(sim.get_prescribed_dilation_manager().get_active_plugin_names().empty(),
                  ExcMessage("Phase field fault requires incompressible continuity without prescribed dilation."));
      if (!sim.get_parameters().use_full_A_block_preconditioner)
        assemblers.stokes_preconditioner.push_back(std::make_unique<Assemblers::StokesCompressiblePreconditioner<dim>>());
      assemblers.stokes_system.push_back(std::make_unique<Assemblers::StokesCompressibleStrainRateViscosityTerm<dim>>());
      assemblers.stokes_system.push_back(std::make_unique<Assemblers::FaultStressLoad<dim>>());
    });
    signals.prepare_stokes_picard_iteration.connect([this](const LinearAlgebra::BlockVector &,bool &rebuild)
    {
      // The effective Maxwell viscosity depends on this attempt's duration.
      if (this->get_nonlinear_iteration() == 0)
        rebuild = true;
    });
    signals.post_accept_timestep.connect(std::bind(&FaultStokesCoupling::accept_step,this,std::placeholders::_1));
  }

  template <int dim>
  void FaultStokesCoupling<dim>::connect_section_balance()
  {
    auto &signals = this->get_signals();
    using namespace std::placeholders;
    signals.prepare_stokes_picard_iteration.connect(std::bind(&FaultStokesCoupling::prepare_iteration,this,_1,_2));
    signals.check_stokes_picard_convergence.connect(std::bind(&FaultStokesCoupling::check_convergence,this,_1,_2));
    // Other coupled fields may still veto our section check. Only the
    // simulator knows when all checks on the returned solution have passed.
    signals.post_nonlinear_solver.connect([this](const SolverControl &control)
    {
      rates_converged = control.last_check() == SolverControl::success;
    });
  }

  template <int dim>
  void FaultStokesCoupling<dim>::prepare_iteration(const LinearAlgebra::BlockVector &iterate, bool &)
  {
    rates_converged = false;
    material.prepare_trial_section(iterate);
    try
      {
        trial_rates = solve_rates(iterate);
      }
    catch (const ExcOpenFaultTrial &)
      {
        if (this->get_nonlinear_iteration() != 0)
          throw;
        // A prescribed velocity lift on an extrapolated interior can give
        // tensile contact before bulk equilibrium. Equilibrate the bulk once
        // at accepted/prescribed rates. Every returned state must be closed.
        this->get_pcout() << "Equilibrating the initial Stokes field at the incoming fault rates." << std::endl;
        trial_rates = initial_rates();
      }
    if (material.interior_seed)
      project_interior_response(iterate,false);
    else
      project_boundary_slip_load(iterate);
  }

  template <int dim>
  void FaultStokesCoupling<dim>::check_convergence(const LinearAlgebra::BlockVector &solution, bool &converged)
  {
    const auto rates_agree = [this](const std::vector<double> &a, const std::vector<double> &b)
    {
      unsigned int limiting=numbers::invalid_unsigned_int;
      double largest_change=0.;
      for (unsigned int j=0; j<a.size(); ++j)
        {
          const double change=std::abs(a[j]-b[j]);
          const double scale=std::max(a[j],b[j]);
          if (change > 1.e-8*scale)
            {
              if (!material.report_section_convergence)
                return false;
              if (change/scale > largest_change)
                {
                  largest_change=change/scale;
                  limiting=j;
                }
            }
        }
      if (limiting!=numbers::invalid_unsigned_int)
        {
          std::ostringstream row;
          row << std::setprecision(17) << "      Fault Picard rate change: id=" << limiting
              << " assembled=" << b[limiting] << " returned=" << a[limiting]
              << " abs_m_s=" << std::abs(a[limiting]-b[limiting]) << " relative=" << largest_change;
          this->get_pcout() << row.str() << std::endl;
          return false;
        }
      return true;
    };
    auto returned_rates = solve_rates(solution);
    converged &= rates_agree(returned_rates,trial_rates);
    trial_rates.swap(returned_rates);
    if (material.interior_seed)
      {
        // Compare the returned Q8 moments to those used in the last assembly.
        // Keep this stress/rate pair for publication if all vetoes pass.
        const double change = project_interior_response(solution,true);
        if (change > this->get_parameters().nonlinear_tolerance)
          {
            this->get_pcout() << "      Relative change in returned fault stress projection: " << change << std::endl;
            converged = false;
          }
        if (converged && this->get_timestep()>0.)
          converged &= rates_agree(solve_rates(solution),trial_rates);
      }
  }

  template <int dim>
  const FiniteElement<dim> &FaultStokesCoupling<dim>::stress_element() const
  {
    return this->get_fe().base_element(this->introspection().base_elements.compositional_fields[material.stress_fields[0]]);
  }

  template <int dim>
  void FaultStokesCoupling<dim>::prepare_parent(const Transport::CellStress &transported)
  {
    const double physical_dt = this->get_timestep();
    material.stage_pressure = material.normal_stress.midpoint_pressure(material);
    rates_converged = false;
    trial_rates = initial_rates();

    const QGauss<dim> rule(8);
    const auto &dg = stress_element();
    FullMatrix<double> projector(dg.n_dofs_per_cell(),rule.size());
    FETools::compute_projection_from_quadrature_points_matrix(dg,rule,rule,projector);
    FEValues<dim> fe(this->get_mapping(),this->get_fe(),rule,update_values | update_gradients | update_quadrature_points);
    const auto &fields = this->get_old_solution();
    FullMatrix<double> basis;
    if (physical_dt > 0.)
      {
        basis.reinit(rule.size(),dg.n_dofs_per_cell());
        FETools::compute_interpolation_to_quadrature_points_matrix(dg,rule,basis);
      }
    const auto &extract = this->introspection().extractors;
    std::vector<Tensor<2,dim>> gradients(rule.size());
    std::array<std::vector<double>,3> components;
    for (auto &v : components)
      v.resize(rule.size());
    std::vector<Stress> rotated(rule.size());
    std::vector<double> phase(rule.size());

    rotated_parent_stress.clear();
    projected_response.clear();
    for (const auto &cell : this->get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          fe.reinit(cell);
          fe[extract.velocities].get_function_gradients(fields,gradients);
          fe[extract.compositional_fields[material.phase_field]].get_function_values(fields,phase);
          if (physical_dt == 0.)
            for (unsigned int c=0; c<3; ++c)
              fe[extract.compositional_fields[material.stress_fields[c]]].get_function_values(fields,components[c]);
          else
            {
              const auto &coefficients = transported.at(cell->id());
              for (unsigned int c=0; c<3; ++c)
                for (unsigned int q=0; q<rule.size(); ++q)
                  {
                    components[c][q] = 0.;
                    for (unsigned int i=0; i<coefficients.size(); ++i)
                      components[c][q] += basis(q,i)*coefficients[i].access_raw_entry(c);
                  }
            }
          for (unsigned int q=0; q<rule.size(); ++q)
            {
              Stress parent;
              for (unsigned int c=0; c<3; ++c)
                parent.access_raw_entry(c) = components[c][q];
              Tensor<2,dim> slip;
              if (physical_dt>0.)
                {
                  const auto transfer = material.accepted->profile.sample(fe.quadrature_point(q),phase[q]);
                  slip = material.accepted->profile.slip_gradient(transfer, transfer.rate(trial_rates)-transfer.reference_speed);
                }
              rotated[q] = material.rotate_parent_stress(parent,gradients[q],slip,physical_dt);
            }
          auto &coefficients = rotated_parent_stress[cell->id()];
          coefficients.resize(dg.n_dofs_per_cell());
          FETools::compute_projection_from_quadrature_points(projector,rotated,coefficients);
        }

    if (!material.interior_seed)
      project_boundary_slip_load(fields);
  }

  template <int dim>
  std::vector<typename FaultStokesCoupling<dim>::BulkPoint>
  FaultStokesCoupling<dim>::sample_bulk(const LinearAlgebra::BlockVector &iterate) const
  {
    return sample_bulk(iterate,nullptr);
  }

  template <int dim>
  std::vector<typename FaultStokesCoupling<dim>::BulkPoint>
  FaultStokesCoupling<dim>::sample_bulk(const LinearAlgebra::BlockVector &iterate,
                                        std::vector<SampledCell>         *sampled_cells,
                                        const bool                        publishing) const
  {
    const QGauss<dim> rule(section_quadrature_order);
    FEValues<dim> fe(this->get_mapping(),this->get_fe(),rule,update_values | update_gradients | update_quadrature_points | update_JxW_values);
    FullMatrix<double> basis(rule.size(),stress_element().n_dofs_per_cell());
    FETools::compute_interpolation_to_quadrature_points_matrix(stress_element(),rule,basis);
    std::vector<Stress> strain_rate(rule.size());
    std::vector<double> pressure(rule.size()), phase(rule.size());
    std::vector<BulkPoint> samples;
    std::optional<BoundingBox<dim>> region;
    if (allow_filtered_contact_closure)
      {
        for (const auto &plugin : this->get_mesh_refinement_manager().get_active_plugins())
          if (const auto *provider = dynamic_cast<const PrescribedContactRegion<dim> *>(plugin.get()))
            {
              const auto box = provider->prescribed_contact_region();
              AssertThrow(!box || !region, ExcMessage("Multiple prescribed contact regions."));
              if (box)
                region = box;
            }
        AssertThrow(region, ExcMessage("Filtered prescribed contact closure requires a physical region from the mesh plugin."));
      }

    // Retain only the most adverse point per region on each rank. A nonfinite
    // raw value takes precedence. The index identifies its filtered value after
    // projection without adding per-sample diagnostic storage.
    struct Excursion
    {
      unsigned int count = 0;
      std::size_t index = 0;
      double raw = 0., pressure = 0., negative_normal_stress = 0.;
      Point<dim> x;
      CellId cell;
      unsigned int q = 0;
    };
    std::array<Excursion,2> worst;
    const auto *observer = dynamic_cast<const FaultCompressionObserver<dim> *>(
                             FaultLoadingReference<dim>::get(this->get_boundary_velocity_manager()));
    if (observer)
      observer->begin_evaluation();
    const auto record = [&](const std::string &outcome)
    {
      if (!observer || !observer->needs_record(publishing))
        return;
      const auto points=observer->probe_positions();
      const auto &profile=material.active_section().profile;
      for (const auto &cell : this->get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          for (unsigned int i=0; i<points.size(); ++i)
            {
              const auto &x=points[i];
              if (!cell->bounding_box().point_inside(x))
                continue;
              const auto unit=this->get_mapping().transform_real_to_unit_cell(cell,x);
              FEValues<dim> probe(this->get_mapping(),this->get_fe(),Quadrature<dim>(unit),update_values|update_gradients);
              probe.reinit(cell);
              std::vector<double> p(1);
              std::vector<Stress> strain(1);
              probe[this->introspection().extractors.pressure].get_function_values(iterate,p);
              probe[this->introspection().extractors.velocities].get_function_symmetric_gradients(iterate,strain);
              const auto foot=profile.geometry.project(x);
              const auto &normal=profile.geometry.segment(foot.first_vertex).normal;
              const double d=-normal*((bulk_stress_offset(cell,x,unit)+material.viscous_stress(strain[0],x))*normal);
              observer->probe(i,x,cell->id(),material.normal_compression(x,p[0],-d),p[0],d);
            }
      observer->finish(outcome);
    };
    const auto comm = this->get_mpi_communicator();
    const auto report = [&](const char *outcome, const bool filtered)
    {
      if (!region)
        return;
      for (unsigned int inside=0; inside<2; ++inside)
        {
          const auto &e = worst[inside];
          const unsigned int count = Utilities::MPI::sum(e.count,comm);
          if (count == 0)
            {
              if (publishing)
                this->get_pcout() << "Fault contact closure " << outcome << " t_s=" << this->get_time()
                                  << " inside=" << inside << " raw_violations=0" << std::endl;
              continue;
            }
          const double priority = !e.count ? std::numeric_limits<double>::infinity() :
                                  std::isfinite(e.raw) ? e.raw : -std::numeric_limits<double>::infinity();
          const double minimum = Utilities::MPI::min(priority,comm);
          const auto winner = Utilities::MPI::min(priority==minimum ? Utilities::MPI::this_mpi_process(comm) :
                                                  numbers::invalid_unsigned_int,comm);
          std::ostringstream line;
          if (Utilities::MPI::this_mpi_process(comm) == winner)
            {
              line << std::setprecision(17) << "Fault contact closure " << outcome
                   << " t_s=" << this->get_time() << " dt_s=" << this->get_timestep()
                   << " inside=" << inside << " raw_violations=" << count
                   << " rank=" << winner << " cell=" << e.cell << " q=" << e.q
                   << " x_m=" << e.x << " raw_Pa=" << e.raw << " pressure_Pa=" << e.pressure
                   << " minus_tau_nn_Pa=" << e.negative_normal_stress;
              if (filtered)
                line << " filtered_Pa=" << samples[e.index].compression;
            }
          this->get_pcout() << Utilities::MPI::broadcast(comm,line.str(),winner) << std::endl;
        }
    };
    bool locally_closed = true, locally_finite = true;
    Point<dim> invalid_position;
    double invalid_pressure = 0.;
    for (const auto &cell : this->get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto first_sample = samples.size();
          fe.reinit(cell);
          fe[this->introspection().extractors.velocities].get_function_symmetric_gradients(iterate,strain_rate);
          fe[this->introspection().extractors.pressure].get_function_values(iterate,pressure);
          fe[this->introspection().extractors.compositional_fields[material.phase_field]].get_function_values(iterate,phase);
          const auto &parent = rotated_parent_stress.at(cell->id());
          for (unsigned int q=0; q<rule.size(); ++q)
            {
              const auto &x = fe.quadrature_point(q);
              const auto transfer = material.active_section().profile.sample(x,phase[q]);
              if (transfer.chi == 0.)
                continue;
              if (sampled_cells != nullptr)
                {
                  if (samples.size()==first_sample)
                    sampled_cells->push_back({cell,{}});
                  sampled_cells->back().quadrature_indices.push_back(q);
                }
              const auto &profile = material.active_section().profile;
              const auto slip_plane = profile.slip_plane(transfer.foot.first_vertex);
              const auto &frame = material.active_section().trace.segment(transfer.foot.first_vertex);
              const MaterialModel::Rheology::FaultMaxwellStress maxwell
              {
                material.maxwell_midpoint(x).stage_viscosity()
              };
              Stress stress = maxwell.trial_stress(Stress(), Utilities::Tensors::consistent_deviator(strain_rate[q]));
              if (material.interior_seed && this->get_timestep()>0. && !projected_response.empty())
                {
                  const auto &frozen=projected_response.at(cell->id());
                  for (unsigned int i=0; i<parent.size(); ++i)
                    stress += basis(q,i) * (frozen.stress[i] - material.viscous_stress(frozen.strain_rate[i],x));
                  // Remove the old slip contribution from the frozen stress.
                  // The section row supplies it at the speed being solved for.
                  const double projected_rate = transfer.rate(projected_rates);
                  stress = maxwell.stress_after_slip(stress, slip_plane, -transfer.chi * projected_rate);
                }
              else
                for (unsigned int i=0; i<parent.size(); ++i)
                  stress+=basis(q,i)*parent[i]*material.maxwell_midpoint(x).parent_weight();
              const auto &foot=transfer.foot;
              const Point<dim> position = material.active_section().trace.labels()[foot.first_vertex].position
                                          + (foot.xi*frame.length)*frame.tangent;
              const double compression = material.normal_compression(position,pressure[q],frame.normal*(stress*frame.normal));
              if (observer)
                observer->native(x,cell->id(),q,compression,pressure[q],-frame.normal*(stress*frame.normal));
              if (!(std::isfinite(compression) && compression>0.))
                {
                  const bool inside = region && region->point_inside(x,0.);
                  auto &e = worst[inside];
                  if (region && (e.count++ == 0 || (std::isfinite(e.raw) &&
                                                    (!std::isfinite(compression) || compression < e.raw))))
                    {
                      e.index = samples.size();
                      e.raw = compression;
                      e.pressure = pressure[q];
                      e.negative_normal_stress = -frame.normal*(stress*frame.normal);
                      e.x = x;
                      e.cell = cell->id();
                      e.q = q;
                    }
                  const auto &targets = material.prescribed_slip_speeds();
                  const bool eligible = inside && std::isfinite(compression) && material.normal_filter_length>0. &&
                                        !material.normal_stress.uses_adiabat() &&
                                        targets[foot.first_vertex] && targets[foot.first_vertex+1];
                  if (!eligible)
                    {
                      locally_closed = false;
                      locally_finite &= std::isfinite(compression);
                      invalid_position = position;
                      invalid_pressure = compression;
                    }
                }
              const double background_shear = foot.interpolate(material.label_background_shear[foot.first_vertex],
                                                               material.label_background_shear[foot.first_vertex+1]);
              samples.push_back({transfer,
                                 fe.JxW(q),
                                 background_shear + maxwell.resolved_shear(stress, slip_plane),
                                 compression,
                                 maxwell.shear_coefficient, compression
                                });
              if (material.normal_filter_length>0.)
                {
                  const auto &labels=material.active_section().trace.labels();
                  const auto &a=labels[foot.first_vertex].position;
                  const auto &b=labels[foot.first_vertex+1].position;
                  const double station=(x-a)*frame.tangent;
                  using Side=typename BulkPoint::GradientTrace;
                  const double tolerance=32.*std::numeric_limits<double>::epsilon()*
                                         (x.norm()+a.norm()+(x-a).norm()*(1.+(a.norm()+b.norm())/frame.length));
                  samples.back().gradient_trace = std::abs(station)<=tolerance ? Side::left_vertex :
                                                  std::abs(station-frame.length)<=tolerance ? Side::right_vertex :
                                                  station<0. || station>frame.length ? Side::constant_extension : Side::segment;
                }
            }
        }
    // The extrapolated Picard predictor can open an otherwise closed fault.
    // All ranks reject this trial before evaluating friction or staging rates.
    if (!Utilities::MPI::min(static_cast<unsigned int>(locally_closed),this->get_mpi_communicator()))
      {
        if (!observer || observer->needs_record(false)) report("rejected-raw",false);
        record("rejected-raw");
        if (material.normal_stress.uses_adiabat())
          {
            const auto comm = this->get_mpi_communicator();
            const auto owner = Utilities::MPI::min(locally_closed ? numbers::invalid_unsigned_int :
                                                   Utilities::MPI::this_mpi_process(comm),comm);
            std::ostringstream message;
            message << "Invalid adiabatic fault compression " << invalid_pressure << " Pa at trace position "
                    << invalid_position << " m. Friction requires finite positive compression.";
            const auto diagnostic = Utilities::MPI::broadcast(comm,message.str(),owner);
            AssertThrow(false,ExcMessage(diagnostic));
          }
        this->get_pcout() << "Fault trial requires finite, positive normal compression." << std::endl;
        if (Utilities::MPI::min(static_cast<unsigned int>(locally_finite),comm))
          throw ExcOpenFaultTrial();
        throw ExcNonlinearSolverNoConvergence();
      }
    if (material.normal_filter_length > 0.)
      {
        const auto coefficients = project_traction(samples,material.normal_filter_length,
                                                   [&](const BulkPoint &point)
        {
          return point.raw_compression-material.background_compression;
        });
        bool closed = true, finite = true;
        for (auto &point : samples)
          {
            point.compression = material.background_compression + point.transfer.rate(coefficients);
            closed &= point.compression > 0. && std::isfinite(point.compression);
            finite &= std::isfinite(point.compression);
          }
        if (!Utilities::MPI::min(static_cast<unsigned int>(closed),this->get_mpi_communicator()))
          {
            if (!observer || observer->needs_record(false)) report("rejected-filtered",true);
            record("rejected-filtered");
            this->get_pcout() << "Filtered trial requires finite positive compression." << std::endl;
            if (Utilities::MPI::min(static_cast<unsigned int>(finite),comm))
              throw ExcOpenFaultTrial();
            throw ExcNonlinearSolverNoConvergence();
          }
      }
    if (publishing)
      record("accepted");
    if (!observer || publishing)
      report(publishing ? "accepted" : "trial",material.normal_filter_length>0.);
    return samples;
  }

  // Solve (M + length² K) p = integral chi N value dA using the same bulk
  // samples as the friction rows. The absent end flux is homogeneous Neumann.
  template <int dim>
  std::vector<double> FaultStokesCoupling<dim>::project_traction(const std::vector<BulkPoint> &points,
                                                                 const double length,
                                                                 const std::function<double(const BulkPoint &)> &value) const
  {
    const auto &trace = material.active_section().trace;
    const unsigned int n = trace.labels().size();
    std::vector<double> diagonal(n), upper(n-1), rhs(n);
    for (const auto &point : points)
      {
        add_filter_matrix(point,trace,length,diagonal,upper);
        const auto &foot = point.transfer.foot;
        const double w = point.volume*point.transfer.chi;
        const double f = value(point);
        rhs[foot.first_vertex] += w*(1.-foot.xi)*f;
        rhs[foot.first_vertex+1] += w*foot.xi*f;
      }
    for (auto *row :
         {
           &diagonal,&upper,&rhs
         })
      Utilities::MPI::sum(*row,this->get_mpi_communicator(),*row);
    factor_section_matrix(diagonal,upper);
    solve_factored_section(diagonal,upper,rhs);
    return rhs;
  }

  template <int dim>
  typename FaultStokesCoupling<dim>::Stress
  FaultStokesCoupling<dim>::slip_stress(const Point<dim> &position, const double phase) const
  {
    const auto &profile = material.active_section().profile;
    const auto transfer = profile.sample(position,phase);
    return projected_slip_stress(transfer,profile.slip_plane(transfer.foot.first_vertex),
                                 material.maxwell_midpoint(position).stage_viscosity(),trial_rates);
  }

  template <int dim>
  SymmetricTensor<2,dim>
  FaultStokesCoupling<dim>::projected_slip_stress(const typename FaultPhaseProfile<dim>::Sample &transfer,
                                                  const SymmetricTensor<2,dim>                 &plane,
                                                  const double                                  coefficient,
                                                  const std::vector<double>                    &rates)
  {
    const MaterialModel::Rheology::FaultMaxwellStress maxwell {coefficient};
    return maxwell.stress_after_slip(Stress(),plane,transfer.chi * (transfer.rate(rates)-transfer.reference_speed));
  }

  template <int dim>
  void FaultStokesCoupling<dim>::project_boundary_slip_load(const LinearAlgebra::BlockVector &fields)
  {
    // On an affine Cartesian cell eps(v_Q2) belongs to tensor-product Q2.
    // Project the signed slip stress using the section measure: testing its
    // DGQ2 representation at Stokes Q3 then reproduces every Q8 shear row.
    const QGauss<dim> rule(section_quadrature_order);
    const auto &dg = stress_element();
    FullMatrix<double> projection(dg.n_dofs_per_cell(),rule.size());
    FETools::compute_projection_from_quadrature_points_matrix(dg,rule,rule,projection);
    FEValues<dim> fe(this->get_mapping(),this->get_fe(),rule,update_values | update_quadrature_points);
    const auto &field = this->introspection().extractors.compositional_fields[material.phase_field];
    std::vector<double> phase(rule.size());
    std::vector<Stress> slip(rule.size());
    const auto is_zero = [](const Stress &stress)
    {
      return stress == Stress();
    };
    boundary_slip_load.clear();
    for (const auto &cell : this->get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          fe.reinit(cell);
          fe[field].get_function_values(fields,phase);
          for (unsigned int q=0; q<rule.size(); ++q)
            slip[q] = slip_stress(fe.quadrature_point(q),phase[q]);
          if (std::all_of(slip.begin(),slip.end(),is_zero))
            continue;
          auto &coefficients = boundary_slip_load[cell->id()];
          coefficients.resize(dg.n_dofs_per_cell());
          FETools::compute_projection_from_quadrature_points(projection,slip,coefficients);
        }
  }

  template <int dim>
  typename FaultStokesCoupling<dim>::Stress
  FaultStokesCoupling<dim>::bulk_stress_offset(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                               const Point<dim> &position,
                                               const Point<dim> &unit) const
  {
    if (!projected_response.empty())
      {
        // For Cartesian Q2 velocity the test gradient lies in DGQ2. Integrating
        // its product with the Q8 mass projection at native Q3 gives exactly
        // the Q8 stress action. Keep the Picard viscous block implicit.
        Stress offset;
        const auto &frozen=projected_response.at(cell->id());
        for (unsigned int i=0; i<frozen.stress.size(); ++i)
          offset+=stress_element().shape_value(i,unit)*(frozen.stress[i]-material.viscous_stress(frozen.strain_rate[i],position));
        return offset;
      }
    return material.maxwell_midpoint(position).parent_weight() * parent_stress(cell,unit);
  }

  template <int dim>
  typename FaultStokesCoupling<dim>::Stress
  FaultStokesCoupling<dim>::parent_stress(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                          const Point<dim> &unit) const
  {
    Stress result;
    const auto &parent = rotated_parent_stress.at(cell->id());
    for (unsigned int i=0; i<parent.size(); ++i)
      result += stress_element().shape_value(i,unit)*parent[i];
    return result;
  }

  template <int dim>
  typename FaultStokesCoupling<dim>::Stress
  FaultStokesCoupling<dim>::stress_offset(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                          const Point<dim> &position,
                                          const double phase) const
  {
    const auto unit = this->get_mapping().transform_real_to_unit_cell(cell,position);
    auto offset = bulk_stress_offset(cell,position,unit);
    if (projected_response.empty())
      offset += slip_stress(position,phase);
    return offset;
  }

  template <int dim>
  typename FaultStokesCoupling<dim>::Stress
  FaultStokesCoupling<dim>::stokes_stress_offset(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                                 const Point<dim> &position,
                                                 const double phase) const
  {
    if (material.interior_seed)
      return stress_offset(cell,position,phase);
    const auto unit = this->get_mapping().transform_real_to_unit_cell(cell,position);
    auto offset = bulk_stress_offset(cell,position,unit);
    const auto load = boundary_slip_load.find(cell->id());
    if (load != boundary_slip_load.end())
      for (unsigned int i=0; i<load->second.size(); ++i)
        offset += stress_element().shape_value(i,unit)*load->second[i];
    return offset;
  }

  template <int dim>
  double FaultStokesCoupling<dim>::project_interior_response(const LinearAlgebra::BlockVector &iterate,
                                                             const bool compare_with_assembly)
  {
    const QGauss<dim> rule(8);
    const auto &dg=stress_element();
    FEValues<dim> fe(this->get_mapping(),this->get_fe(),rule,update_values|update_gradients|update_quadrature_points);
    FullMatrix<double> projection(dg.n_dofs_per_cell(),rule.size()),basis(rule.size(),dg.n_dofs_per_cell());
    FETools::compute_projection_from_quadrature_points_matrix(dg,rule,rule,projection);
    FETools::compute_interpolation_to_quadrature_points_matrix(dg,rule,basis);
    const auto &ex=this->introspection().extractors;
    std::vector<double> phase(rule.size());
    std::vector<Stress> strain_rate(rule.size()), physical(rule.size());
    double difference=0., scale=1.;
    for (const auto &cell:this->get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          fe.reinit(cell);
          fe[ex.velocities].get_function_symmetric_gradients(iterate,strain_rate);
          fe[ex.compositional_fields[material.phase_field]].get_function_values(iterate,phase);
          const auto &parent=rotated_parent_stress.at(cell->id());
          for (unsigned int q=0; q<rule.size(); ++q)
            {
              const auto &x = fe.quadrature_point(q);
              const auto transfer=material.active_section().profile.sample(x,phase[q]);
              const auto plane = material.active_section().profile.slip_plane(transfer.foot.first_vertex);
              const MaterialModel::Rheology::FaultMaxwellStress maxwell
              {
                material.maxwell_midpoint(x).stage_viscosity()
              };
              Stress rotated_parent;
              for (unsigned int i=0; i<parent.size(); ++i)
                rotated_parent += basis(q,i)*parent[i];
              const Stress predictor = maxwell.trial_stress(material.maxwell_midpoint(x).parent_weight() * rotated_parent,
                                                            Utilities::Tensors::consistent_deviator(strain_rate[q]));
              physical[q] = maxwell.stress_after_slip(predictor, plane, transfer.chi * (transfer.rate(trial_rates)-transfer.reference_speed));
            }
          auto &frozen=projected_response[cell->id()];
          std::vector<Stress> assembled;
          if (compare_with_assembly)
            assembled.swap(frozen.stress);
          frozen.strain_rate.resize(parent.size());
          frozen.stress.resize(parent.size());
          FETools::compute_projection_from_quadrature_points(projection,strain_rate,frozen.strain_rate);
          FETools::compute_projection_from_quadrature_points(projection,physical,frozen.stress);
          if (compare_with_assembly)
            for (unsigned int i=0; i<parent.size(); ++i)
              {
                scale=std::max(scale,frozen.stress[i].norm());
                difference=std::max(difference,(assembled[i]-frozen.stress[i]).norm());
              }
        }
    const auto comm=this->get_mpi_communicator();
    projected_rates=trial_rates;
    return compare_with_assembly ? Utilities::MPI::max(difference,comm)/Utilities::MPI::max(scale,comm) : 0.;
  }

  template <int dim>
  void FaultStokesCoupling<dim>::accept_step(LinearAlgebra::BlockVector &solution)
  {
    const double dt = this->get_timestep();
    if (material.record_section_tractions)
      {
        const auto points = sample_bulk(solution,nullptr,true);
        section_tractions[0] = project_traction(points,0.,[](const BulkPoint &p)
        {
          return p.raw_compression;
        });
        section_tractions[1] = project_traction(points,0.,[](const BulkPoint &p)
        {
          return p.compression;
        });
        section_tractions[2] = project_traction(points,0.,[&](const BulkPoint &p)
        {
          return p.driving_shear-p.stiffness*p.transfer.chi*(p.transfer.rate(trial_rates)-p.transfer.reference_speed);
        });
      }
    if (dt > 0.)
      {
        // Project the complete physical response: localized slip and cut Q1
        // knots generally lie outside DGQ2. The Cartesian cell Jacobian is constant.
        const auto &system = this->get_fe();
        const auto &intro = this->introspection();
        const QGauss<dim> rule(8);
        FullMatrix<double> projector(stress_element().n_dofs_per_cell(),rule.size());
        FETools::compute_projection_from_quadrature_points_matrix(stress_element(),rule,rule,projector);
        FEValues<dim> fe(this->get_mapping(),system,rule,update_values | update_gradients | update_quadrature_points);
        std::vector<Stress> strain_rate(rule.size()), physical(rule.size()), coefficients(stress_element().n_dofs_per_cell());
        std::vector<double> phase(rule.size());
        std::vector<types::global_dof_index> indices(system.n_dofs_per_cell());
        std::array<LinearAlgebra::Vector,3> owned;
        for (unsigned int c=0; c<3; ++c)
          owned[c].reinit(solution.block(intro.block_indices.compositional_fields[material.stress_fields[c]]).locally_owned_elements(),this->get_mpi_communicator());
        for (const auto &cell : this->get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              const auto cut = material.interior_seed ?
                               Quadrature<dim>() :
                               material.active_section().trace.cut_quadrature(cell->vertex(0),
                                                                              cell->vertex(GeometryInfo<dim>::vertices_per_cell-1));
              const auto project_endpoint_stress = [&](FEValues<dim> &values, const FullMatrix<double> &projection)
              {
                values.reinit(cell);
                strain_rate.resize(values.n_quadrature_points);
                phase.resize(values.n_quadrature_points);
                physical.resize(values.n_quadrature_points);
                values[intro.extractors.velocities].get_function_symmetric_gradients(solution,strain_rate);
                values[intro.extractors.compositional_fields[material.phase_field]].get_function_values(solution,phase);
                for (unsigned int q=0; q<values.n_quadrature_points; ++q)
                  physical[q]=material.endpoint_stress(cell,values.quadrature_point(q),phase[q],strain_rate[q]);
                FETools::compute_projection_from_quadrature_points(projection,physical,coefficients);
              };
              if (material.interior_seed)
                {
                  // Projection is linear. Recover endpoint DG moments from
                  // the converged Q8 stage moments and the same DG parent.
                  const auto &parent = rotated_parent_stress.at(cell->id());
                  const auto &stage = projected_response.at(cell->id()).stress;
                  for (unsigned int i=0; i<coefficients.size(); ++i)
                    coefficients[i] = MaterialModel::Rheology::MaxwellMidpoint::endpoint(parent[i], stage[i]);
                }
              else if (cut.size())
                {
                  FEValues<dim> cut_fe(this->get_mapping(),system,cut,fe.get_update_flags());
                  FullMatrix<double> cut_projector(coefficients.size(),cut.size());
                  FETools::compute_projection_from_quadrature_points_matrix(stress_element(),rule,cut,cut_projector);
                  project_endpoint_stress(cut_fe,cut_projector);
                }
              else
                project_endpoint_stress(fe,projector);
              cell->get_dof_indices(indices);
              for (unsigned int q=0; q<coefficients.size(); ++q)
                {
                  const auto &stress=coefficients[q];
                  for (unsigned int c=0; c<3; ++c)
                    {
                      const auto local = system.component_to_system_index(intro.component_indices.compositional_fields[material.stress_fields[c]],q);
                      const auto block = intro.block_indices.compositional_fields[material.stress_fields[c]];
                      owned[c][indices[local]-solution.get_block_indices().block_start(block)] = stress.access_raw_entry(c);
                    }
                }
            }
        for (unsigned int c=0; c<3; ++c)
          {
            owned[c].compress(VectorOperation::insert);
            solution.block(intro.block_indices.compositional_fields[material.stress_fields[c]]) = owned[c];
          }
      }
    material.accept_section_rates(trial_rates,dt);
  }

  template <int dim>
  void FaultStokesCoupling<dim>::BulkPoint::add_balance(const double speed,
                                                        const MaterialModel::Rheology::FaultTraction &resistance,
                                                        std::vector<double> &rhs,
                                                        std::vector<double> &diagonal,
                                                        std::vector<double> &upper,
                                                        std::vector<double> &scale) const
  {
    const auto j=transfer.foot.first_vertex;
    const double N[2]= {1.-transfer.foot.xi,transfer.foot.xi};
    // One chi enters local slip stress, another enters the virtual-work measure.
    const double slip_stiffness=stiffness*transfer.chi;
    transfer.add_load(volume*(driving_shear-slip_stiffness*(speed-transfer.reference_speed)-resistance.traction),rhs);
    transfer.add_load(volume*std::max(std::abs(driving_shear),std::abs(resistance.traction)),scale);
    const double tangent=volume*transfer.chi*(slip_stiffness+resistance.speed_derivative);
    for (unsigned int i=0; i<2; ++i)
      diagonal[j+i]+=tangent*N[i]*N[i];
    upper[j]+=tangent*N[0]*N[1];
  }

  template <int dim>
  std::vector<double> FaultStokesCoupling<dim>::initial_rates() const
  {
    const auto &labels = material.active_section().trace.labels();
    const auto &prescribed = material.prescribed_slip_speeds();
    AssertDimension(prescribed.size(),labels.size());
    std::vector<double> rates(labels.size());
    for (unsigned int j=0; j<rates.size(); ++j)
      rates[j] = prescribed[j].value_or(labels[j].rate);
    return rates;
  }

  template <int dim>
  double FaultStokesCoupling<dim>::minimum_speed() const
  {
    return material.minimum_speed;
  }

  template <int dim>
  void FaultStokesCoupling<dim>::set_newton_rates(const LinearAlgebra::BlockVector &iterate,
                                                  const std::vector<double>        &rates)
  {
    AssertThrow(!material.interior_seed,ExcMessage("Coupled Newton requires a boundary-spanning mature fault."));
    trial_rates = rates;
    rates_converged = false;
    project_boundary_slip_load(iterate);
  }

  template <int dim>
  typename FaultStokesCoupling<dim>::NewtonSystem
  FaultStokesCoupling<dim>::linearize_newton(const LinearAlgebra::BlockVector &iterate,
                                             const std::vector<double>        &rates) const
  {
    AssertThrow(!material.interior_seed,ExcMessage("Coupled Newton requires a boundary-spanning mature fault."));
    const auto &trace = material.active_section().trace;
    const unsigned int n = trace.labels().size();
    AssertDimension(rates.size(),n);
    for (const double v : rates)
      AssertThrow(std::isfinite(v) && v>=material.minimum_speed,
                  ExcMessage("Mature fault Newton trial rate below the admissible minimum."));

    NewtonSystem system(*this);
    system.residual.resize(n);
    system.scale.resize(n);
    system.diagonal.resize(n);
    system.upper.resize(n-1);
    const bool resolved_pressure = !material.normal_stress.uses_adiabat();
    const bool filtered = resolved_pressure && material.normal_filter_length>0.;
    if (filtered)
      {
        system.filter_diagonal.resize(n);
        system.filter_upper.resize(n-1);
        system.friction_mass_diagonal.resize(n);
        system.friction_mass_upper.resize(n-1);
      }

    // Sample the actual section residual once. Keep the Q8 indices to evaluate
    // the velocity/pressure test and trial functions at exactly those points.
    std::vector<SampledCell> support;
    const auto points = sample_bulk(iterate,&support);
    const auto &intro = this->introspection();
    const auto &fe = this->get_fe();
    const QGauss<dim> rule(section_quadrature_order);
    FEValues<dim> section_fe(this->get_mapping(),fe,rule,update_values | update_gradients);
    FEValues<dim> stokes_fe(this->get_mapping(),fe,intro.quadratures.velocities,update_gradients | update_JxW_values);
    const auto &vel = intro.extractors.velocities;
    const auto &p = intro.extractors.pressure;

    // A slip direction first creates Q8 stress samples, then DGQ2 coefficients,
    // then Q3 values seen by FaultStressLoad. Compose the same two maps here;
    // the Stokes quadrature is independent of the section quadrature.
    const auto &dg = stress_element();
    FullMatrix<double> projection(dg.n_dofs_per_cell(),rule.size());
    FETools::compute_projection_from_quadrature_points_matrix(dg,rule,rule,projection);
    FullMatrix<double> basis(stokes_fe.n_quadrature_points,dg.n_dofs_per_cell());
    FETools::compute_interpolation_to_quadrature_points_matrix(dg,intro.quadratures.velocities,basis);
    FullMatrix<double> projected_at_stokes(stokes_fe.n_quadrature_points,rule.size());
    basis.mmult(projected_at_stokes,projection);

    std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
    unsigned int first = 0;
    bool has_compression_slope = true;
    for (const auto &sampled : support)
      {
        const auto &cell = sampled.cell;
        auto &block = system.cells.emplace_back();
        const unsigned int count = sampled.quadrature_indices.size();
        for (unsigned int k=0; k<count; ++k)
          {
            const auto vertex = points[first+k].transfer.foot.first_vertex;
            block.vertices.push_back(vertex);
            block.vertices.push_back(vertex+1);
          }
        std::sort(block.vertices.begin(),block.vertices.end());
        block.vertices.erase(std::unique(block.vertices.begin(),block.vertices.end()),block.vertices.end());
        cell->get_dof_indices(indices);
        for (const auto &dof : intro.stokes_dof_info)
          block.dofs.push_back(indices[dof.local_dof_index]);
        const auto nr = block.vertices.size();
        const auto nd = block.dofs.size();
        block.shear.reinit(nr,nd);
        block.load.reinit(nr,nd);
        if (resolved_pressure)
          block.normal.reinit(nr,nd);
        // Quadrature samples of the projected stress produced by a unit speed
        // at each supported vertex. Its negative acts on the bulk RHS.
        std::vector<std::vector<Stress>> negative_slip_stress(nr,std::vector<Stress>(stokes_fe.n_quadrature_points));
        section_fe.reinit(cell);
        stokes_fe.reinit(cell);
        for (unsigned int k=0; k<count; ++k)
          {
            const auto &point = points[first+k];
            const auto q = sampled.quadrature_indices[k];
            const auto &foot = point.transfer.foot;
            const auto j = foot.first_vertex;
            const auto &normal = trace.segment(j).normal;
            const auto slip_plane = material.active_section().profile.slip_plane(j);
            const MaterialModel::Rheology::FaultMaxwellStress maxwell {point.stiffness};
            const double speed = point.transfer.rate(rates);
            const auto resistance = material.friction->at_speed(j,foot.xi,speed,point.compression);
            point.add_balance(speed,resistance,system.residual,system.diagonal,system.upper,system.scale);
            has_compression_slope &= !resolved_pressure || std::isfinite(resistance.compression_derivative);

            const double w = point.volume*point.transfer.chi;
            const double mu = resistance.compression_derivative;
            const double N[] = {1.-foot.xi,foot.xi};
            if (filtered)
              {
                add_filter_matrix(point,trace,material.normal_filter_length,system.filter_diagonal,system.filter_upper);
                for (unsigned int l=0; l<2; ++l)
                  system.friction_mass_diagonal[j+l] += w*mu*N[l]*N[l];
                system.friction_mass_upper[j] += w*mu*N[0]*N[1];
              }
            const unsigned int left = std::lower_bound(block.vertices.begin(),block.vertices.end(),j)-block.vertices.begin();
            for (unsigned int i=0; i<nd; ++i)
              {
                const auto local = intro.stokes_dof_info[i].local_dof_index;
                const auto strain = Utilities::Tensors::consistent_deviator(section_fe[vel].symmetric_gradient(local,q));
                const Stress delta_stress = maxwell.trial_stress(Stress(), strain);
                const double delta_shear = maxwell.resolved_shear(delta_stress, slip_plane);
                const double delta_compression = section_fe[p].value(local,q) - normal*(delta_stress*normal);
                for (unsigned int l=0; l<2; ++l)
                  {
                    block.shear(left+l,i) += w*N[l]*delta_shear;
                    if (resolved_pressure)
                      block.normal(left+l,i) += w*N[l]*(filtered ? 1. : mu)*delta_compression;
                  }
              }
            for (unsigned int l=0; l<2; ++l)
              {
                const auto slip_derivative = maxwell.stress_variation(Stress(), 1., slip_plane, point.transfer.chi*N[l]);
                for (unsigned int s=0; s<stokes_fe.n_quadrature_points; ++s)
                  negative_slip_stress[left+l][s] -= projected_at_stokes(s,q) * slip_derivative;
              }
          }
        for (unsigned int l=0; l<nr; ++l)
          for (unsigned int i=0; i<nd; ++i)
            for (unsigned int s=0; s<stokes_fe.n_quadrature_points; ++s)
              block.load(l,i) += stokes_fe.JxW(s)*(negative_slip_stress[l][s]*
                                                   stokes_fe[vel].symmetric_gradient(intro.stokes_dof_info[i].local_dof_index,s));
        first += count;
      }
    const auto comm = this->get_mpi_communicator();
    AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(has_compression_slope),comm),
                ExcMessage("Resolved-pressure Newton requires the fault law's derivative with respect to compression."));
    for (auto *band :
         {
           &system.residual,&system.scale,&system.diagonal,&system.upper
         })
      Utilities::MPI::sum(*band,comm,*band);
    if (filtered)
      {
        for (auto *band :
             {
               &system.filter_diagonal,&system.filter_upper,&system.friction_mass_diagonal,&system.friction_mass_upper
             })
          Utilities::MPI::sum(*band,comm,*band);
        factor_section_matrix(system.filter_diagonal,system.filter_upper);
      }

    // At the lower rate bound the virtual sliding direction is nonnegative.
    // Negative driving is balanced by a bound reaction; positive driving
    // releases this vertex at the next Newton linearization.
    system.active.resize(n);
    system.free_diagonal = system.diagonal;
    system.free_upper = system.upper;
    for (unsigned int j=0; j<n; ++j)
      {
        // The section arrays have been summed across ranks. Check before an
        // inactive/active mask or std::max can discard a nonfinite residual.
        AssertThrow(std::isfinite(system.residual[j]) && std::isfinite(system.scale[j]) &&
                    std::isfinite(system.diagonal[j]) && (j+1==n || std::isfinite(system.upper[j])),
                    ExcMessage("Nonfinite coupled fault force balance at material vertex "+std::to_string(j)+"."));
        AssertThrow(system.scale[j]>0.,ExcMessage("A material fault label has no resolved bulk support."));
        system.active[j] = rates[j]==material.minimum_speed && system.residual[j]<=0.;
        if (system.rate_correction_is_fixed(j))
          fix_rate_correction(j,system.free_diagonal,system.free_upper);
      }
    factor_section_matrix(system.free_diagonal,system.free_upper);
    return system;
  }

  template <int dim>
  bool FaultStokesCoupling<dim>::NewtonSystem::rate_correction_is_fixed(const unsigned int vertex) const
  {
    return coupling.material.prescribed_slip_speeds()[vertex].has_value() || active[vertex];
  }

  template <int dim>
  double FaultStokesCoupling<dim>::NewtonSystem::norm() const
  {
    double largest = 0.;
    for (unsigned int j=0; j<residual.size(); ++j)
      if (!rate_correction_is_fixed(j))
        largest = std::max(largest,std::abs(residual[j])/scale[j]);
    return largest;
  }

  template <int dim>
  std::vector<double>
  FaultStokesCoupling<dim>::NewtonSystem::rate_tangent(const std::vector<double> &direction) const
  {
    AssertDimension(direction.size(),diagonal.size());
    std::vector<double> row(direction.size());
    for (unsigned int j=0; j<row.size(); ++j)
      {
        row[j] += diagonal[j]*direction[j];
        if (j+1<row.size())
          {
            row[j] += upper[j]*direction[j+1];
            row[j+1] += upper[j]*direction[j];
          }
      }
    return row;
  }

  template <int dim>
  std::vector<double>
  FaultStokesCoupling<dim>::NewtonSystem::solve_rates(std::vector<double> rhs) const
  {
    AssertDimension(rhs.size(),diagonal.size());
    for (unsigned int j=0; j<rhs.size(); ++j)
      if (rate_correction_is_fixed(j))
        rhs[j]=0.;
    solve_factored_section(free_diagonal,free_upper,rhs);
    return rhs;
  }

  template <int dim>
  std::vector<double>
  FaultStokesCoupling<dim>::NewtonSystem::bulk_to_fault(const LinearAlgebra::BlockVector &direction) const
  {
    std::vector<double> row(diagonal.size()), normal(diagonal.size());
    for (const auto &block : cells)
      for (unsigned int i=0; i<block.dofs.size(); ++i)
        {
          const double value = direction[block.dofs[i]];
          for (unsigned int j=0; j<block.vertices.size(); ++j)
            {
              row[block.vertices[j]] += block.shear(j,i)*value;
              if (!block.normal.empty())
                normal[block.vertices[j]] += block.normal(j,i)*value;
            }
        }
    const auto comm = coupling.get_mpi_communicator();
    Utilities::MPI::sum(row,comm,row);
    if (!coupling.material.normal_stress.uses_adiabat())
      {
        Utilities::MPI::sum(normal,comm,normal);
        if (filter_diagonal.empty())
          for (unsigned int j=0; j<row.size(); ++j)
            row[j] -= normal[j];
        else
          {
            // G = shear - M_mu (M + ell² K)^(-1) normal. The friction
            // coefficient mu is evaluated at each Q8 point before assembly.
            solve_factored_section(filter_diagonal,filter_upper,normal);
            for (unsigned int j=0; j<row.size(); ++j)
              {
                row[j] -= friction_mass_diagonal[j]*normal[j];
                if (j+1<row.size())
                  {
                    row[j] -= friction_mass_upper[j]*normal[j+1];
                    row[j+1] -= friction_mass_upper[j]*normal[j];
                  }
              }
          }
      }
    return row;
  }

  template <int dim>
  void FaultStokesCoupling<dim>::NewtonSystem::add_slip_rhs(const std::vector<double> &direction,
                                                            LinearAlgebra::BlockVector &rhs) const
  {
    AssertDimension(direction.size(),diagonal.size());
    for (const auto &block : cells)
      {
        Vector<double> load(block.dofs.size());
        for (unsigned int j=0; j<block.vertices.size(); ++j)
          {
            const double rate = direction[block.vertices[j]];
            for (unsigned int i=0; i<block.dofs.size(); ++i)
              load[i] += block.load(j,i)*rate;
          }
        coupling.get_current_constraints().distribute_local_to_global(load,block.dofs,rhs);
      }
    rhs.compress(VectorOperation::add);
  }

  template <int dim>
  std::vector<double> FaultStokesCoupling<dim>::solve_rates(const LinearAlgebra::BlockVector &iterate) const
  {
    const auto points = sample_bulk(iterate);
    auto rates = initial_rates();
    const auto &prescribed = material.prescribed_slip_speeds();
    const unsigned int n = rates.size();

    for (unsigned int iteration=0; iteration<100; ++iteration)
      {
        std::vector<double> rhs(n), diagonal(n), upper(n-1), scale(n);
        for (const auto &point : points)
          {
            const auto &foot=point.transfer.foot;
            const double speed=point.transfer.rate(rates);
            const auto resistance=material.friction->at_speed(foot.first_vertex,foot.xi,speed,point.compression);
            point.add_balance(speed,resistance,rhs,diagonal,upper,scale);
          }

        for (auto *row :
             {
               &rhs,&diagonal,&upper,&scale
             })
          Utilities::MPI::sum(*row,this->get_mpi_communicator(),*row);
        double residual = 0.;
        for (unsigned int j=0; j<n; ++j)
          {
            AssertThrow(scale[j] > 0.,ExcMessage("A material fault label has no resolved bulk support."));
            if (prescribed[j].has_value())
              {
                // The assembled imbalance is the reaction of the imposed rate.
                fix_rate_correction(j,diagonal,upper);
                rhs[j] = 0.;
              }
            else
              residual = std::max(residual,std::abs(rhs[j])/scale[j]);
          }
        if (residual <= 64.*std::numeric_limits<double>::epsilon())
          return rates;

        // Eliminate the symmetric positive tridiagonal Q1 tangent in place.
        for (unsigned int j=1; j<n; ++j)
          {
            AssertThrow(diagonal[j-1] > 0.,ExcMessage("Singular fault section tangent."));
            const double multiplier = upper[j-1]/diagonal[j-1];
            diagonal[j] -= multiplier*upper[j-1];
            rhs[j] -= multiplier*rhs[j-1];
          }
        AssertThrow(diagonal.back() > 0.,ExcMessage("Singular fault section tangent."));
        rhs.back() /= diagonal.back();
        for (unsigned int j=n-1; j>0; --j)
          rhs[j-1] = (rhs[j-1]-upper[j-1]*rhs[j])/diagonal[j-1];

        double fraction = 1.;
        for (unsigned int j=0; j<n; ++j)
          if (rates[j]+rhs[j] < material.minimum_speed)
            fraction = std::min(fraction,.9*(rates[j]-material.minimum_speed)/(-rhs[j]));
        if (fraction <= 0.)
          {
            this->get_pcout() << "Fault section Newton correction reached the minimum admissible speed." << std::endl;
            throw ExcNonlinearSolverNoConvergence();
          }
        for (unsigned int j=0; j<n; ++j)
          rates[j] += fraction*rhs[j];
      }
    this->get_pcout() << "Fault Q1 section balance did not converge in 100 iterations." << std::endl;
    throw ExcNonlinearSolverNoConvergence();
  }


#define INSTANTIATE(dim) \
  template void Simulator<dim>::prepare_mature_stokes_stage(); \
  template class FaultStokesCoupling<dim>;
  ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
}
