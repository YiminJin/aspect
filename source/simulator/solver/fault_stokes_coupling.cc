/*
  This file is part of ASPECT, distributed under the GNU General Public
  License version 2 or later. See the file LICENSE for details.
*/

#include <aspect/simulator/solver/fault_stokes_coupling.h>
#include <aspect/reconstructed_fault/loading_reference.h>
#include <aspect/simulator/solver/fault_compression_observer.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/stress_fields.h>
#include <aspect/material_model/rheology/fault_maxwell.h>
#include <aspect/boundary_velocity/interface.h>
#include <aspect/simulator/assemblers/fault_stress.h>
#include <aspect/simulator/assemblers/stokes.h>
#include <aspect/simulator.h>
#include <aspect/prescribed_dilation/interface.h>
#include <aspect/mesh_refinement/interface.h>
#include <aspect/material_model/phase_field_fault/prescribed_contact_region.h>
#include <deal.II/fe/fe_tools.h>

namespace aspect
{
  namespace
  {
    // Only a finite opening can be an artifact of applying new wall values
    // to the initial bulk predictor. Later openings use ordinary recovery.
    class ExcOpenFaultTrial : public ExcNonlinearSolverNoConvergence
    {};
  }

  template <int dim>
  FaultStokesCoupling<dim>::FaultStokesCoupling(MaterialModel::PhaseFieldFault<dim> &material)
    : material(material)
  {}

  template <int dim>
  void FaultStokesCoupling<dim>::initialize()
  {
    const auto &dg = stress_element();
    stress_basis.reinit(section_rule.size(),dg.n_dofs_per_cell());
    FETools::compute_interpolation_to_quadrature_points_matrix(dg,section_rule,stress_basis);
    FETools::compute_projection_from_quadrature_points_matrix(dg,section_rule,section_rule,stress_projection);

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
      const auto finite = [](const double v)
      {
        return std::isfinite(v);
      };
      const bool valid = std::all_of(a.begin(),a.end(),finite) && std::all_of(b.begin(),b.end(),finite);
      AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(valid),this->get_mpi_communicator()),
                  ExcMessage("Nonfinite fault rate in the Picard convergence check."));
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
  void FaultStokesCoupling<dim>::prepare_parent(const Transport::CellStress      &transported,
                                                const LinearAlgebra::BlockVector &midpoint_phase)
  {
    const double physical_dt = this->get_timestep();
    material.stage_pressure = material.normal_stress.stage_pressure_function(material);
    rates_converged = false;
    trial_rates = initial_rates();
    const bool valid = std::all_of(trial_rates.begin(),trial_rates.end(),[](const double rate)
    {
      return std::isfinite(rate);
    });
    AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(valid),this->get_mpi_communicator()),
                ExcMessage("Nonfinite fault rate in incoming or prescribed data."));
    pending_contact_report.clear();
    if (const auto *observer = dynamic_cast<const FaultCompressionObserver<dim> *>(
                                 FaultLoadingReference<dim>::get(this->get_boundary_velocity_manager())))
      observer->discard_pending();

    const auto &dg = stress_element();
    FEValues<dim> fe(this->get_mapping(),this->get_fe(),section_rule,update_values | update_gradients | update_quadrature_points);
    const auto &fields = this->get_old_solution();
    const auto &extract = this->introspection().extractors;
    std::vector<Tensor<2,dim>> gradients(section_rule.size());
    std::array<std::vector<double>,3> components;
    for (auto &v : components)
      v.resize(section_rule.size());
    std::vector<Stress> rotated(section_rule.size());
    std::vector<double> phase(section_rule.size());

    rotated_parent_stress.clear();
    projected_response.clear();
    for (const auto &cell : this->get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          fe.reinit(cell);
          fe[extract.velocities].get_function_gradients(fields,gradients);
          fe[extract.compositional_fields[material.phase_field]].get_function_values(midpoint_phase,phase);
          if (physical_dt == 0.)
            for (unsigned int c=0; c<3; ++c)
              fe[extract.compositional_fields[material.stress_fields[c]]].get_function_values(fields,components[c]);
          else
            {
              const auto &coefficients = transported.at(cell->id());
              for (unsigned int c=0; c<3; ++c)
                for (unsigned int q=0; q<section_rule.size(); ++q)
                  {
                    components[c][q] = 0.;
                    for (unsigned int i=0; i<coefficients.size(); ++i)
                      components[c][q] += stress_basis(q,i)*coefficients[i].access_raw_entry(c);
                  }
            }
          for (unsigned int q=0; q<section_rule.size(); ++q)
            {
              Stress parent;
              for (unsigned int c=0; c<3; ++c)
                parent.access_raw_entry(c) = components[c][q];
              Tensor<2,dim> slip;
              if (physical_dt>0.)
                {
                  const auto transfer = material.mechanical_phase_profile().sample(fe.quadrature_point(q),phase[q]);
                  slip = material.mechanical_phase_profile().slip_gradient(transfer, transfer.rate(trial_rates)-transfer.reference_speed);
                }
              rotated[q] = material.rotate_parent_stress(parent,gradients[q],slip,.5*physical_dt);
            }
          auto &coefficients = rotated_parent_stress[cell->id()];
          coefficients.resize(dg.n_dofs_per_cell());
          FETools::compute_projection_from_quadrature_points(stress_projection,rotated,coefficients);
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

  // One raw contact check per FE iterate. Only the two local extrema
  // need extra context for the collective diagnostic.
  template <int dim>
  struct FaultStokesCoupling<dim>::RawContact
  {
    std::optional<BoundingBox<dim>> region;
    const FaultCompressionObserver<dim> *observer = nullptr;
    bool closed = true, finite = true;
    bool valid_weights = true, valid_balance = true;
    Point<dim> invalid_position;
    double invalid_pressure = 0.;

    // Nonfinite raw values take precedence. The sample index locates the
    // filtered value without storing extra context at every quadrature point.
    struct Excursion
    {
      unsigned int count = 0;
      std::size_t index = 0;
      double raw = 0., pressure = 0., negative_normal_stress = 0.;
      Point<dim> x;
      CellId cell;
      unsigned int q = 0;

      bool is_worse(const double compression) const
      {
        return count==0 || (std::isfinite(raw) && (!std::isfinite(compression) || compression<raw));
      }
    };
    std::array<Excursion,2> worst;

    void report(const FaultStokesCoupling<dim> &coupling,
                const std::vector<BulkPoint>  &samples,
                std::string                   *contact_report,
                const char                    *outcome,
                bool                           filtered) const;
  };

  template <int dim>
  void FaultStokesCoupling<dim>::RawContact::report(const FaultStokesCoupling<dim> &coupling,
                                                    const std::vector<BulkPoint>  &samples,
                                                    std::string                   *contact_report,
                                                    const char                    *outcome,
                                                    const bool                     filtered) const
  {
    if (!region)
      return;
    const auto comm = coupling.get_mpi_communicator();
    std::ostringstream messages;
    for (unsigned int inside=0; inside<2; ++inside)
      {
        const auto &e = worst[inside];
        const unsigned int count = Utilities::MPI::sum(e.count,comm);
        if (count == 0)
          {
            if (contact_report)
              messages << "Fault contact closure " << outcome << " t_s=" << coupling.get_time()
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
                 << " t_s=" << coupling.get_time() << " dt_s=" << coupling.get_timestep()
                 << " inside=" << inside << " raw_violations=" << count
                 << " rank=" << winner << " cell=" << e.cell << " q=" << e.q
                 << " x_m=" << e.x << " raw_Pa=" << e.raw << " pressure_Pa=" << e.pressure
                 << " minus_tau_nn_Pa=" << e.negative_normal_stress;
            if (filtered)
              line << " filtered_Pa=" << samples[e.index].compression;
          }
        messages << Utilities::MPI::broadcast(comm,line.str(),winner) << '\n';
      }
    if (contact_report && std::string(outcome)=="accepted")
      *contact_report = messages.str();
    else
      coupling.get_pcout() << messages.str();
  }

  template <int dim>
  void FaultStokesCoupling<dim>::record_compression_probes(const LinearAlgebra::BlockVector &iterate,
                                                           const RawContact                 &contact,
                                                           const std::string                &outcome) const
  {
    const auto *observer = contact.observer;
    if (!observer || !observer->needs_record(outcome=="accepted"))
      return;
    const auto points=observer->probe_positions();
    const auto &profile=material.mechanical_phase_profile();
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
  }

  template <int dim>
  std::vector<typename FaultStokesCoupling<dim>::BulkPoint>
  FaultStokesCoupling<dim>::sample_owned_points(const LinearAlgebra::BlockVector &iterate,
                                                std::vector<SampledCell>         *sampled_cells,
                                                RawContact                       &contact) const
  {
    FEValues<dim> fe(this->get_mapping(),this->get_fe(),section_rule,update_values | update_gradients | update_quadrature_points | update_JxW_values);
    std::vector<Stress> strain_rate(section_rule.size());
    std::vector<double> pressure(section_rule.size()), phase(section_rule.size());
    std::vector<BulkPoint> samples;
    const auto &profile = material.mechanical_phase_profile();
    for (const auto &cell : this->get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto first_sample = samples.size();
          fe.reinit(cell);
          fe[this->introspection().extractors.velocities].get_function_symmetric_gradients(iterate,strain_rate);
          fe[this->introspection().extractors.pressure].get_function_values(iterate,pressure);
          fe[this->introspection().extractors.compositional_fields[material.phase_field]].get_function_values(iterate,phase);
          const auto &parent = rotated_parent_stress.at(cell->id());
          for (unsigned int q=0; q<section_rule.size(); ++q)
            {
              const auto &x = fe.quadrature_point(q);
              const auto transfer = profile.sample(x,phase[q]);
              if (transfer.chi == 0.)
                continue;
              if (sampled_cells != nullptr)
                {
                  if (samples.size()==first_sample)
                    sampled_cells->push_back({cell,{}});
                  sampled_cells->back().quadrature_indices.push_back(q);
                }
              const auto &foot = transfer.foot;
              const auto slip_plane = profile.slip_plane(foot.first_vertex);
              const auto &frame = profile.geometry.segment(foot.first_vertex);
              const auto stage = material.maxwell_stage_coefficients(x);
              const MaterialModel::Rheology::FaultMaxwellStress maxwell
              {
                stage.stage_viscosity()
              };
              Stress stress = maxwell.trial_stress(Stress(), Utilities::Tensors::consistent_deviator(strain_rate[q]));
              if (material.interior_seed && this->get_timestep()>0. && !projected_response.empty())
                {
                  const auto &frozen=projected_response.at(cell->id());
                  for (unsigned int i=0; i<parent.size(); ++i)
                    stress += stress_basis(q,i) * (frozen.stress[i] - material.viscous_stress(frozen.strain_rate[i],x));
                  // Remove the old slip contribution from the frozen stress.
                  // The section row supplies it at the speed being solved for.
                  const double projected_rate = transfer.rate(projected_rates);
                  stress = maxwell.stress_after_slip(stress, slip_plane, -transfer.chi * projected_rate);
                }
              else
                for (unsigned int i=0; i<parent.size(); ++i)
                  stress += stress_basis(q,i)*parent[i]*stage.parent_weight();


              const Point<dim> position = profile.geometry.labels()[foot.first_vertex].position
                                          + (foot.xi*frame.length)*frame.tangent;
              const double normal_stress = frame.normal*(stress*frame.normal);
              const double compression = material.normal_compression(position,pressure[q],normal_stress);
              const double background_shear = foot.interpolate(material.label_background_shear);
              samples.push_back({transfer,
                                 fe.JxW(q),
                                 background_shear + maxwell.resolved_shear(stress, slip_plane),
                                 compression,
                                 maxwell.shear_coefficient, compression
                                });
              contact.valid_weights &= samples.back().has_valid_weight();
              contact.valid_balance &= std::isfinite(transfer.reference_speed) &&
                                       std::isfinite(samples.back().driving_shear) && std::isfinite(samples.back().stiffness);

              // Only a finite, prescribed pair in the designated region can
              // rely on the filter to close a raw opening.
              if (contact.observer)
                contact.observer->native(x,cell->id(),q,compression,pressure[q],-normal_stress);
              if (!(std::isfinite(compression) && compression>0.))
                {
                  const bool inside = contact.region && contact.region->point_inside(x,0.);
                  if (contact.region)
                    {
                      auto &worst = contact.worst[inside];
                      if (worst.is_worse(compression))
                        worst = {worst.count,samples.size()-1,compression,pressure[q],-normal_stress,x,cell->id(),q};
                      ++worst.count;
                    }
                  const auto &targets = material.prescribed_slip_speeds();
                  const bool eligible = inside && std::isfinite(compression) && material.normal_filter_length>0. &&
                                        !material.normal_stress.uses_adiabat() &&
                                        targets[foot.first_vertex] && targets[foot.first_vertex+1];
                  if (!eligible)
                    {
                      contact.closed = false;
                      contact.finite &= std::isfinite(compression);
                      contact.invalid_position = position;
                      contact.invalid_pressure = compression;
                    }
                }

              if (material.normal_filter_length>0.)
                {
                  const auto &labels=profile.geometry.labels();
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
    return samples;
  }

  template <int dim>
  std::vector<typename FaultStokesCoupling<dim>::BulkPoint>
  FaultStokesCoupling<dim>::sample_bulk(const LinearAlgebra::BlockVector &iterate,
                                        std::vector<SampledCell>         *sampled_cells,
                                        std::string                      *contact_report) const
  {
    RawContact contact;
    if (allow_filtered_contact_closure)
      {
        for (const auto &plugin : this->get_mesh_refinement_manager().get_active_plugins())
          if (const auto *provider = dynamic_cast<const PrescribedContactRegion<dim> *>(plugin.get()))
            {
              const auto box = provider->prescribed_contact_region();
              AssertThrow(!box || !contact.region, ExcMessage("Multiple prescribed contact regions."));
              if (box)
                contact.region = box;
            }
        AssertThrow(contact.region, ExcMessage("Filtered prescribed contact closure requires a physical region from the mesh plugin."));
      }

    contact.observer = dynamic_cast<const FaultCompressionObserver<dim> *>(
                         FaultLoadingReference<dim>::get(this->get_boundary_velocity_manager()));
    if (contact.observer)
      contact.observer->begin_evaluation();

    auto samples = sample_owned_points(iterate,sampled_cells,contact);
    const auto comm = this->get_mpi_communicator();
    // The extrapolated Picard predictor can open an otherwise closed fault.
    // All ranks reject this trial before evaluating friction or staging rates.
    // Invalid measures must not enter the contact projection or be mistaken
    // for an open predictor that Picard can equilibrate.
    const unsigned int local[] = {contact.valid_weights,contact.closed};
    unsigned int global[2];
    Utilities::MPI::min(local,comm,global);
    AssertThrow(global[0],ExcMessage("Invalid fault section quadrature weight."));
    if (!global[1])
      {
        if (!contact.observer || contact.observer->needs_record(false))
          contact.report(*this,samples,contact_report,"rejected-raw",false);
        record_compression_probes(iterate,contact,"rejected-raw");
        if (material.normal_stress.uses_adiabat())
          {
            const auto owner = Utilities::MPI::min(contact.closed ? numbers::invalid_unsigned_int :
                                                   Utilities::MPI::this_mpi_process(comm),comm);
            std::ostringstream message;
            message << "Invalid adiabatic fault compression " << contact.invalid_pressure << " Pa at trace position "
                    << contact.invalid_position << " m. Friction requires finite positive compression.";
            const auto diagnostic = Utilities::MPI::broadcast(comm,message.str(),owner);
            AssertThrow(false,ExcMessage(diagnostic));
          }
        this->get_pcout() << "Fault trial requires finite, positive normal compression." << std::endl;
        if (Utilities::MPI::min(static_cast<unsigned int>(contact.finite),comm))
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
        if (!Utilities::MPI::min(static_cast<unsigned int>(closed),comm))
          {
            if (!contact.observer || contact.observer->needs_record(false))
              contact.report(*this,samples,contact_report,"rejected-filtered",true);
            record_compression_probes(iterate,contact,"rejected-filtered");
            this->get_pcout() << "Filtered trial requires finite positive compression." << std::endl;
            if (Utilities::MPI::min(static_cast<unsigned int>(finite),comm))
              throw ExcOpenFaultTrial();
            throw ExcNonlinearSolverNoConvergence();
          }
      }
    AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(contact.valid_balance),comm),
                ExcMessage("Nonfinite fault section sample."));
    if (contact_report)
      record_compression_probes(iterate,contact,"accepted");
    if (!contact.observer || contact_report)
      contact.report(*this,samples,contact_report,contact_report ? "accepted" : "trial",material.normal_filter_length>0.);
    return samples;
  }

  template <int dim>
  typename FaultStokesCoupling<dim>::Stress
  FaultStokesCoupling<dim>::slip_stress(const Point<dim> &position, const double phase) const
  {
    const auto &profile = material.mechanical_phase_profile();
    const auto transfer = profile.sample(position,phase);
    return projected_slip_stress(transfer,profile.slip_plane(transfer.foot.first_vertex),
                                 material.maxwell_stage_coefficients(position).stage_viscosity(),trial_rates);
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
    const auto &dg = stress_element();
    FEValues<dim> fe(this->get_mapping(),this->get_fe(),section_rule,update_values | update_quadrature_points);
    const auto &field = this->introspection().extractors.compositional_fields[material.phase_field];
    std::vector<double> phase(section_rule.size());
    std::vector<Stress> slip(section_rule.size());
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
          for (unsigned int q=0; q<section_rule.size(); ++q)
            slip[q] = slip_stress(fe.quadrature_point(q),phase[q]);
          if (std::all_of(slip.begin(),slip.end(),is_zero))
            continue;
          auto &coefficients = boundary_slip_load[cell->id()];
          coefficients.resize(dg.n_dofs_per_cell());
          FETools::compute_projection_from_quadrature_points(stress_projection,slip,coefficients);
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
    return material.maxwell_stage_coefficients(position).parent_weight() * parent_stress(cell,unit);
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
    FEValues<dim> fe(this->get_mapping(),this->get_fe(),section_rule,update_values|update_gradients|update_quadrature_points);
    const auto &ex=this->introspection().extractors;
    std::vector<double> phase(section_rule.size());
    std::vector<Stress> strain_rate(section_rule.size()), physical(section_rule.size());
    double difference=0., scale=1.;
    bool valid_projection = true;
    for (const auto &cell:this->get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          fe.reinit(cell);
          fe[ex.velocities].get_function_symmetric_gradients(iterate,strain_rate);
          fe[ex.compositional_fields[material.phase_field]].get_function_values(iterate,phase);
          const auto &parent=rotated_parent_stress.at(cell->id());
          for (unsigned int q=0; q<section_rule.size(); ++q)
            {
              const auto &x = fe.quadrature_point(q);
              const auto transfer=material.mechanical_phase_profile().sample(x,phase[q]);
              const auto plane = material.mechanical_phase_profile().slip_plane(transfer.foot.first_vertex);
              const MaterialModel::Rheology::FaultMaxwellStress maxwell
              {
                material.maxwell_stage_coefficients(x).stage_viscosity()
              };
              Stress rotated_parent;
              for (unsigned int i=0; i<parent.size(); ++i)
                rotated_parent += stress_basis(q,i)*parent[i];
              const Stress predictor = maxwell.trial_stress(material.maxwell_stage_coefficients(x).parent_weight() * rotated_parent,
                                                            Utilities::Tensors::consistent_deviator(strain_rate[q]));
              physical[q] = maxwell.stress_after_slip(predictor, plane, transfer.chi * (transfer.rate(trial_rates)-transfer.reference_speed));
            }
          auto &frozen=projected_response[cell->id()];
          std::vector<Stress> assembled;
          if (compare_with_assembly)
            assembled.swap(frozen.stress);
          frozen.strain_rate.resize(parent.size());
          frozen.stress.resize(parent.size());
          FETools::compute_projection_from_quadrature_points(stress_projection,strain_rate,frozen.strain_rate);
          FETools::compute_projection_from_quadrature_points(stress_projection,physical,frozen.stress);
          // Check each local coefficient before std::max can hide a NaN.
          // The norm itself can overflow even when every component is finite.
          for (unsigned int i=0; i<parent.size(); ++i)
            {
              const double magnitude = frozen.stress[i].norm();
              valid_projection &= std::isfinite(magnitude) && std::isfinite(frozen.strain_rate[i].norm());
              if (compare_with_assembly)
                {
                  const double change = (assembled[i]-frozen.stress[i]).norm();
                  valid_projection &= std::isfinite(change);
                  if (!valid_projection)
                    continue;
                  scale = std::max(scale,magnitude);
                  difference = std::max(difference,change);
                }
            }
        }
    const auto comm=this->get_mpi_communicator();
    AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(valid_projection),comm),
                ExcMessage("Nonfinite interior fault projection or projection norm."));
    projected_rates=trial_rates;
    return compare_with_assembly ? Utilities::MPI::max(difference,comm)/Utilities::MPI::max(scale,comm) : 0.;
  }

  template <int dim>
  void FaultStokesCoupling<dim>::measure_section_tractions(const LinearAlgebra::BlockVector &solution)
  {
    if (material.record_section_tractions)
      {
        const auto points = sample_bulk(solution,nullptr,&pending_contact_report);
        trial_tractions[0] = project_traction(points,0.,[](const BulkPoint &p)
        {
          return p.raw_compression;
        });
        trial_tractions[1] = project_traction(points,0.,[](const BulkPoint &p)
        {
          return p.compression;
        });
        trial_tractions[2] = project_traction(points,0.,[&](const BulkPoint &p)
        {
          return p.mechanical_shear(p.transfer.rate(trial_rates));
        });
      }
  }

  template <int dim>
  Transport::CellStress FaultStokesCoupling<dim>::recover_endpoint(const LinearAlgebra::BlockVector &solution)
  {
    // Tractions belong to the converged midpoint solve, before endpoint recovery.
    measure_section_tractions(solution);
    Transport::CellStress recovered;
    if constexpr (dim==2)
      {
        const auto &system = this->get_fe();
        const auto &extract = this->introspection().extractors;
        const auto &phase_field = extract.compositional_fields[material.phase_field];
        const auto flags = update_values | update_gradients | update_quadrature_points;
        FEValues<dim> section_values(this->get_mapping(),system,section_rule,flags);
        std::vector<double> phase(section_rule.size());
        std::vector<Stress> strain_rates(section_rule.size()), stresses(section_rule.size());

        // On a boundary-spanning fault the slip term may lie outside DGQ2.
        // Evaluate the full Maxwell endpoint in the midpoint frame first.
        const auto project_boundary_endpoint = [&](const auto               &cell,
                                                   FEValues<dim>            &values,
                                                   const FullMatrix<double> &projection,
                                                   std::vector<Stress>      &coefficients)
        {
          values.reinit(cell);
          strain_rates.resize(values.n_quadrature_points);
          phase.resize(values.n_quadrature_points);
          stresses.resize(values.n_quadrature_points);
          values[extract.velocities].get_function_symmetric_gradients(solution,strain_rates);
          values[phase_field].get_function_values(solution,phase);
          for (unsigned int q=0; q<values.n_quadrature_points; ++q)
            stresses[q] = material.endpoint_stress(cell,values.quadrature_point(q),phase[q],strain_rates[q]);
          FETools::compute_projection_from_quadrature_points(projection,stresses,coefficients);
        };

        // Advance the orientation for the remaining half-step with the same
        // accepted velocity gradient and parent rates as on the incoming leg.
        const double half_step = .5*this->get_timestep();
        const auto parent_rates = initial_rates();
        const auto &profile = material.mechanical_phase_profile();
        std::vector<Tensor<2,dim>> old_gradients(section_rule.size());
        const auto rotate_to_endpoint_frame = [&](const auto &cell, std::vector<Stress> &coefficients)
        {
          section_values.reinit(cell);
          section_values[extract.velocities].get_function_gradients(this->get_old_solution(),old_gradients);
          phase.resize(section_rule.size());
          section_values[phase_field].get_function_values(solution,phase);
          stresses.resize(section_rule.size());
          for (unsigned int q=0; q<section_rule.size(); ++q)
            {
              Stress endpoint;
              for (unsigned int i=0; i<coefficients.size(); ++i)
                endpoint += stress_basis(q,i)*coefficients[i];
              const auto transfer = profile.sample(section_values.quadrature_point(q),phase[q]);
              const auto slip_gradient = profile.slip_gradient(transfer,transfer.rate(parent_rates)-transfer.reference_speed);
              stresses[q] = material.rotate_parent_stress(endpoint,old_gradients[q],slip_gradient,half_step);
            }
          FETools::compute_projection_from_quadrature_points(stress_projection,stresses,coefficients);
        };

        for (const auto &cell : this->get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              auto &coefficients = recovered[cell->id()];
              coefficients.resize(stress_element().n_dofs_per_cell());
              if (material.interior_seed)
                {
                  // The interior solve already projected the complete stage.
                  // Both tensors are in the midpoint frame, so 2*stage-parent
                  // applies directly to coefficients of the same DG basis.
                  const auto &parent = rotated_parent_stress.at(cell->id());
                  const auto &stage = projected_response.at(cell->id()).stress;
                  for (unsigned int i=0; i<coefficients.size(); ++i)
                    coefficients[i] = MaterialModel::Rheology::MaxwellStageCoefficients::endpoint(parent[i],stage[i]);
                }
              else
                {
                  const auto &trace = material.active_section().trace;
                  const auto cut = trace.cut_quadrature(cell->vertex(0),cell->vertex(GeometryInfo<dim>::vertices_per_cell-1));
                  if (cut.size() == 0)
                    project_boundary_endpoint(cell,section_values,stress_projection,coefficients);
                  else
                    {
                      FEValues<dim> cut_values(this->get_mapping(),system,cut,flags);
                      FullMatrix<double> cut_projection;
                      FETools::compute_projection_from_quadrature_points_matrix(stress_element(),section_rule,cut,cut_projection);
                      project_boundary_endpoint(cell,cut_values,cut_projection,coefficients);
                    }
                }
              rotate_to_endpoint_frame(cell,coefficients);
            }
      }
    post_stress_recovery(recovered);
    return recovered;
  }

  template <int dim>
  void FaultStokesCoupling<dim>::accept_step(LinearAlgebra::BlockVector &solution)
  {
    const double dt = this->get_timestep();
    if (dt==0.)
      measure_section_tractions(solution);
    section_tractions = trial_tractions;
    material.accept_section_rates(trial_rates,dt);

    // Both recovery and the timestep manager can veto an already sampled
    // midpoint. Only this notification identifies the accepted observation.
    if (material.record_section_tractions)
      {
        if (const auto *observer = dynamic_cast<const FaultCompressionObserver<dim> *>(
                                     FaultLoadingReference<dim>::get(this->get_boundary_velocity_manager())))
          observer->publish_pending();
        this->get_pcout() << pending_contact_report;
      }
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
  void FaultStokesCoupling<dim>::set_trial_rates(const LinearAlgebra::BlockVector &iterate,
                                                 const std::vector<double>        &rates)
  {
    AssertThrow(!material.interior_seed,ExcMessage("Coupled Newton requires a boundary-spanning mature fault."));
    trial_rates = rates;
    rates_converged = false;
    project_boundary_slip_load(iterate);
  }



#define INSTANTIATE(dim) \
  template class FaultStokesCoupling<dim>;
  ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
}
