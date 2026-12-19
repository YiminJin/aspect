/*
  This file is part of ASPECT, distributed under the GNU General Public
  License version 2 or later. See the file LICENSE for details.
*/

#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/reconstructed_fault/loading_reference.h>
#include <aspect/material_model/phase_field_fault/slip_speed_prescription.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/cohesive_curve_history.h>
#include <aspect/reconstructed_fault/fault_vertex_table.h>
#include <aspect/adiabatic_conditions/interface.h>
#include <aspect/boundary_composition/interface.h>
#include <aspect/simulator/solver/dg_transport.h>
#include <aspect/simulator/solver/explicit_composition.h>
#include <aspect/time_stepping/step_interval.h>
#include <aspect/material_model/rheology/fault_resistance.h>
#include <aspect/material_model/rheology/fault_maxwell.h>
#include <aspect/simulator/assemblers/fault_stress.h>
#include <aspect/simulator_signals.h>
#include <aspect/utilities.h>
#include <aspect/geometry_model/box.h>
#include <aspect/geometry_model/initial_topography_model/zero_topography.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/physics/transformations.h>

namespace aspect
{
  namespace MaterialModel
  {
    namespace
    {
      /** Tension-positive endpoint deviatoric stress and its magnitude in Pa. */
      template <int dim>
      struct FaultPhysicalStress : NamedAdditionalMaterialOutputs<dim>
      {
        explicit FaultPhysicalStress(const unsigned int n_points)
          : NamedAdditionalMaterialOutputs<dim>({"fault_tau_xx", "fault_tau_yy", "fault_tau_xy", "fault_tau_zz", "fault_tau_magnitude"}, n_points)
        {}
      };
    }

    template <int dim>
    void PhaseFieldFault<dim>::create_additional_named_outputs(MaterialModelOutputs<dim> &out) const
    {
      if (!out.template has_additional_output_object<FaultPhysicalStress<dim>>())
        out.additional_outputs.push_back(std::make_unique<FaultPhysicalStress<dim>>(out.n_evaluation_points()));
    }

    template <int dim>
    PhaseFieldFault<dim>::PhaseFieldFault() = default;

    template <int dim>
    PhaseFieldFault<dim>::~PhaseFieldFault() = default;

    template <int dim>
    const GrowingFault::CohesiveCurveHistory<dim> &PhaseFieldFault<dim>::cohesive_history() const
    {
      AssertThrow(curve_history, ExcMessage("This operation requires coupled phase mechanics and native cohesive history."));
      return *curve_history;
    }

    template <int dim>
    void PhaseFieldFault<dim>::stage_cohesive_endpoint(GrowingFault::History &&endpoint, const GrowingFault::Balance &balance)
    {
      AssertThrow(curve_history, ExcMessage("This operation requires coupled phase mechanics and native cohesive history."));
      curve_history->stage_candidate(std::move(endpoint), balance);
    }

    template <int dim>
    typename PhaseFieldFault<dim>::RatePrediction PhaseFieldFault<dim>::timestep_rates() const
    {
      RatePrediction rates {curve_history ? curve_history->friction() :*friction, {}, {}};
      if (curve_history)
        {
          if (!curve_history->has_native_history())
            return rates;
          if (curve_history->stationary_layout())
            {
              rates.parent = curve_history->history().stationary->rates();
              if (const auto *endpoint = curve_history->staged_endpoint())
                rates.completed = endpoint->stationary->rates();
              return rates;
            }
          rates.parent = rates.law.curve_material_rates(curve_history->history().vertex_rates);
          if (const auto *endpoint = curve_history->staged_endpoint())
            rates.completed = rates.law.curve_material_rates(endpoint->vertex_rates);
        }
      else
        {
          for (const auto &label : labels())
            rates.parent.push_back(label.rate);
          if (const auto *endpoint = coupling->converged_rates())
            rates.completed = *endpoint;
        }
      return rates;
    }

    template <int dim>
    Transport::StressInflow PhaseFieldFault<dim>::stress_inflow() const
    {
      const auto boundary = this->get_boundary_composition_manager().stage_time_boundary_composition();
      return [this,boundary](const types::boundary_id id, const Point<2> &point,
                             const double time, Vector<double> &values)
      {
        if constexpr (dim == 2)
          for (unsigned int c=0; c<stress_fields.size(); ++c)
            {
              const auto value = boundary(id,point,stress_fields[c],time);
              if (!value)
                return false;
              values[c] = *value;
            }
        return true;
      };
    }

    template <int dim>
    void PhaseFieldFault<dim>::prepare_stress_history_for_attempt()
    {
      if constexpr (dim == 2)
        {
          Transport::require_unconstrained_fields(*this, stress_fields, "Fault stress transport");
          const TimeStepping::StepInterval step(*this);
          const auto &old = this->get_old_solution();
          const double h = .5*step.duration;
          if (curve_history)
            {
              curve_history->begin_attempt();
              if (h > 0.)
                curve_history->transport_accepted_to_midpoint(stress_fields,old,stress_inflow(),step.start(),h);
              return;
            }

          // The scalar sweep advances from t_n to t_n + 2h. Independently
          // advance from the same accepted field to t_n + h, regardless of
          // whether phase comes before or after stress in that sweep.
          const bool prepare_interior_phase = interior_seed && h > 0.;
          if (prepare_interior_phase)
            {
              attempt_fields.reinit(old);
              if (this->get_parameters().compositional_field_methods[phase_field] ==
                  Parameters<dim>::AdvectionFieldMethod::explicit_dg_ssprk3)
                {
                  const auto boundary = this->get_boundary_composition_manager().stage_time_boundary_composition();
                  const Transport::ScalarInflow<dim> inflow = [&](const auto id, const auto &point, const double time)
                  { return boundary(id,point,phase_field,time); };
                  Transport::advect_scalar_into(*this,phase_field,inflow,true,old,step.start(),h,attempt_fields);
                }
              else
                {
                  const auto block = this->introspection().block_indices.compositional_fields[phase_field];
                  attempt_fields.block(block) = old.block(block);
                }
              prepare_trial_section(attempt_fields);
            }
          Transport::CellStress arriving;
          if (h > 0.)
            arriving = Transport::advect_stress(*this,stress_fields,old,stress_inflow(),step.start(),h);
          const auto &midpoint_phase = prepare_interior_phase ? attempt_fields : old;
          coupling->prepare_parent(arriving, midpoint_phase);
        }
    }

    template <int dim>
    void PhaseFieldFault<dim>::retain_endpoint_phase_and_install_midpoint(LinearAlgebra::BlockVector &solution)
    {
      if (curve_history || !interior_seed || this->get_timestep() == 0.)
        return;

      // Both blocks already have their ghosts. Picard assembly, the returned
      // solution check and recovery read the ordinary ASPECT phase block.
      // Exchange it once, leaving the sweep endpoint in private storage.
      const auto block = this->introspection().block_indices.compositional_fields[phase_field];
      solution.block(block).swap(attempt_fields.block(block));
    }

    template <int dim>
    void PhaseFieldFault<dim>::stage_transported_endpoint(const LinearAlgebra::BlockVector &fields)
    {
      if constexpr (dim==2)
        {
          const TimeStepping::StepInterval step(*this);
          if (step.duration==0.)
            return;
          const double h = .5*step.duration;
          if (curve_history)
            {
              curve_history->transport_trial_to_endpoint(stress_fields,fields,stress_inflow(),step.midpoint(),h,attempt_fields);
              return;
            }

          // The mature Maxwell endpoint is already in its final orientation.
          // Only the spatial half-step remains. Keep the result private.
          const auto recovered = coupling->recover_endpoint(fields);
          const auto arriving = Transport::advect_stress(*this,stress_fields,this->get_old_solution(),stress_inflow(),
                                                         step.midpoint(),h,nullptr,{},&recovered);
          // Interior phase is already pending from the composition sweep.
          // Boundary-spanning faults retain their stationary phase.
          if (!candidate)
            {
              attempt_fields.reinit(fields);
              attempt_fields = fields;
            }
          write_fault_stress_fields(*this,stress_fields,attempt_fields,
                                    [&](const auto &cell) -> const auto & {return arriving.at(cell->id());});
          if (candidate)
            {
              candidate->endpoint_memory = maxwell_memory;
              for (unsigned int i=0; i<maxwell_memory.size(); ++i)
                {
                  const auto midpoint = maxwell_stage_coefficients(candidate->trace.labels()[i].position);
                  const double stage = midpoint.parent_weight()*maxwell_memory[i] + midpoint.stage_viscosity()*coupling->trial_rates[i];
                  candidate->endpoint_memory[i] = Rheology::MaxwellStageCoefficients::endpoint(maxwell_memory[i],stage);
                }
              // Only the trace takes a second half step. Pair it with the
              // full-duration scalar before either becomes accepted.
              if (advect_vertices)
                candidate->trace.advect_with_accepted_velocity(*this,h);
              candidate->profile.initialize(*this,phase_field,attempt_fields,degradation_magnitude,normal_integral_subdivisions);
            }
        }
    }

    template <int dim>
    void PhaseFieldFault<dim>::initialize()
    {
      // Only a step that survives the repeat decision publishes the private
      // DG fields and advances material history. Initialization retains the
      // initial compositions and has zero physical duration.
      this->get_signals().post_accept_timestep.connect([this](LinearAlgebra::BlockVector &solution)
      {
        const double dt = this->get_timestep();
        if (dt > 0.)
          {
            for (const auto field : stress_fields)
              {
                const auto block = this->introspection().block_indices.compositional_fields[field];
                solution.block(block) = attempt_fields.block(block);
              }
            const auto block = this->introspection().block_indices.compositional_fields[phase_field];
            solution.block(block) = attempt_fields.block(block);
          }
        if (curve_history)
          {
            if (dt==0. && curve_history->stationary_layout())
              curve_history->write_stationary_fields(curve_history->history(),stress_fields,solution);
            curve_history->accept_endpoint(dt);
          }
        else
          coupling->accept_step(solution);
      });

      if (curve_history)
        {
          this->get_pcout() << "   Fault Maxwell material (cohesive curves): shear modulus = " << curve_history->maxwell().G
                            << " Pa, viscosity = " << curve_history->maxwell().eta << " Pa s." << std::endl;
          const auto initialize_curve_history = [this](const auto &)
          {
            curve_history->initialize_native_history(stress_fields);
          };
          this->get_signals().post_set_initial_state.connect(initialize_curve_history);
          this->get_signals().post_resume_load_user_data.connect(initialize_curve_history);
          this->get_signals().pre_refinement_store_user_data.connect([this](parallel::distributed::Triangulation<dim> &mesh)
          {
            curve_history->prepare_history_transfer(mesh);
          });
          this->get_signals().post_refinement_load_user_data.connect([this](parallel::distributed::Triangulation<dim> &mesh)
          {
            curve_history->finish_history_transfer(mesh, stress_fields);
          });
          return;
        }

      coupling->initialize_simulator(this->get_simulator());
      coupling->initialize();
      coupling->connect_section_balance();
      this->get_signals().post_resume_load_user_data.connect([this](parallel::distributed::Triangulation<dim> &)
      {
        // load() has restored the accepted labels. ASPECT has now restored
        // their mesh and old solution, so a fitted seed must not be fitted again.
        if (!complete_contacts || FaultLoadingReference<dim>::get(this->get_boundary_velocity_manager()))
          initialize_accepted_profile();
        trace_initialized = true;
      });
    }

    template <int dim>
    void PhaseFieldFault<dim>::initialize_accepted_profile()
    {
      accepted->profile.initialize(*this, phase_field, this->get_old_solution(),
                                   degradation_magnitude, normal_integral_subdivisions, complete_contacts);
    }

    template <int dim>
    void PhaseFieldFault<dim>::update()
    {
      if (curve_history)
        return;

      interval = this->get_timestep_number() == 0 ? initial_interval : this->get_timestep();
      candidate.reset();
      if (!trace_initialized)
        {
          if (fit_trace)
            accepted->trace.fit_boundary_spanning_seed_to_phase_ridge(*this, phase_field, this->get_old_solution());
          if (!interior_seed || this->get_timestep_number() > 0)
            initialize_accepted_profile();
          trace_initialized = true;
        }
    }

    template <int dim>
    void PhaseFieldFault<dim>::prepare_trial_section(const LinearAlgebra::BlockVector &fields)
    {
      if (!interior_seed || candidate)
        return;

      candidate = std::make_unique<Section>(accepted->profile.slip_sense);
      candidate->trace = accepted->trace;
      if (advect_vertices && this->get_timestep() > 0.)
        candidate->trace.advect_with_accepted_velocity(*this, .5*this->get_timestep());
      candidate->profile.initialize(*this, phase_field, fields, degradation_magnitude, normal_integral_subdivisions);
    }

    template <int dim>
    void PhaseFieldFault<dim>::check_stage_pressure_datum(const unsigned int n_data) const
    {
      // A normal-traction face anchors absolute pressure through the weak
      // momentum equation. A closed box may instead prescribe one physical
      // pressure coefficient. Normalization would shift either datum.
      const auto &stage = this->get_current_constraints();
      const auto &dofs = this->get_dof_handler();
      unsigned int locally_free_normal = 0;
      for (unsigned int d=0; d<dim; ++d)
        {
          // In the nonperiodic box, faces 2d and 2d+1 have normal ±e_d.
          // Closed rows retain only independent masters. A fully prescribed
          // normal component has no free test variation, including at a
          // hanging node whose masters have all been prescribed.
          const auto velocity = FEValuesExtractors::Scalar(this->introspection().component_indices.velocities[d]);
          const std::set<types::boundary_id> faces = {2*d, 2*d+1};
          const auto normal_dofs = DoFTools::extract_boundary_dofs(dofs,this->get_fe().component_mask(velocity),faces);
          for (const auto row : normal_dofs)
            if (dofs.locally_owned_dofs().is_element(row))
              {
                const auto *masters = stage.get_constraint_entries(row);
                locally_free_normal |= !masters || !masters->empty();
              }
        }
      const bool normal_traction = Utilities::MPI::max(locally_free_normal,this->get_mpi_communicator());
      AssertThrow(n_data <= 1 && !(normal_traction && n_data),
                  ExcMessage("Mature Stokes requires a single pressure datum from normal traction or one pressure coefficient."));
      const bool anchored = normal_traction || n_data == 1;
      AssertThrow(normal_stress.uses_adiabat() || anchored,
                  ExcMessage("Fault friction requires a pressure datum from normal traction or a prescribed stage pressure."));
      AssertThrow(anchored == (this->get_parameters().pressure_normalization=="no"),
                  ExcMessage("Use no pressure normalization with a pressure datum. A closed velocity box "
                             "with adiabatic friction and no prescribed pressure requires normalization."));
    }

    template <int dim>
    double PhaseFieldFault<dim>::normal_compression(const Point<dim> &trace_position,
                                                    const double      pressure,
                                                    const double      normal_deviatoric_stress) const
    {
      require_accepted_trace();
      if (normal_stress.uses_adiabat())
        return stage_pressure(trace_position);
      return background_compression + pressure - normal_deviatoric_stress;
    }

    template <int dim>
    Rheology::MaxwellStageCoefficients PhaseFieldFault<dim>::maxwell_stage_coefficients(const Point<dim> &position) const
    {
      return {modulus, bulk_viscosity(position), .5 * interval};
    }

    template <int dim>
    typename PhaseFieldFault<dim>::Stress
    PhaseFieldFault<dim>::viscous_stress(const Stress     &strain_rate,
                                         const Point<dim> &position) const
    {
      const Rheology::FaultMaxwellStress maxwell
      {
        maxwell_stage_coefficients(position).stage_viscosity()
      };
      return maxwell.trial_stress(Stress(), Utilities::Tensors::consistent_deviator(strain_rate));
    }

    template <int dim>
    SymmetricTensor<2,dim>
    PhaseFieldFault<dim>::stage_stress(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                       const Point<dim> &position,
                                       const double phase,
                                       const Stress &strain_rate) const
    {
      require_accepted_trace();
      return viscous_stress(strain_rate, position) + coupling->stress_offset(cell, position, phase);
    }

    template <int dim>
    SymmetricTensor<2,dim>
    PhaseFieldFault<dim>::endpoint_stress(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                          const Point<dim> &position,
                                          const double phase,
                                          const Stress &strain_rate) const
    {
      require_accepted_trace();
      const auto unit = this->get_mapping().transform_real_to_unit_cell(cell,position);
      const auto parent = coupling->parent_stress(cell,unit);
      if (this->get_timestep() == 0.)
        return parent;
      return Rheology::MaxwellStageCoefficients::endpoint(parent, stage_stress(cell,position,phase,strain_rate));
    }

    template <int dim>
    typename PhaseFieldFault<dim>::Stress
    PhaseFieldFault<dim>::rotate_parent_stress(const Stress        &parent_stress,
                                               const Tensor<2,dim> &velocity_gradient,
                                               const Tensor<2,dim> &slip_gradient,
                                               const double         physical_dt) const
    {
      if constexpr (dim == 2)
        {
          // Initialization relaxes the parent over its Maxwell interval but has
          // zero physical duration for slip, age and the accepted spin rotation.
          const auto gradient = velocity_gradient - slip_gradient;
          const double angle = .5 * physical_dt * (gradient[1][0] - gradient[0][1]);
          const auto rotation = Physics::Transformations::Rotations::rotation_matrix_2d(angle);
          return symmetrize(rotation * static_cast<Tensor<2,dim>>(parent_stress) * transpose(rotation));
        }
      AssertThrow(false, ExcNotImplemented());
      return {};
    }

    template <int dim>
    bool PhaseFieldFault<dim>::is_compressible() const
    {
      return !uses_coupled_phase_mechanics() && eos.is_compressible();
    }

    template <int dim>
    void PhaseFieldFault<dim>::evaluate(const MaterialModelInputs<dim> &in,
                                        MaterialModelOutputs<dim>      &out) const
    {
      // Visualization samples the accepted DG field on both routes. For a
      // cohesive curve this is the projection of the native endpoint stress.
      if (const auto physical = out.template get_additional_output_object<FaultPhysicalStress<dim>>())
        for (unsigned int q = 0; q < in.n_evaluation_points(); ++q)
          {
            SymmetricTensor<2,dim> stress;
            stress[0][0] = in.composition[q][stress_fields[0]];
            stress[1][1] = in.composition[q][stress_fields[1]];
            stress[0][1] = in.composition[q][stress_fields[2]];

            physical->output_values[0][q] = stress[0][0];
            physical->output_values[1][q] = stress[1][1];
            physical->output_values[2][q] = stress[0][1];
            physical->output_values[3][q] = -trace(stress);
            physical->output_values[4][q] =
              std::sqrt(-Utilities::Tensors::consistent_second_invariant_of_deviatoric_tensor(stress));
          }

      if (curve_history)
        {
          // The midpoint solver assembles its native Maxwell response. Ordinary
          // material consumers see the bulk viscosity, unit density and heat
          // capacity, and zero thermal conductivity.
          for (unsigned int q = 0; q < in.n_evaluation_points(); ++q)
            {
              out.viscosities[q] = curve_history->maxwell().eta;
              out.densities[q] = 1.;
              out.specific_heat[q] = 1.;
              out.thermal_conductivities[q] = 0.;
              out.thermal_expansion_coefficients[q] = out.compressibilities[q] = 0.;
              out.entropy_derivative_pressure[q] = out.entropy_derivative_temperature[q] = 0.;
              std::fill(out.reaction_terms[q].begin(), out.reaction_terms[q].end(), 0.);
            }
          return;
        }

      EquationOfStateOutputs<dim> background(1);
      const auto offset = out.template get_additional_output_object<FaultStressOffset<dim>>();
      for (unsigned int q = 0; q < in.n_evaluation_points(); ++q)
        {
          eos.evaluate(in, q, background);
          out.densities[q] = background.densities[0];
          out.thermal_expansion_coefficients[q] = background.thermal_expansion_coefficients[0];
          out.specific_heat[q] = background.specific_heat_capacities[0];
          out.compressibilities[q] = background.compressibilities[0];
          out.entropy_derivative_pressure[q] = background.entropy_derivative_pressure[0];
          out.entropy_derivative_temperature[q] = background.entropy_derivative_temperature[0];
          out.thermal_conductivities[q] = conductivity;
          out.viscosities[q] = maxwell_stage_coefficients(in.position[q]).stage_viscosity();
          std::fill(out.reaction_terms[q].begin(), out.reaction_terms[q].end(), 0.);
          if (offset)
            offset->stress[q] = coupling->stokes_stress_offset(in.current_cell, in.position[q], in.composition[q][phase_field]);
        }
    }

    template <int dim>
    const std::vector<typename MaterialFaultTrace<dim>::Label> &PhaseFieldFault<dim>::labels() const
    {
      require_accepted_trace();
      return accepted->trace.labels();
    }

    template <int dim>
    const std::vector<double> &PhaseFieldFault<dim>::label_ages() const
    {
      require_accepted_trace();
      return friction->ages_in_seconds();
    }

    template <int dim>
    void PhaseFieldFault<dim>::declare_parameters(ParameterHandler &prm)
    {
      Rheology::FrictionNormalStress::declare_parameters(prm);
      GrowingFault::CohesiveCurveHistory<dim>::declare_parameters(prm);

      prm.enter_subsection("Material model");
      {
        prm.enter_subsection("Phase field fault");
        {
          prm.declare_entry("Fault geometry", "automatic",
                            Patterns::Selection("automatic|boundary spanning|fixed interior|advected interior"),
                            "Boundary spanning uses the stationary section law. Both interior modes use "
                            "the prescribed material seed and the same Q8 projected Maxwell response. "
                            "Advected interior moves vertices with accepted velocity and requires "
                            "bounded phase and physical stress transport. Fixed interior holds the "
                            "vertices fixed. Automatic preserves earlier inputs by selecting advected "
                            "interior for the phase field composition role and boundary spanning for "
                            "the generic role.");
          prm.declare_entry("Fault vertex file", "",
                            Patterns::FileName(),
                            "Ordered ASCII table: id x_m y_m, optionally initial_age_s and "
                            "background_shear_Pa. IDs start at zero. Row order sets the tangent; "
                            "shear persists through all timesteps.");
          prm.declare_entry("Mature slip sense", "along tangent",
                            Patterns::Selection("along tangent|opposite tangent"),
                            "The tangent follows increasing vertex ID and its counterclockwise "
                            "normal points to the positive side. Positive slip speed moves this "
                            "side relative to the negative side along or opposite the tangent. "
                            "Background shear is measured in this slip sense. Accumulated slip "
                            "and aging use the positive speed in either sense.");
          prm.declare_entry("Fault vertices", "",
                            Patterns::List(Patterns::List(Patterns::Double(), 2, 2),
                            0, Patterns::List::max_int_value, ";"),
                            "Ordered x,y label positions in metres separated by semicolons. "
                            "The default joins the ends of the left box boundary.");
          prm.declare_entry("Degradation magnitude", "1",
                            Patterns::Double(0.),
                            "Scale of mature excess compliance and of its projected normal integral. "
                            "At fixed phase it cancels in the normalized slip weight.");
          prm.declare_entry("Fit trace to phase", "true",
                            Patterns::Bool(),
                            "Fit a straight boundary-spanning seed to the initialized FE phase "
                            "ridge. Constant phase retains the seed. Set to false to use the "
                            "prescribed vertex positions, including curved traces.");
          prm.declare_entry("Profile half width", "0",
                            Patterns::Double(0.),
                            "Normal association support in metres. Zero uses the full physical "
                            "cross-section.");

          prm.declare_entry("Viscosity", "",
                            Patterns::List(Patterns::Double(0.), 0, 1),
                            "Required Maxwell viscosity in Pa s. To reproduce the historical omitted value, "
                            "set 5e24 on a mature trace or 1e8 on coupled phase mechanics.");
          prm.declare_entry("Shear modulus", "",
                            Patterns::List(Patterns::Double(0.), 0, 1),
                            "Elastic shear modulus in Pa. With no explicit setting, mature traces "
                            "use 1e10 and cohesive curves use 1e6.");
          prm.declare_entry("Initialization interval", "1",
                            Patterns::Double(0.),
                            "Maxwell interval in seconds for the initial Stokes solve.");
          prm.declare_entry("Background shear traction", "0",
                            Patterns::Double(),
                            "Persistent shear loading in Pa along the slip sense; the per-vertex "
                            "column overrides this uniform value.");
          prm.declare_entry("Background compression", "",
                            Patterns::List(Patterns::Double(0.), 0, 1),
                            "Compression in Pa added to resolved normal traction (default 5e7 Pa). "
                            "Leave empty for adiabatic pressure, which supplies the complete "
                            "compression.");

          prm.declare_entry("Normal integral subdivisions", "0", Patterns::Integer(0),
                            "Number of three-point panels on each material segment for projecting the normal integral. "
                            "Zero selects one for boundary-spanning traces and eight for interior traces.");
          prm.declare_entry("Normal traction filter length", "0", Patterns::Double(0.),
                            "Helmholtz length in metres for the resolved normal traction perturbation "
                            "on a mature boundary-spanning trace. Zero uses the pointwise traction.");
          prm.declare_entry("Allow filtered prescribed contact closure", "false", Patterns::Bool(),
                            "Test closure after filtering finite signed normal traction in the physical contact "
                            "region supplied by the mesh plugin on segments with both speeds prescribed. "
                            "Elsewhere, and with no filter, require positive raw compression.");
          prm.declare_entry("Complete prescribed contact profiles", "false", Patterns::Bool(),
                            "Continue the fixed initial phase outside the box for normalization and extend the "
                            "endpoint rate into each in-box terminal wedge. Requires a straight, unfitted trace "
                            "with finite support and an initial phase function valid on the exterior lattice.");
          prm.declare_entry("Report section convergence", "false", Patterns::Bool(),
                            "Report the material identity with the largest relative rate change when the "
                            "mature section requires another Stokes Picard iteration.");
          prm.declare_entry("Record section tractions", "false", Patterns::Bool(),
                            "Project accepted shear and normal tractions onto the material vertices for output.");

          prm.declare_entry("Minimum speed", "1e-20",
                            Patterns::Double(0.),
                            "Minimum admissible sliding speed in m/s.");
          prm.declare_entry("Initial slip rate", "",
                            Patterns::List(Patterns::Double(0.), 0, 1),
                            "Positive initial material vertex speed in m/s, used before the first "
                            "section solve. An empty entry uses Reference speed for compatibility "
                            "with earlier trace inputs.");
          prm.declare_entry("Initial label ages", "",
                            Patterns::List(Patterns::Double(0.)),
                            "Optional ordered initial material ages in seconds.");
          prm.declare_entry("Initial label shear tractions", "",
                            Patterns::List(Patterns::Double()),
                            "Optional persistent shear tractions in Pa, ordered by vertex.");

          SlipSpeedPrescription::declare_parameters(prm);
          Rheology::FaultResistance::declare_parameters(prm);
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();
    }

    template <int dim>
    void PhaseFieldFault<dim>::parse_parameters(ParameterHandler &prm)
    {
      parse_fault_parameters(prm, prm.get({"Material model"}, "Model name") == "phase field fault");
    }

    template <int dim>
    void PhaseFieldFault<dim>::parse_fault_parameters(ParameterHandler &prm, const bool supports_coupled_phase)
    {
      using AdvectionMethod = typename Parameters<dim>::AdvectionFieldMethod;
      const auto &parameters = this->get_parameters();
      const auto &methods = parameters.compositional_field_methods;
      phase_field = this->introspection().compositional_index_for_name(parameters.surface_energy_model.composition);
      const bool growing = methods[phase_field] == AdvectionMethod::midpoint_fault_phase;

      if (std::find(methods.begin(), methods.end(), AdvectionMethod::midpoint_fault_phase) != methods.end())
        AssertThrow(growing && &this->get_material_model() == this,
                    ExcMessage("Growing fault requires a top-level midpoint material and a midpoint fault phase."));

      // A wrapper can parse a base material without forwarding initialize().
      AssertThrow(&this->get_material_model() == this,
                  ExcMessage("Phase field fault must be the top-level material model so Stokes and "
                             "the fault use the same Maxwell coefficient."));
      AssertThrow(!growing || supports_coupled_phase,
                  ExcMessage("The " + prm.get({"Material model"}, "Model name") +
                             " selector requires mature trace mechanics. Its material registration "
                             "does not support midpoint cohesive mechanics."));
      // Viscosity used to have two possible owners with different defaults.
      // Require the physical Maxwell value for relaxing materials.
      // Stationary cuts select the elastic limit explicitly.
      const std::vector<std::string> fault_section = {"Material model", "Phase field fault"};
      const bool stationary = prm.get(fault_section,"Cohesive integration")=="stationary elastic cuts";
      AssertThrow(!stationary || (growing && prm.get(fault_section,"Viscosity").empty()),
                  ExcMessage("Stationary elastic cuts require midpoint cohesive mechanics and no finite Viscosity."));
      AssertThrow(stationary || !prm.get(fault_section,"Viscosity").empty(),
                  ExcMessage("Specify Maxwell viscosity in Material model / Phase field fault / Viscosity (Pa s)."));
      if (growing)
        {
          AssertThrow(GrowingFault::prescribed_cohesive_curve(*this),
                      ExcMessage("Midpoint fault phase requires a material that supplies a prescribed cohesive curve. Autonomous growth is unavailable."));
          AssertThrow(prm.get_bool(fault_section,"Fix cohesive phase") ||
                      (stationary && GrowingFault::prescribed_cohesive_curve(*this)->stationary_band().seed),
                      ExcMessage("Evolving cohesive phase requires stationary elastic cuts and a finite seed provider."));
          AssertThrow(prm.get(fault_section,"Fault geometry") == "automatic" &&
                      prm.get(fault_section,"Fault vertices").empty() && prm.get(fault_section,"Fault vertex file").empty() &&
                      prm.get(fault_section,"Initial label ages").empty() && prm.get(fault_section,"Initial label shear tractions").empty() &&
                      prm.get(fault_section,"Slip speed prescription") == "none" && prm.get(fault_section,"Background compression").empty(),
                      ExcMessage("Supplying prescribed-trace geometry, vertex data, compression or speed constraints requires mature trace mechanics."));
        }
      else
        AssertThrow(prm.get(fault_section,"Prescribed fault compression").empty() &&
                    !prm.get_bool(fault_section,"Fix cohesive phase"),
                    ExcMessage("Prescribed compression and frozen cohesive damage require coupled phase mechanics."));
      AssertThrow(Plugins::plugin_type_matches<InitialTopographyModel::ZeroTopography<dim>>(
                    this->get_initial_topography_model()),
                  ExcMessage("The fault material requires the zero initial topography model. "
                             "Set Geometry model / Initial topography model / Model name = zero topography."));
      this->model_dependence.viscosity = NonlinearDependence::none;
      this->model_dependence.density = growing ? NonlinearDependence::none : NonlinearDependence::temperature;
      this->model_dependence.compressibility = NonlinearDependence::none;
      this->model_dependence.specific_heat = NonlinearDependence::none;
      this->model_dependence.thermal_conductivity = NonlinearDependence::none;

      const auto &introspection = this->introspection();
      const std::array<std::string,3> stress_field_names = {{"stress_xx", "stress_yy", "stress_xy"}};
      for (unsigned int c=0; c<stress_field_names.size(); ++c)
        {
          const auto &field_name = stress_field_names[c];
          AssertThrow(introspection.compositional_name_exists(field_name),
                      ExcMessage("The phase field fault requires stress_xx, stress_yy and stress_xy. "
                                 "Add or rename the three stress compositions (type stress, nodal discontinuous Q2) "
                                 "and select explicit DG SSPRK3 for all three. "
                                 "Missing component: " + field_name));
          stress_fields[c] = introspection.compositional_index_for_name(field_name);
          AssertThrow(stress_fields[c] != phase_field,
                      ExcMessage("Phase composition cannot be a fault stress component: " + field_name));
          AssertThrow(parameters.composition_descriptions[stress_fields[c]].type ==
                      CompositionalFieldDescription::stress,
                      ExcMessage(field_name + " must have compositional type stress."));
        }
      for (const unsigned int field : stress_fields)
        AssertThrow(parameters.composition_degrees[field] == 2 &&
                    parameters.use_discontinuous_composition_discretization[field] &&
                    !parameters.use_limiter_for_discontinuous_composition_solution[field] &&
                    parameters.compositional_field_methods[field] == AdvectionMethod::explicit_dg_ssprk3,
                    ExcMessage("All three fault stress components must select explicit DG SSPRK3 on nodal DGQ2 "
                               "without a limiter. Check " + parameters.names_of_compositional_fields[field] + "."));
      if (growing)
        {
          AssertThrow(prm.get({"Material model", "Phase field fault"}, "Slip speed prescription") == "none",
                      ExcMessage("Slip speed prescription requires a boundary-spanning mature fault."));
          parameters.surface_energy_model.validate();
          curve_history = std::make_unique<GrowingFault::CohesiveCurveHistory<dim>>(*this, prm, phase_field);
        }
      else
        {
          AssertThrow(dim == 2, ExcMessage("Reconstructed fault mechanics requires 2-D plane strain."));
          coupling = std::make_unique<FaultStokesCoupling<dim>>(*this);
          parse_trace_parameters(prm);
        }
    }

    template <int dim>
    void PhaseFieldFault<dim>::parse_trace_parameters(ParameterHandler &prm)
    {
      using AdvectionMethod = typename Parameters<dim>::AdvectionFieldMethod;
      using NonlinearSolver = typename Parameters<dim>::NonlinearSolver;
      using MassConservation = typename Parameters<dim>::Formulation::MassConservation;
      normal_stress = Rheology::FrictionNormalStress::parse(prm,
                                                            Rheology::FrictionNormalStress::Source::resolved_traction);

      const auto &parameters = this->get_parameters();
      const auto &introspection = this->introspection();
      AssertThrow(introspection.n_compositional_fields == 4,
                  ExcMessage("The mature fault requires stress_xx, stress_yy and stress_xy plus one phase composition."));
      const bool transport_phase =
        parameters.compositional_field_methods[phase_field] == AdvectionMethod::explicit_dg_ssprk3;

      const std::string scheme = prm.get("Nonlinear solver scheme");
      const bool no_advection = parameters.nonlinear_solver == NonlinearSolver::no_Advection_iterated_Stokes;
      const bool newton_scheme = parameters.nonlinear_solver == NonlinearSolver::single_Advection_iterated_Newton_Stokes;
      AssertThrow(!no_advection,
                  ExcMessage("Mature stress transport requires a field stage. Replace no Advection, iterated Stokes "
                             "with single Advection, iterated Stokes or single Advection, iterated Newton Stokes "
                             "and select explicit DG SSPRK3 on all three stress components."));
      AssertThrow(newton_scheme ||
                  parameters.nonlinear_solver == NonlinearSolver::single_Advection_iterated_Stokes,
                  ExcMessage("Unsupported mature fault Nonlinear solver scheme = " + scheme +
                             ". Select single Advection, iterated Stokes or single Advection, iterated Newton Stokes."));
      use_coupled_newton = newton_scheme;

      double initial_speed;
      bool has_phase_field_role;
      prm.enter_subsection("Material model");
      {
        prm.enter_subsection("Simple model");
        {
          // The single-lithology background uses only entry zero of the
          // equation of state, irrespective of the number of DG stress fields.
          eos.parse_parameters(prm, 1);
          conductivity = prm.get_double("Thermal conductivity");
          AssertThrow(prm.get_double("Thermal viscosity exponent") == 0 &&
                      prm.get_double("Composition viscosity prefactor") == 1.,
                      ExcMessage("The base Maxwell viscosity requires zero thermal exponent and unit "
                                 "compositional prefactor."));
        }
        prm.leave_subsection();

        prm.enter_subsection("Phase field fault");
        {
          const std::string fault_geometry = prm.get("Fault geometry");
          accepted = std::make_unique<Section>(prm.get("Mature slip sense") == "along tangent" ? 1 : -1);
          // Older inputs selected the geometry through the role of the phase composition.
          has_phase_field_role =
            parameters.composition_descriptions[phase_field].type == CompositionalFieldDescription::phase_field;
          advect_vertices = fault_geometry == "advected interior" ||
                            (fault_geometry == "automatic" && has_phase_field_role);
          interior_seed = advect_vertices || fault_geometry == "fixed interior";
          AssertThrow(!use_coupled_newton || !interior_seed,
                      ExcMessage("Coupled Newton requires a boundary-spanning mature fault. "
                                 "The selected geometry is an interior seed."));
          AssertThrow(!use_coupled_newton || !transport_phase,
                      ExcMessage("Coupled Newton requires a static phase field."));
          AssertThrow(!advect_vertices || transport_phase,
                      ExcMessage("An advected interior seed requires bounded SSPRK3 transport of the "
                                 "selected phase composition."));
          AssertThrow(!transport_phase || interior_seed,
                      ExcMessage("Transported phase requires an interior fault seed."));

          AssertThrow(this->get_geometry_model().get_periodic_boundary_pairs().empty(),
                      ExcMessage("Mature stress transport requires a nonperiodic Cartesian box."));
          viscosity = prm.get_double("Viscosity");
          modulus = prm.get("Shear modulus").empty() ? 1e10 : prm.get_double("Shear modulus");
          initial_interval = prm.get_double("Initialization interval");
          background_shear = prm.get_double("Background shear traction");
          AssertThrow(!normal_stress.uses_adiabat() || prm.get("Background compression").empty(),
                      ExcMessage("Adiabatic friction supplies the complete pressure; omit Background compression."));
          normal_integral_subdivisions = prm.get_integer("Normal integral subdivisions");
          if (normal_integral_subdivisions==0)
            normal_integral_subdivisions = interior_seed ? 8 : 1;
          coupling->allow_filtered_contact_closure = prm.get_bool("Allow filtered prescribed contact closure");
          normal_filter_length = prm.get_double("Normal traction filter length");
          report_section_convergence = prm.get_bool("Report section convergence");
          AssertThrow(!use_coupled_newton || !parameters.use_bfbt,
                      ExcMessage("Coupled mature fault Newton uses the viscosity-weighted pressure mass "
                                 "preconditioner. Disable weighted BFBT."));
          record_section_tractions = prm.get_bool("Record section tractions");
          AssertThrow(normal_filter_length == 0. || (!normal_stress.uses_adiabat() && !interior_seed),
                      ExcMessage("Normal traction filtering requires a boundary-spanning resolved-traction fault."));
          background_compression = prm.get("Background compression").empty() ?
                                   5e7 : prm.get_double("Background compression");
          initial_speed = prm.get("Initial slip rate").empty() ?
                          (prm.get("Reference speed").empty() ? 1e-6 : prm.get_double("Reference speed")) : prm.get_double("Initial slip rate");
          friction = Rheology::FaultResistance::create(prm, Rheology::FaultResistance::Route::mature);
          minimum_speed = prm.get_double("Minimum speed");

          const auto &box = Plugins::get_plugin_as_type<const GeometryModel::Box<dim>>(this->get_geometry_model());

          prescribed_vertices.clear();
          for (const auto &entry : Utilities::split_string_list(prm.get("Fault vertices"), ';'))
            {
              const auto coordinates = Utilities::string_to_double(Utilities::split_string_list(entry));
              Point<dim> vertex;
              vertex[0] = coordinates.at(0);
              vertex[1] = coordinates.at(1);
              prescribed_vertices.push_back(vertex);
            }
          auto initial_ages = Utilities::string_to_double(Utilities::split_string_list(prm.get("Initial label ages")));
          label_background_shear = Utilities::string_to_double(
                                     Utilities::split_string_list(prm.get("Initial label shear tractions")));
          const auto vertex_filename = prm.get("Fault vertex file");
          if (!vertex_filename.empty())
            {
              AssertThrow(prescribed_vertices.empty(), ExcMessage("Choose Fault vertex file or inline Fault vertices."));
              auto table = FaultVertexTable<dim>::read(vertex_filename, this->get_mpi_communicator());
              prescribed_vertices = std::move(table.positions);
              if (!table.initial_ages.empty())
                {
                  AssertThrow(initial_ages.empty(), ExcMessage("Duplicate inline and file source for initial_age_s"));
                  initial_ages = std::move(table.initial_ages);
                }
              if (!table.background_shear_tractions.empty())
                {
                  AssertThrow(label_background_shear.empty(),
                              ExcMessage("Duplicate inline and file source for background_shear_Pa"));
                  label_background_shear = std::move(table.background_shear_tractions);
                }
            }
          friction->set_initial_ages(std::move(initial_ages));
          if (prescribed_vertices.empty())
            {
              prescribed_vertices = {box.get_origin(), box.get_origin()};
              prescribed_vertices.back()[1] += box.get_extents()[1];
            }

          degradation_magnitude = prm.get_double("Degradation magnitude");
          AssertThrow(degradation_magnitude > 0., ExcMessage("Degradation magnitude must be positive."));
          fit_trace = prm.get_bool("Fit trace to phase");
          prescribed_half_width = prm.get_double("Profile half width");
          complete_contacts = prm.get_bool("Complete prescribed contact profiles");
          AssertThrow(!complete_contacts || (!interior_seed && !fit_trace && prescribed_half_width>0.),
                      ExcMessage("Contact completion requires a fixed boundary-spanning trace and finite support."));
          AssertThrow(!interior_seed || !fit_trace,
                      ExcMessage("Interior mechanics requires a prescribed seed with fitting disabled."));
          accepted->trace.initialize(box.get_origin(),
                                     box.get_extents(),
                                     prescribed_vertices,
                                     initial_speed,
                                     prescribed_half_width > 0. ? prescribed_half_width : std::numeric_limits<double>::max(),
                                     interior_seed);
          const auto n_vertices = labels().size();
          station_speed_targets.assign(n_vertices, std::nullopt);
          if (const auto rule = SlipSpeedPrescription::parse(prm))
            {
              AssertThrow(!interior_seed,
                          ExcMessage("Slip speed prescription requires a boundary-spanning mature fault."));
              double station = 0.;
              for (unsigned int i=0; i<n_vertices; ++i)
                {
                  const auto speed = rule(station);
                  AssertThrow(!speed || (std::isfinite(*speed) && *speed >= minimum_speed),
                              ExcMessage("Invalid prescribed slip speed at material ID " + std::to_string(i) +
                                         ": expected a finite speed at least equal to Minimum speed (m/s)."));
                  station_speed_targets[i] = speed;
                  if (i+1 < n_vertices)
                    station += accepted->trace.segment(i).length;
                }
            }
          friction->initialize(n_vertices);
          if (label_background_shear.empty())
            label_background_shear.assign(n_vertices, background_shear);
          AssertThrow(label_background_shear.size() == n_vertices,
                      ExcMessage("Material initial shear must match the number of fault vertices."));
          maxwell_memory.assign(n_vertices, 0.);
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();

      AssertThrow(std::min({viscosity, modulus, initial_interval, minimum_speed, initial_speed}) > 0.,
                  ExcMessage("The fault material requires positive material, time and speed scales."));
      AssertThrow(initial_speed >= minimum_speed,
                  ExcMessage("The initial slip rate must be at least the minimum admissible speed."));

      AssertThrow(dim == 2 &&
                  !parameters.enable_elasticity &&
                  parameters.stokes_solver_type == Parameters<dim>::StokesSolverType::block_amg &&
                  parameters.stokes_velocity_degree == 2 &&
                  !parameters.run_postprocessors_on_nonlinear_iterations &&
                  !parameters.mesh_deformation_enabled &&
                  !parameters.include_melt_transport &&
                  (normal_stress.uses_adiabat() || parameters.pressure_normalization == "no") &&
                  parameters.nonlinear_solver_failure_strategy !=
                  Parameters<dim>::NonlinearSolverFailureStrategy::continue_with_next_timestep,
                  ExcMessage("The fault material requires a fixed 2-D Q2 box with ASPECT elasticity disabled, "
                             "block AMG, no pressure normalization for resolved traction, and convergence or retry."));
      AssertThrow(!parameters.enable_prescribed_dilation &&
                  (parameters.formulation_mass_conservation == MassConservation::incompressible ||
                   parameters.formulation_mass_conservation == MassConservation::ask_material_model),
                  ExcMessage("Fault mechanics requires incompressible continuity without prescribed dilation."));
      AssertThrow(parameters.initial_adaptive_refinement == 0 &&
                  parameters.adaptive_refinement_interval == 0 &&
                  parameters.additional_refinement_times.empty(),
                  ExcMessage("The stationary FE phase profile requires a fixed Cartesian mesh."));

      // Static phase and transported stress use nodal DG. Only phase-role SSPRK3
      // supplies the bounded Bernstein representation for transported damage.
      AssertThrow(has_phase_field_role ||
                  (!transport_phase &&
                   parameters.composition_descriptions[phase_field].type == CompositionalFieldDescription::generic),
                  ExcMessage("Mature phase requires a generic or phase field composition for static DG, "
                             "or a phase field composition for bounded SSPRK3 transport."));
      AssertThrow(parameters.composition_degrees[phase_field] == 2 &&
                  parameters.use_discontinuous_composition_discretization[phase_field] &&
                  (transport_phase || parameters.compositional_field_methods[phase_field] == AdvectionMethod::static_field),
                  ExcMessage("Mature phase requires static DGQ2 or bounded SSPRK3."));

      interval = initial_interval;
      this->get_pcout() << "   Nonlinear solver scheme: " << scheme << ".\n"
                        << "   Mature fault Stokes solver: ASPECT block AMG. Nonlinear method: "
                        << (use_coupled_newton ? "coupled Newton" : "Picard") << ".\n"
                        << "   Physical stress transport: on. Batched DGQ2/SSPRK3 (xx, yy, xy)." << std::endl;
    }

    template <int dim>
    void PhaseFieldFault<dim>::accept_section_rates(const std::vector<double> &rates,
                                                    const double               dt)
    {
      active_section().trace.accept_section_rates(rates, dt);
      for (unsigned int i = 0; i < rates.size(); ++i)
        friction->accept_rate(i, rates[i], dt);
      if (candidate)
        {
          if (dt>0.)
            maxwell_memory = std::move(candidate->endpoint_memory);
          accepted = std::move(candidate);
        }
    }

    template <int dim>
    std::string PhaseFieldFault<dim>::label_checkpoint_key() const
    {
      // Preserve the original RSF archive key. All other laws use their registered identifier.
      if (friction->name() == "rate and state")
        return "Material fault labels v1";
      return "Material fault labels " + friction->name();
    }

    template <int dim>
    std::string PhaseFieldFault<dim>::slip_speed_checkpoint_signature() const
    {
      // The physical prescription is defined by its evaluated station targets.
      // A rule that leaves every station free is compatible with older checkpoints.
      std::ostringstream signature;
      signature << std::setprecision(17);
      for (unsigned int i=0; i<station_speed_targets.size(); ++i)
        if (station_speed_targets[i])
          signature << i << ' ' << *station_speed_targets[i] << '\n';
      return signature.str();
    }

    template <int dim>
    void PhaseFieldFault<dim>::save(std::map<std::string,std::string> &status) const
    {
      if (curve_history)
        {
          curve_history->save(status);
          return;
        }

      if (const auto *reference = FaultLoadingReference<dim>::get(this->get_boundary_velocity_manager()))
        status["Mature velocity correction reference"] = reference->checkpoint_identity();
      std::ostringstream records;
      records << std::setprecision(17) << labels().size() << '\n';
      // Keep the original per-label record order. RSF writes age between shear
      // and slip rate. A state-free law omits that column.
      const auto &resistance_state = friction->state();
      for (unsigned int i = 0; i < labels().size(); ++i)
        {
          const auto &label = labels()[i];
          records << label.position << ' ' << label.half_width << ' ' << label_background_shear[i] << ' ';
          if (!resistance_state.empty())
            records << resistance_state[i] << ' ';
          records << label.rate << ' ' << label.slip << ' ' << maxwell_memory[i] << '\n';
        }
      status[label_checkpoint_key()] = records.str();

      // Keep the prescribed seed separate from the fitted or advected
      // positions in the accepted records. File names carry no physical identity.
      std::ostringstream geometry;
      {
        aspect::oarchive archive(geometry);
        const auto &box = Plugins::get_plugin_as_type<const GeometryModel::Box<dim>>(this->get_geometry_model());
        archive << interior_seed << advect_vertices << fit_trace << accepted->profile.slip_sense
                << box.get_origin() << box.get_extents() << prescribed_vertices << prescribed_half_width;
      }
      status["Mature fault trace v1"] = geometry.str();

      std::ostringstream signature;
      {
        aspect::oarchive archive(signature);
        archive << friction->name() << friction->parameters();
      }
      status["Mature fault resistance v1"] = signature.str();
      const auto prescribed_speeds = slip_speed_checkpoint_signature();
      if (!prescribed_speeds.empty())
        status["Mature prescribed slip speeds v1"] = prescribed_speeds;
      if (complete_contacts)
        {
          std::ostringstream bytes;
          {
            aspect::oarchive archive(bytes);
            archive << degradation_magnitude << normal_integral_subdivisions << accepted->profile.normal_integrals();
          }
          status["Mature completed normal integrals v1"] = bytes.str();
        }
      if (normal_filter_length > 0.)
        status["Mature normal filter length"] = Utilities::to_string(normal_filter_length,17);
      if (normal_stress.uses_adiabat())
        status["Mature friction pressure profile"] = normal_stress.checkpoint_profile(*this);
    }

    template <int dim>
    void PhaseFieldFault<dim>::load(const std::map<std::string,std::string> &status)
    {
      AssertThrow(!status.count("Native growing fault v1") && !status.count("Native growing fault v2") &&
                  !status.count("Transported growing fault v3") && !status.count("Transported growing fault v4"),
                  ExcMessage("Retired partition-based fault checkpoints cannot be resumed."));
      if (curve_history)
        {
          curve_history->load(status);
          return;
        }

      AssertThrow(!status.count("Prescribed cohesive curve v1"),
                  ExcMessage("Cannot resume a growing fault checkpoint with mature trace mechanics."));
      const auto saved_reference = status.find("Mature velocity correction reference");
      const auto *reference = FaultLoadingReference<dim>::get(this->get_boundary_velocity_manager());
      AssertThrow(reference ? saved_reference != status.end() && saved_reference->second == reference->checkpoint_identity() :
                  saved_reference == status.end(), ExcMessage("Checkpoint velocity representation differs from the selected fault loading reference."));
      const auto geometry = status.find("Mature fault trace v1");
      if (geometry != status.end())
        {
          std::istringstream bytes(geometry->second);
          aspect::iarchive archive(bytes);
          bool interior, advected, fitted;
          int slip_sense;
          Point<dim> origin, extents;
          std::vector<Point<dim>> vertices;
          double half_width;
          archive >> interior >> advected >> fitted >> slip_sense >> origin >> extents >> vertices >> half_width;
          const auto &box = Plugins::get_plugin_as_type<const GeometryModel::Box<dim>>(this->get_geometry_model());
          AssertThrow(slip_sense == accepted->profile.slip_sense,
                      ExcMessage("Mature fault slip sense differs from the checkpoint."));
          AssertThrow(interior == interior_seed && advected == advect_vertices && fitted == fit_trace,
                      ExcMessage("Mature fault geometry or fitting mode differs from the checkpoint."));
          AssertThrow(origin == box.get_origin() && extents == box.get_extents() && vertices == prescribed_vertices,
                      ExcMessage("Mature fault box or ordered prescribed vertices differ from the checkpoint."));
          AssertThrow(half_width == prescribed_half_width,
                      ExcMessage("Checkpoint normal support convention or initial half width differs from the configured trace."));
        }
      else
        {
          // Before trace metadata was introduced only interior faults with
          // the original shear sense could write physical label records.
          AssertThrow(interior_seed && accepted->profile.slip_sense == 1,
                      ExcMessage("A legacy mature fault checkpoint requires interior mechanics and the original slip sense."));
        }

      // Older archives identify the law only through its label-record key.
      // Check the additional physical signature before installing any history.
      const auto signature = status.find("Mature fault resistance v1");
      if (signature != status.end())
        {
          std::istringstream bytes(signature->second);
          aspect::iarchive archive(bytes);
          std::string law;
          std::vector<double> parameters;
          archive >> law >> parameters;
          AssertThrow(law == friction->name(),
                      ExcMessage("Mature fault resistance law differs from the checkpoint."));
          AssertThrow(parameters == friction->parameters(),
                      ExcMessage("Mature fault resistance parameters differ from the checkpoint."));
        }
      const auto prescribed_speeds = status.find("Mature prescribed slip speeds v1");
      AssertThrow(slip_speed_checkpoint_signature() ==
                  (prescribed_speeds == status.end() ? std::string() : prescribed_speeds->second),
                  ExcMessage("Prescribed slip speeds differ from the mature fault checkpoint."));
      const auto completed = status.find("Mature completed normal integrals v1");
      AssertThrow(complete_contacts==(completed!=status.end()),
                  ExcMessage("Contact completion convention differs from the mature checkpoint."));
      if (complete_contacts)
        {
          double scale;
          std::vector<double> saved;
          std::istringstream bytes(completed->second);
          aspect::iarchive archive(bytes);
          unsigned int subdivisions;
          archive >> scale >> subdivisions >> saved;
          AssertThrow(subdivisions==normal_integral_subdivisions,
                      ExcMessage("Completed profile station quadrature differs from the checkpoint."));
          AssertThrow(scale==degradation_magnitude,ExcMessage("Completed profile scale differs from the checkpoint."));
          accepted->profile.restore_completed_integrals(scale,saved);
        }
      const auto filter = status.find("Mature normal filter length");
      AssertThrow((filter == status.end() && normal_filter_length == 0.) ||
                  (filter != status.end() && filter->second == Utilities::to_string(normal_filter_length,17)),
                  ExcMessage("Mature normal traction filter differs from the checkpoint."));
      const auto profile = status.find("Mature friction pressure profile");
      AssertThrow((profile != status.end()) == normal_stress.uses_adiabat() &&
                  (profile == status.end() || profile->second == normal_stress.checkpoint_profile(*this)),
                  ExcMessage("Mature fault friction pressure source or profile differs from the checkpoint."));
      const auto entry = status.find(label_checkpoint_key());
      AssertThrow(entry != status.end(),
                  ExcMessage("Missing mature fault labels in checkpoint."));

      std::istringstream records(entry->second);
      auto restored_labels = labels();
      unsigned int n_labels = 0;
      records >> n_labels;
      AssertThrow(n_labels == restored_labels.size(),
                  ExcMessage("Incompatible mature fault topology in checkpoint."));
      auto resistance_state = friction->state();
      std::vector<double> restored_shear(n_labels), restored_memory(n_labels);
      for (unsigned int i = 0; i < n_labels; ++i)
        {
          auto &label = restored_labels[i];
          records >> label.position >> label.half_width >> restored_shear[i];
          if (!resistance_state.empty())
            records >> resistance_state[i];
          records >> label.rate >> label.slip >> restored_memory[i];
        }
      AssertThrow(records, ExcMessage("Incomplete mature fault checkpoint."));
      if (geometry != status.end())
        AssertThrow(restored_shear == label_background_shear,
                    ExcMessage("Persistent vertex shear tractions differ from the checkpoint."));
      accepted->trace.replace_material_labels(std::move(restored_labels));
      label_background_shear = std::move(restored_shear);
      maxwell_memory = std::move(restored_memory);
      friction->restore_state(std::move(resistance_state));
    }

    ASPECT_REGISTER_MATERIAL_MODEL(PhaseFieldFault,"phase field fault",
                                   "Plane-strain fault mechanics. The midpoint fault phase method selects frozen damage on a prescribed cohesive curve. "
                                   "Other supported field methods use an existing ordered trace with Q1 material labels. "
                                   "Static or transported DG phase supplies the normalized slip distribution. "
                                   "Named additional outputs fault_tau_xx, fault_tau_yy, fault_tau_xy and fault_tau_zz "
                                   "give the accepted tension-positive DG deviatoric stress in Pa. "
                                   "fault_tau_magnitude is sqrt(tau:tau/2) in Pa. For native cohesive tensors "
                                   "use the phase field fault history postprocessor.")

  }
}
