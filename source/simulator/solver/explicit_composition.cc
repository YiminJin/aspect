/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/simulator/solver/explicit_composition.h>
#include <aspect/simulator/solver/dg_transport.h>
#include <aspect/parameters.h>
#include <aspect/geometry_model/box.h>
#include <aspect/geometry_model/initial_topography_model/zero_topography.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/strip_material_history.h>
#include <deal.II/base/parsed_function.h>

namespace aspect
{
  namespace Transport
  {
    namespace
    {
      // Strong prescriptions on a selected field conflict with the explicit
      // update. Inspect every attempt and agree on the same offending field
      // even when a prescription is present on only one owner.
      template <int dim, std::size_t size>
      void require_unconstrained_fields(const SimulatorAccess<dim>          &sim,
                                        const std::array<unsigned int,size> &fields,
                                        const std::string                   &method)
      {
        const auto &solution = sim.get_old_solution();
        const auto &intro = sim.introspection();
        const auto lines = sim.get_current_constraints().get_lines();
        unsigned int constrained = numbers::invalid_unsigned_int;
        for (const unsigned int field : fields)
          {
            const auto block = intro.block_indices.compositional_fields[field];
            const auto first = solution.get_block_indices().block_start(block);
            const auto end = first + solution.block(block).size();
            const bool has_constraint = std::any_of(lines.begin(), lines.end(), [&](const auto &line)
            {
              return first <= line.index && line.index < end;
            });
            if (has_constraint)
              constrained = std::min(constrained, field);
          }
        constrained = Utilities::MPI::min(constrained, sim.get_mpi_communicator());
        AssertThrow(constrained == numbers::invalid_unsigned_int,
                    ExcMessage(method + " cannot advance prescribed DoFs on field " +
                               intro.name_for_compositional_index(constrained)));
      }
    }

    void advance_fault_stress_fields(const SimulatorAccess<2>          &sim,
                                     MaterialModel::PhaseFieldFault<2> &fault)
    {
      // Check before the first mechanics solve and again if the prescription
      // changes on a physical step or a retry.
      require_unconstrained_fields(sim, fault.stress_fields, "Fault stress transport");
      if (fault.strips)
        fault.strips->begin_attempt();
      CellStress transported;
      CellStress cohesive_strain;
      const double dt = sim.get_timestep();
      if (dt > 0.)
        {
          TimerOutput::Scope timer(sim.get_computing_timer(), "Transport DG stress");
          if (fault.strips)
            cohesive_strain = fault.strips->project_cohesive_strain(fault.stress_fields[0]);
          transported = advect_stress(sim, fault.stress_fields, sim.get_old_solution(),
                                      fault.exterior_stress(), sim.get_time()-dt, dt,
                                      fault.strips ? &cohesive_strain : nullptr);
        }
      if (!fault.strips)
        fault.coupling->prepare_parent(transported);
      else if (dt > 0.)
        fault.strips->prepare_transported_parent(transported, cohesive_strain, fault.stress_fields[0]);
    }

    template <int dim>
    CompositionInflow<dim>
    parse_explicit_composition_parameters(ParameterHandler &prm, const Parameters<dim> &p)
    {
      using Method = typename Parameters<dim>::AdvectionFieldMethod;
      bool has_explicit_scalar = false;
      for (unsigned int c=0; c<p.n_compositional_fields; ++c)
        if (p.compositional_field_methods[c] == Method::explicit_dg_ssprk3)
          {
            const auto type = p.composition_descriptions[c].type;
            // The fault material validates its three tensor components and
            // supplies their inflow. The simulator checks ownership after
            // material parsing, including for externally registered materials.
            if (type == CompositionalFieldDescription::stress)
              continue;

            has_explicit_scalar = true;
            AssertThrow(p.use_discontinuous_composition_discretization[c] && p.composition_degrees[c]==2 &&
                        !p.use_limiter_for_discontinuous_composition_solution[c] &&
                        (type==CompositionalFieldDescription::generic || type==CompositionalFieldDescription::chemical_composition ||
                         type==CompositionalFieldDescription::phase_field),
                        ExcMessage("SSPRK3 requires a scalar DGQ2 tracer or phase without the release limiter: "+p.names_of_compositional_fields[c]));
          }
      if (!has_explicit_scalar)
        return {};

      using Scheme=typename Parameters<dim>::NonlinearSolver;
      AssertThrow(!p.use_operator_splitting && !p.enable_elasticity && !p.include_melt_transport &&
                  (p.nonlinear_solver==Scheme::single_Advection_no_Stokes ||
                   p.nonlinear_solver==Scheme::single_Advection_single_Stokes ||
                   p.nonlinear_solver==Scheme::single_Advection_iterated_Stokes),
                  ExcMessage("SSPRK3 scalar fields require single Advection with prescribed, single or iterated Stokes "
                             "on a Cartesian box without operator splitting, melt or elasticity."));
      AssertThrow(p.stokes_velocity_degree==2,
                  ExcMessage("SSPRK3 composition transport is qualified for Stokes velocity degree 2."));
      AssertThrow(p.initial_adaptive_refinement==0 && p.adaptive_refinement_interval==0 && p.additional_refinement_times.empty(),
                  ExcMessage("SSPRK3 fields require a fixed mesh."));

      // The release boundary manager updates its plugins at the simulator clock.
      // Parse an independent evaluator of the selected function for the RK clocks.
      prm.enter_subsection("Boundary composition model");
      if (prm.get("Fixed composition boundary indicators").empty())
        {
          // A closed box can have no incoming face. An actual inflow without a
          // prescribed value is diagnosed collectively during the stage.
          prm.leave_subsection();
          return {};
        }
      AssertThrow(prm.get("List of model names")=="function" && prm.get("List of model operators")=="add",
                  ExcMessage("SSPRK3 fields require the function boundary composition model with the add operator."));
      prm.enter_subsection("Function");
      AssertThrow(prm.get("Coordinate system")=="cartesian",ExcMessage("SSPRK3 inflow requires Cartesian coordinates."));
      // This evaluator is private to the explicit solver. Each evaluation
      // receives its stage clock, including when an attempt is repeated.
      auto function=std::make_shared<Functions::ParsedFunction<dim>>(p.n_compositional_fields);
      function->parse_parameters(prm);
      const double seconds_per_time_unit = p.convert_to_years ? year_in_seconds : 1.;
      prm.leave_subsection();
      prm.leave_subsection();
      return [function,seconds_per_time_unit](const Point<dim> &point,unsigned int field,double seconds)
      {
        const double time = seconds / seconds_per_time_unit;
        if (function->get_time()!=time)
          function->set_time(time);
        return function->value(point,field);
      };
    }

    template <int dim>
    void advance_composition(const SimulatorAccess<dim> &sim,
                             const unsigned int          field,
                             LinearAlgebra::BlockVector &solution)
    {
      const auto &p=sim.get_parameters();
      AssertThrow(Plugins::plugin_type_matches<GeometryModel::Box<dim>>(sim.get_geometry_model()) &&
                  Plugins::plugin_type_matches<InitialTopographyModel::ZeroTopography<dim>>(sim.get_initial_topography_model()) &&
                  sim.get_geometry_model().get_periodic_boundary_pairs().empty() && !p.mesh_deformation_enabled,
                  ExcMessage("Explicit DG composition requires an undeformed nonperiodic Cartesian box."));
      const auto &intro=sim.introspection();
      const auto comm=sim.get_mpi_communicator();
      require_unconstrained_fields(sim, std::array<unsigned int,1> {{field}}, "SSPRK3");
      const unsigned int block=intro.block_indices.compositional_fields[field];

      // The implicit composition RHS tests a whole-step reaction increment at
      // this linearization point and quadrature. Only the selected row matters.
      const QGauss<dim> rule(p.composition_degrees[field]+(p.stokes_velocity_degree+1)/2);
      FEValues<dim> fe(sim.get_mapping(),sim.get_fe(),rule,update_values|update_gradients|update_quadrature_points);
      MaterialModel::MaterialModelInputs<dim> in(rule.size(),intro.n_compositional_fields);
      MaterialModel::MaterialModelOutputs<dim> out(rule.size(),intro.n_compositional_fields);
      in.requested_properties=MaterialModel::MaterialProperties::reaction_terms;
      const auto &material=sim.get_material_model();
      const auto &iterate=sim.get_current_linearization_point();
      bool reacts=false;
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            fe.reinit(cell);
            in.reinit(fe,cell,intro,iterate);
            material.fill_additional_material_model_inputs(in,iterate,fe,intro);
            material.evaluate(in,out);
            for (const auto &increments : out.reaction_terms)
              reacts |= increments[field]!=0.;
          }
      AssertThrow(!Utilities::MPI::max(static_cast<unsigned int>(reacts),comm),
                  ExcMessage("SSPRK3 pure advection cannot omit a reaction increment for "+intro.name_for_compositional_index(field)));
      const auto &fixed=sim.get_fixed_composition_boundary_indicators();
      const ScalarInflow<dim> exterior=[&](types::boundary_id id,const Point<dim> &point,const double t)
      {
        if (!fixed.count(id))
          return std::numeric_limits<double>::quiet_NaN();
        return p.explicit_composition_inflow(point,field,t);
      };

      const bool bounded_phase = p.composition_descriptions[field].type == CompositionalFieldDescription::phase_field;
      const auto candidate = advect_scalar(sim, field, exterior, bounded_phase);
      LinearAlgebra::Vector owned(intro.index_sets.system_partitioning[block],comm);
      const auto &system=sim.get_fe();
      std::vector<types::global_dof_index> indices(system.n_dofs_per_cell());
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(indices);
            const auto &values=candidate.at(cell->id());
            for (unsigned int i=0; i<values.size(); ++i)
              {
                const auto local=system.component_to_system_index(intro.component_indices.compositional_fields[field],i);
                owned[indices[local]-solution.get_block_indices().block_start(block)]=values[i];
              }
          }
      owned.compress(VectorOperation::insert);
      solution.block(block)=owned;
    }

    template CompositionInflow<2> parse_explicit_composition_parameters(ParameterHandler &, const Parameters<2> &);
    template CompositionInflow<3> parse_explicit_composition_parameters(ParameterHandler &, const Parameters<3> &);
    template void advance_composition(const SimulatorAccess<2> &, unsigned int, LinearAlgebra::BlockVector &);
    template void advance_composition(const SimulatorAccess<3> &, unsigned int, LinearAlgebra::BlockVector &);
  }
}
