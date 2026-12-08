/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/rheology/friction_normal_stress.h>
#include <aspect/material_model/phase_field_fault/input_compatibility.h>
#include <aspect/adiabatic_conditions/ascii_data.h>
#include <aspect/adiabatic_conditions/compute_profile.h>
#include <aspect/time_stepping/step_interval.h>
#include <aspect/geometry_model/interface.h>
#include <aspect/gravity_model/interface.h>

#include <regex>

namespace aspect::MaterialModel::Rheology
{
  namespace
  {
    bool uses_time(const std::string &variables, const std::string &expression, const unsigned int dim)
    {
      const auto names = Utilities::split_string_list(variables);
      if (names.size() != dim+1)
        return false;
      const std::regex identifier("[A-Za-z_][A-Za-z_0-9]*");
      for (std::sregex_iterator token(expression.begin(),expression.end(),identifier), end; token!=end; ++token)
        if (token->str() == names.back())
          return true;
      return false;
    }
  }

  void FrictionNormalStress::declare_parameters(ParameterHandler &prm)
  {
    prm.enter_subsection("Material model");
    const std::string input_sections[] = {"Phase field fault", "Growing fault", ""};
    for (const auto &section : input_sections)
      {
        if (!section.empty())
          prm.enter_subsection(section);
        FaultInputCompatibility::declare_entry(prm, "Friction normal stress", "model default",
                                               Patterns::Selection("model default|adiabatic pressure|resolved normal traction|prescribed constant"),
                                               "Source of fault compression in Pa. Adiabatic pressure supplies the complete normal "
                                               "stress from ASPECT's adiabatic conditions at the fault. Model default preserves "
                                               "resolved normal traction on mature faults and prescribed constant compression on growing strips.");
        if (!section.empty())
          prm.leave_subsection();
      }
    prm.leave_subsection();
  }

  FrictionNormalStress FrictionNormalStress::parse(const ParameterHandler &prm, const Source model_default)
  {
    FrictionNormalStress result;
    const auto choice = FaultInputCompatibility::normal_stress_source(
                          prm.get({"Material model", "Phase field fault"}, "Friction normal stress"),
                          model_default == Source::prescribed_constant);
    if (choice == "adiabatic pressure")
      {
        result.source = Source::adiabatic_pressure;
        result.adiabatic_model = prm.get({"Adiabatic conditions model"},"Model name");
        if (result.adiabatic_model == "function")
          {
            const std::vector<std::string> path = {"Adiabatic conditions model","Function"};
            const auto expressions = Utilities::split_string_list(prm.get(path,"Function expression"),';');
            AssertThrow(expressions.size()==3, ExcMessage("Expected temperature, pressure and density in the adiabatic function."));
            AssertThrow(!uses_time(prm.get(path,"Variable names"), expressions[1], 1),
                        ExcMessage("Adiabatic conditions model / Function uses time in its pressure expression, "
                                   "but this depth function has no time update. Use Compute profile / Surface condition "
                                   "function for time-dependent fault pressure."));
            result.function_definition = prm.get(path,"Variable names") + "\n" +
                                         prm.get(path,"Function constants") + "\n" + expressions[1];
          }
        else if (result.adiabatic_model == "compute profile")
          {
            const std::vector<std::string> path = {"Adiabatic conditions model","Compute profile"};
            result.table_size = prm.get_integer(path,"Number of points");
            result.time_dependent_table = prm.get_bool(path,"Use surface condition function");
            if (result.time_dependent_table)
              {
                if (prm.get(path,"Composition reference profile") == "function")
                  AssertThrow(!uses_time(prm.get(path,"Variable names"),prm.get(path,"Function expression"),1),
                              ExcMessage("Compute profile uses time in its reference composition function, "
                                         "which has no time update. Supply a spatial reference composition "
                                         "for midpoint fault pressure."));

                // An updated computed column needs all its inputs on the
                // requested clock. The gravity interface only knows the
                // ordinary ASPECT time. Spatial gravity fields can be reused.
                const auto gravity = prm.get({"Gravity model"},"Model name");
                if (gravity == "function")
                  {
                    const std::vector<std::string> g = {"Gravity model","Function"};
                    AssertThrow(!uses_time(prm.get(g,"Variable names"),prm.get(g,"Function expression"),
                                           prm.get_integer("Dimension")),
                                ExcMessage("The gravity function in the updated hydrostatic pressure column uses time. "
                                           "It has no explicit-time evaluator for the friction midpoint. Supply spatial "
                                           "gravity or a prescribed pressure profile."));
                  }
                else if (gravity == "radial with tidal potential")
                  AssertThrow(false,ExcMessage("The tidal potential in the updated hydrostatic pressure column "
                                               "depends on the Simulator clock. Supply spatial gravity or a "
                                               "prescribed pressure profile for midpoint friction."));
                else if (gravity != "vertical" && gravity != "ascii data" &&
                         gravity != "radial constant" && gravity != "radial linear")
                  result.gravity_to_check = gravity;
              }
          }
      }
    else
      {
        result.source = model_default;
        AssertThrow((choice == "resolved normal traction" && model_default == Source::resolved_traction) ||
                    (choice == "prescribed constant" && model_default == Source::prescribed_constant),
                    ExcMessage("The selected Friction normal stress is incompatible with this fault material."));
      }
    return result;
  }

  bool FrictionNormalStress::uses_adiabat() const
  {
    return source == Source::adiabatic_pressure;
  }

  template <int dim>
  std::function<double(const Point<dim> &)>
  FrictionNormalStress::stage_pressure_function(const SimulatorAccess<dim> &sim) const
  {
    if (!uses_adiabat())
      return {};
    const auto &adiabat = sim.get_adiabatic_conditions();
    if (const auto *computed = dynamic_cast<const AdiabaticConditions::ComputeProfile<dim> *>(&adiabat))
      {
        // A position-only external gravity plugin has no Simulator clock.
        // Other external models can read time or evolving FE fields without
        // declaring them in their parameters. Do not reuse their endpoint
        // values inside an updated hydrostatic stage column.
        AssertThrow(gravity_to_check.empty() ||
                    dynamic_cast<const SimulatorAccess<dim> *>(&sim.get_gravity_model()) == nullptr,
                    ExcMessage("Gravity model '" + gravity_to_check + "' has access to the evolving Simulator state "
                               "and has no explicit stage evaluator for the updated hydrostatic fault pressure. "
                               "Supply spatial gravity or a prescribed pressure profile."));
        return computed->pressure_at_time(TimeStepping::StepInterval(sim).midpoint());
      }

    // The supported prescribed adiabats do not update their pressure table.
    AssertThrow(adiabatic_model == "function" || adiabatic_model == "ascii data" ||
                adiabatic_model == "compute entropy profile",
                ExcMessage("Adiabatic conditions model '" + adiabatic_model +
                           "' does not provide fault pressure at an explicit stage time."));
    return [&adiabat](const Point<dim> &position) { return adiabat.pressure(position); };
  }

  template <int dim>
  std::string FrictionNormalStress::checkpoint_profile(const SimulatorAccess<dim> &sim) const
  {
    if (!uses_adiabat()) return {};
    if (adiabatic_model == "function") return adiabatic_model + "\n" + function_definition;
    const auto &adiabat = sim.get_adiabatic_conditions();
    AssertThrow(adiabat.is_initialized(), ExcMessage("The adiabatic pressure profile must be initialized before checkpoint comparison."));
    std::ostringstream out;
    out << adiabatic_model << '\n' << std::setprecision(17);
    if (const auto *ascii = dynamic_cast<const AdiabaticConditions::AsciiData<dim> *>(&adiabat))
      {
        const unsigned int column = ascii->get_column_index_from_name("pressure");
        for (const double depth : ascii->get_interpolation_point_coordinates())
          out << depth << ' ' << ascii->get_data_component(Point<1>(depth),column) << '\n';
      }
    else
      {
        AssertThrow(table_size>1 && !time_dependent_table,
                    ExcMessage("Checkpointing with adiabatic fault friction requires a static function, ASCII table or computed profile."));
        for (unsigned int i=0; i<table_size; ++i)
          {
            const double depth = sim.get_geometry_model().maximal_depth()*i/(table_size-1);
            out << depth << ' ' << adiabat.pressure(sim.get_geometry_model().representative_point(depth)) << '\n';
          }
      }
    return out.str();
  }

  template std::function<double(const Point<2> &)> FrictionNormalStress::stage_pressure_function(const SimulatorAccess<2> &) const;
  template std::function<double(const Point<3> &)> FrictionNormalStress::stage_pressure_function(const SimulatorAccess<3> &) const;
  template std::string FrictionNormalStress::checkpoint_profile(const SimulatorAccess<2> &) const;
  template std::string FrictionNormalStress::checkpoint_profile(const SimulatorAccess<3> &) const;
}
