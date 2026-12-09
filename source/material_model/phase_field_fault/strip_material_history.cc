/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/rheology/curve_rate_state.h>
#include <aspect/material_model/phase_field_fault/stress_fields.h>
#include <aspect/phase_field/fracture_rows.h>
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/material_model/phase_field_fault/strip_material_history.h>
#include <aspect/material_model/rheology/rate_and_state_friction.h>
#include <aspect/material_model/rheology/fault_resistance.h>
#include <aspect/geometry_model/box.h>
#include <aspect/boundary_composition/interface.h>
#include <aspect/adiabatic_conditions/interface.h>

#include <deal.II/fe/fe_values.h>
#include <deal.II/numerics/vector_tools_evaluate.h>
#include <aspect/reconstructed_fault/loading_reference.h>
#include <deal.II/fe/fe_tools.h>

namespace aspect::GrowingFault
{
  template <int dim>
  void StripMaterialHistory<dim>::declare_parameters(ParameterHandler &prm)
  {
    prm.enter_subsection("Material model");
    prm.enter_subsection("Phase field fault");
    prm.declare_entry("Prescribed fault compression", "", Patterns::List(Patterns::Double(0.), 0, 1),
                      "Positive compression in Pa used by the signed fault resistance law. An empty entry "
                      "uses the explicitly supplied Surface pressure from legacy growing fault inputs.");
    prm.declare_entry("Fix cohesive phase", "false", Patterns::Bool(),
                      "Hold the transported incoming phase coefficients and established strip planes fixed during "
                      "the cohesive midpoint solve. The initial seed must cover all material strips. "
                      "Slip, recoverable cohesive strain and rock stress continue to evolve. Inflow cohesive strain "
                      "supplies the dimensionless Cartesian xx, yy and xy tensor components at the boundary "
                      "stage time in seconds; xy is half the engineering shear on a horizontal plane.");
    prm.declare_entry("Seed tangent angle", "0", Patterns::Double(),
                      "Angle in degrees counterclockwise from x.");
    prm.declare_entry("Forward seed tip", "0,0", Patterns::List(Patterns::Double(), 2, 2),
                      "Physical tip of the initial contiguous seed in metres.");
    prm.declare_entry("Target strip width", "0", Patterns::Double(0.),
                      "Maximum material-strip spacing in metres. A positive width establishes the physical "
                      "stations independently of bulk refinement. Zero derives the spacing from the finest "
                      "bulk cell on a fixed mesh.");
    prm.declare_entry("Cell quadrature order", "6", Patterns::Integer(2),
                      "Gauss points per cell direction for prescribed cohesive curves.");
    prm.declare_entry("Section quadrature order", "6", Patterns::Integer(2),
                      "Gauss points per strip subinterval and chord. Remeshing requires at least four points "
                      "to integrate the phase-weighted history moments.");
    prm.declare_entry("Cohesion", "1000", Patterns::Double(0),
                      "Magnitude of the effective shear in Pa at the homogeneous intact onset of phase growth.");
      prm.enter_subsection("Inflow cohesive strain");
      Functions::ParsedFunction<dim>::declare_parameters(prm,3);
    prm.leave_subsection();
    prm.leave_subsection();
    prm.leave_subsection();
  }

  template <int dim>
  StripMaterialHistory<dim>::StripMaterialHistory(const SimulatorAccess<dim> &simulator,
                                                  ParameterHandler           &prm,
                                                  const unsigned int          phase_field_index)
    : simulator(simulator),
      phase_field_index(phase_field_index)
  {
    const auto &p = simulator.get_parameters();
    const auto &energy = p.surface_energy_model;
    // Both the strip construction and pre-solve fault marking use this box.
    // The parent material has already required zero initial topography.
    AssertThrow(Plugins::plugin_type_matches<GeometryModel::Box<dim>>(simulator.get_geometry_model()) &&
                simulator.get_geometry_model().get_periodic_boundary_pairs().empty(),
                ExcMessage("Growing fault requires a fixed nonperiodic box."));
    using NormalStress = MaterialModel::Rheology::FrictionNormalStress;
    normal_stress = NormalStress::parse(prm, NormalStress::Source::prescribed_constant);
    const bool legacy_compression = !prm.get("Surface pressure").empty();
    prm.enter_subsection("Material model");
    prm.enter_subsection("Phase field fault");
    prescribed_compression = normal_stress.uses_adiabat() ? 0. : p.surface_pressure;
    AssertThrow(!normal_stress.uses_adiabat() || prm.get("Prescribed fault compression").empty(),
                ExcMessage("Adiabatic friction supplies the complete pressure; omit Prescribed fault compression."));
    if (!prm.get("Prescribed fault compression").empty())
      {
        prescribed_compression = prm.get_double("Prescribed fault compression");
        AssertThrow(!legacy_compression || prescribed_compression == p.surface_pressure,
                    ExcMessage("Conflicting Prescribed fault compression and Surface pressure. "
                               "Material model / Phase field fault / Prescribed fault compression "
                               "must agree with Surface pressure when both are supplied."));
      }
    AssertThrow(normal_stress.uses_adiabat() || (std::isfinite(prescribed_compression) && prescribed_compression > 0.),
                ExcMessage("Growing fault requires a finite, positive prescribed fault compression in Pa."));
    prm.enter_subsection("Inflow cohesive strain");
    inlet_strain.parse_parameters(prm);
    prm.leave_subsection();
    fix_phase = prm.get_bool("Fix cohesive phase");
    if (!prescribed_cohesive_curve(simulator))
      {
        seed_angle_degrees = prm.get_double("Seed tangent angle");
        const auto coordinates = Utilities::string_to_double(Utilities::split_string_list(prm.get("Forward seed tip")));
        seed_tip_position = Point<2>(coordinates[0], coordinates[1]);
        requested_strip_width = prm.get_double("Target strip width");
      }
    quadrature_order = prm.get_integer(prescribed_cohesive_curve(simulator) ? "Cell quadrature order" : "Section quadrature order");
    const double G = prm.get("Shear modulus").empty() ? 1e6 : prm.get_double("Shear modulus");
    const double strength = prm.get_double("Cohesion");
    const double Kf = energy.fracture_energy / (energy.geometry.normalization() * energy.length_scale);
    AssertThrow(strength > 0., ExcMessage("Growing fault requires positive cohesion."));
    const double intact_slope = energy.geometry.first_derivative(0.);
    AssertThrow(intact_slope > 0.,
                ExcMessage("Growing fault with positive Cohesion requires a positive intact crack-density slope. "
                           "Selected crack geometry: " + energy.geometry.name() + "."));
    // For an intact homogeneous point with zero history the phase equation
    // in Pa is Kf alpha'(0) - m f^2/(2G) = 0 at |f| = Cohesion.
    point_law = {G, prm.get_double("Viscosity"), Kf * 2.*G * intact_slope / (strength * strength)};
    AssertThrow(G > 0. && point_law.eta > 0., ExcMessage("Growing fault requires positive Maxwell scales."));
    resistance_law = MaterialModel::Rheology::FaultResistance::create(prm, MaterialModel::Rheology::FaultResistance::Route::growing);
    if (!prescribed_cohesive_curve(simulator))
      resistance_law->validate_strip_resistance();
    prm.leave_subsection();
    prm.leave_subsection();

    prm.enter_subsection("Solver parameters");
    using Solver = MaterialModel::Rheology::GrowingRSFSolver;
    if (!prescribed_cohesive_curve(simulator))
      resistance_law->configure_strip_solver(prm.get("Growing fault friction solver") == "lagged state" ?
                                          Solver::lagged_state : Solver::safeguarded_newton);
    prm.leave_subsection();
  }

  template <int dim>
  void StripMaterialHistory<dim>::accept_endpoint(const double duration)
  {
    if (trial)
      {
        if (const auto *rsf=dynamic_cast<const MaterialModel::Rheology::CurveRateState *>(resistance_law.get()))
          {
            const auto rates=rsf->station_rates(trial->vertex_rates);
            for (unsigned int i=0; i<rates.size(); ++i)
              resistance_law->accept_rate(i,rates[i],duration);
          }
        else if (!prescribed_cohesive_curve(simulator))
          for (unsigned int k = 0; k < trial->sections.size(); ++k)
            resistance_law->accept_rate(k, trial->sections[k].rate, duration);
        accepted = std::move(*trial);
        trial.reset();
        last_balance = trial_balance;
        balance_available = true;
      }
  }

  template <int dim>
  void StripMaterialHistory<dim>::build_cartesian_cell_rules()
  {
    if constexpr (dim == 2)
      {
        cell_rules.emplace();
        const QGauss<1> line(quadrature_order);
        for (const auto &cell : simulator.get_triangulation().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              const auto origin = cell->vertex(0);
              const auto horizontal = cell->vertex(1) - origin;
              const auto vertical = cell->vertex(2) - origin;
              const double width = horizontal[0], height = vertical[1];
              AssertThrow(width > 0. && height > 0. && horizontal[1] == 0. && vertical[0] == 0.,
                          ExcMessage("Prescribed cohesive curves require Cartesian cells."));
              std::vector<Point<2>> points;
              std::vector<double> weights;
              for (unsigned int i=0; i<line.size(); ++i)
                {
                  // Place the Gauss abscissa in metres. Map it back along the
                  // counterclockwise bottom and top edges separately to retain
                  // the physical receiver coordinates used by native history.
                  const double x = origin[0] + width*line.point(i)[0];
                  const Point<2> bottom((x-origin[0])/width, 0.);
                  const Point<2> top(1.-(x-cell->vertex(3)[0])/(-width), 1.);
                  const auto delta = top-bottom;
                  const double length = (delta[0]*horizontal+delta[1]*vertical).norm();
                  for (unsigned int j=0; j<line.size(); ++j)
                    {
                      points.push_back(bottom+line.point(j)[0]*delta);
                      weights.push_back(width*line.weight(i)*length*line.weight(j)/(width*height));
                    }
                }
              cell_rules->emplace(cell->id(),Quadrature<2>(points,weights));
            }
      }
  }

  template <int dim>
  void StripMaterialHistory<dim>::initialize_native_history(const std::array<unsigned int,3> &stress_fields)
  {
    if constexpr (dim == 2)
      {
        if (has_native_history())
          {
            // ASPECT has evaluated the initial composition model again after
            // refinement. Its new polynomial may differ from the prolonged
            // coarse field, even at native points on existing cells.
            Assert(simulator.get_timestep_number() == 0 && checkpoint_bytes.empty(), ExcInternalError());
            sample_stress_fields(simulator.get_old_solution(), stress_fields);
            return;
          }
        const auto *curve = prescribed_cohesive_curve(simulator);
        if (curve)
          {
            AssertThrow(fix_phase, ExcMessage("A prescribed cohesive curve needs frozen damage production."));
            build_cartesian_cell_rules();
            const auto count = curve->curve_at(0.).labels().size();
            if (auto *rsf=dynamic_cast<MaterialModel::Rheology::CurveRateState *>(resistance_law.get()))
              rsf->initialize(count);
            accepted.vertex_rates.assign(count, 0.);
            accepted.vertex_tractions.assign(count, 0.);
            accepted.vertex_slip.assign(count, 0.);
          }
        else
          {
            geometry = std::make_unique<MaterialSections>(simulator.get_triangulation(), simulator.get_mpi_communicator(),
                                                          seed_angle_degrees, quadrature_order, requested_strip_width);
            accepted.sections.resize(geometry->edges.size() - 1);
            resistance_law->initialize(accepted.sections.size());
          }
        for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            accepted.cells[cell->id()].resize(native_quadrature(cell->id()).size());
        if (checkpoint_bytes.empty())
          sample_stress_fields(simulator.get_old_solution(), stress_fields);
        else
          {
            std::istringstream input(checkpoint_bytes);
            aspect::iarchive ar(input);
            unsigned int saved_quadrature_order;
            double saved_seed_angle;
            std::vector<double> edges;
            std::vector<double> signature;
            ar >> signature;
            AssertThrow(signature == checkpoint_parameters(), ExcMessage("Growing fault physical parameters differ from the checkpoint."));
            if (curve)
              {
                std::vector<Point<2>> positions;
                std::string law;
                std::vector<double> state;
                ar >> saved_quadrature_order >> accepted.step >> accepted.time >> law >> positions
                   >> accepted.vertex_rates >> accepted.vertex_tractions >> accepted.vertex_slip >> state;
                const auto trace = curve->curve_at(accepted.time);
                const auto n = trace.labels().size();
                AssertThrow(saved_quadrature_order == quadrature_order && law == resistance_law->name() &&
                            positions.size() == n && accepted.vertex_rates.size() == n &&
                            accepted.vertex_tractions.size() == n && accepted.vertex_slip.size() == n,
                            ExcMessage("Incompatible prescribed cohesive curve checkpoint."));
                for (unsigned int i=0; i<n; ++i)
                  AssertThrow(trace.labels()[i].position == positions[i], ExcMessage("Checkpoint material vertices differ."));
                resistance_law->restore_state(std::move(state));
              }
            else
              {
                ar >> saved_quadrature_order >> saved_seed_angle >> edges >> accepted.step >> accepted.time;
                // Material IDs refer to these physical intervals. The bulk mesh
                // target and the requested upper bound on strip spacing may
                // change if the realized partition stays identical.
                AssertThrow(edges == geometry->edges,
                            ExcMessage("Physical strip edges differ from the growing fault checkpoint."));
                AssertThrow(saved_quadrature_order == quadrature_order && saved_seed_angle == seed_angle_degrees,
                            ExcMessage("Incompatible native material strip checkpoint."));
                std::string name;
                std::vector<double> state;
                ar >> name >> accepted.sections >> state;
                AssertThrow(name == resistance_law->name(), ExcMessage("Growing fault checkpoint resistance law changed."));
                resistance_law->restore_state(std::move(state));
                AssertThrow(accepted.sections.size() + 1 == edges.size(),
                            ExcMessage("Incompatible native material strip checkpoint."));
              }
            std::map<std::string, std::pair<std::array<Point<2>, 4>, std::vector<PointHistory>>> points;
            ar >> points;
            for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
              if (cell->is_locally_owned())
                {
                  auto &history = accepted.cells.at(cell->id());
                  const auto &saved_cell = points.at(cell->id().to_string());
                  for (const auto v : cell->vertex_indices())
                    AssertThrow(saved_cell.first[v] == cell->vertex(v), ExcMessage("Material point locations differ from the fixed checkpoint mesh."));
                  const auto &saved = saved_cell.second;
                  AssertThrow(saved.size() == history.size(), ExcMessage("Incompatible native quadrature checkpoint."));
                  history = saved;
                }
            checkpoint_bytes.clear();
          }
      }
  }


  namespace
  {
    constexpr unsigned int tensor_size = Stress::n_independent_components;
    constexpr unsigned int signed_index = tensor_size;
    constexpr unsigned int absolute_index = signed_index + 1;
    using Components = std::array<double,absolute_index+1>;

    Components components(const PointHistory &point)
    {
      Components result;
      for (unsigned int i=0; i<tensor_size; ++i)
        result[i] = point.cohesive_strain.access_raw_entry(i);
      result[signed_index] = point.signed_shear;
      result[absolute_index] = point.absolute_shear;
      return result;
    }

    /** Reconstruction on one old cell/strip intersection in parent reference
     * coordinates. The native cohesive strain and accumulated shear use a
     * phase-weighted affine basis. ASPECT prolongs the DG stress separately. The constant Cartesian
     * Jacobian cancels from the local projection equations. */
    struct StripPatch
    {
      Point<2> phase_center;
      Components mean, dx, dy;

      PointHistory evaluate(const Point<2> &point, const double phase) const
      {
        Components values;
        const auto d = point-phase_center;
        for (unsigned int i=0; i<values.size(); ++i)
          values[i] = phase*(mean[i]+dx[i]*d[0]+dy[i]*d[1]);
        PointHistory result;
        for (unsigned int i=0; i<tensor_size; ++i)
          result.cohesive_strain.access_raw_entry(i) = values[i];
        result.signed_shear = values[signed_index];
        result.absolute_shear = values[absolute_index];
        return result;
      }

      template <class Archive> void serialize(Archive &ar, const unsigned int)
      {
        ar &phase_center &mean &dx &dy;
      }
    };

    // The minimum of an affine function on the convex intersection occurs
    // at a box vertex or at a strip edge crossing a box edge.
    std::vector<Point<2>> strip_corners(const std::array<double,4> &station,
                                        const double                lower,
                                        const double                upper)
    {
      std::vector<Point<2>> points;
      for (const auto v : GeometryInfo<2>::vertex_indices())
        if (station[v] >= lower && station[v] <= upper)
          points.push_back(GeometryInfo<2>::unit_cell_vertex(v));
      for (unsigned int line=0; line<GeometryInfo<2>::lines_per_cell; ++line)
        {
          const unsigned int v = GeometryInfo<2>::line_to_cell_vertices(line,0);
          const unsigned int w = GeometryInfo<2>::line_to_cell_vertices(line,1);
          const Point<2> a = GeometryInfo<2>::unit_cell_vertex(v), b = GeometryInfo<2>::unit_cell_vertex(w);
          for (const double edge : {lower,upper})
            if (edge > std::min(station[v],station[w]) && edge < std::max(station[v],station[w]))
              points.push_back(a + ((edge-station[v])/(station[w]-station[v]))*(b-a));
        }
      return points;
    }

    std::vector<double> phase_on_rule(const SimulatorAccess<2>              &sim,
                                      const Triangulation<2>::cell_iterator &cell,
                                      const Quadrature<2>                   &rule,
                                      const unsigned int                     phase_index,
                                      const LinearAlgebra::BlockVector       &field)
    {
      const auto &fe = sim.get_fe();
      const auto component = sim.introspection().component_indices.compositional_fields[phase_index];
      const auto &base = fe.base_element(sim.introspection().base_elements.compositional_fields[phase_index]);
      std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
      cell->as_dof_handler_iterator(sim.get_dof_handler())->get_dof_indices(ids);
      std::vector<double> coefficients(base.n_dofs_per_cell());
      for (unsigned int j=0; j<coefficients.size(); ++j)
        coefficients[j]=field[ids[fe.component_to_system_index(component,j)]];
      // A uniform endpoint is exactly intact or fully damaged even when the
      // floating-point sum of basis functions differs from one by an ulp.
      if (std::all_of(coefficients.begin(),coefficients.end(),[&](const double v)
      {
        return v==coefficients[0];
        }))
      return std::vector<double>(rule.size(),physical_phase(coefficients[0]));
      std::vector<double> values(rule.size());
      for (unsigned int q=0; q<rule.size(); ++q)
        {
          for (unsigned int j=0; j<coefficients.size(); ++j)
            values[q]+=base.shape_value(j,rule.point(q))*coefficients[j];
          values[q]=physical_phase(values[q]);
        }
      return values;
    }

    std::vector<double> accepted_phase_on_rule(const SimulatorAccess<2>              &sim,
                                               const Triangulation<2>::cell_iterator &cell,
                                               const Quadrature<2>                   &rule,
                                               const unsigned int                     phase_index,
                                               const unsigned int                     history_step)
    {
      return phase_on_rule(sim,cell,rule,phase_index,history_step==sim.get_timestep_number() ?
                           sim.get_solution() : sim.get_old_solution());
    }

    StripPatch fit_strip_patch(const Quadrature<2>             &rule,
                               const std::vector<PointHistory> &history,
                               const std::vector<double>       &phase,
                               const unsigned int               first,
                               const unsigned int               end,
                               const std::vector<Point<2>>     &corners)
    {
      StripPatch fit{};
      // Enforce the constant and two linear test moments on this physical
      // cut. Cohesive strain and shear use phase times an
      // affine function. They then vanish on intact material. In particular
      // cohesive energy remains integrable as phase tends to zero. Form the
      // phase-weighted mass and the native history load directly, avoiding
      // division by the tiny phase values near a crack's edge.
      long double mass = 0.;
      std::array<long double,2> centroid{};
      std::array<long double,Components{}.size()> sum{}, moment_x{}, moment_y{};
      for (unsigned int q=first; q<end; ++q)
        {
          const long double w = rule.weight(q);
          const long double weight = w*phase[q];
          mass += weight;
          for (unsigned int d=0; d<2; ++d)
            centroid[d] += weight*rule.point(q)[d];
          const auto data = components(history[q]);
          for (unsigned int i=0; i<fit.mean.size(); ++i)
            sum[i] += w*data[i];
        }
      if (mass == 0.)
        return fit;
      for (unsigned int d=0; d<2; ++d)
        {
          centroid[d] /= mass;
          fit.phase_center[d] = centroid[d];
        }
      for (unsigned int i=0; i<fit.mean.size(); ++i)
        {
          sum[i] /= mass;
          fit.mean[i] = sum[i];
        }
      long double xx=0., xy=0., yy=0.;
      for (unsigned int q=first; q<end; ++q)
        {
          const long double w = rule.weight(q);
          const long double factor = phase[q];
          const long double weight = w*factor;
          const long double x = rule.point(q)[0]-centroid[0], y = rule.point(q)[1]-centroid[1];
          const auto data = components(history[q]);
          xx += weight*x*x;
          xy += weight*x*y;
          yy += weight*y*y;
          for (unsigned int i=0; i<fit.mean.size(); ++i)
            {
              moment_x[i] += w*x*(data[i]-factor*sum[i]);
              moment_y[i] += w*y*(data[i]-factor*sum[i]);
            }
        }
      const long double det = xx*yy-xy*xy;
      if (det > 64.*std::numeric_limits<long double>::epsilon()*xx*yy)
        for (unsigned int i=0; i<fit.mean.size(); ++i)
          {
            fit.dx[i] = (yy*moment_x[i]-xy*moment_y[i])/det;
            fit.dy[i] = (xx*moment_y[i]-xy*moment_x[i])/det;
          }

      // Accumulated absolute shear must dominate both signs of the net
      // shear. Limit slopes only if either bound would fail on this polygon.
      // Reconstruct net shear directly, including when the two accumulated
      // directions nearly cancel. The limiter preserves both strip integrals.
      double scale = 1.;
      for (const auto &corner : corners)
        {
          const auto d = corner-fit.phase_center;
          for (double sign : {-1.,1.})
            {
              const double margin = fit.mean[absolute_index]+sign*fit.mean[signed_index];
              const double increment = (fit.dx[absolute_index]+sign*fit.dx[signed_index])*d[0]
                                       +(fit.dy[absolute_index]+sign*fit.dy[signed_index])*d[1];
              if (increment < 0. && margin < -increment)
                scale = std::min(scale, std::max(0.,margin)/(-increment));
            }
        }
      for (const unsigned int i : {signed_index,absolute_index})
        {
          fit.dx[i] *= scale;
          fit.dy[i] *= scale;
        }
      return fit;
    }
  }

  template <int dim>
  void StripMaterialHistory<dim>::validate_refinement() const
  {
    AssertThrow(prescribed_cohesive_curve(simulator) || (std::isfinite(requested_strip_width) && requested_strip_width > 0.),
                ExcMessage("Growing fault mesh refinement requires a positive Target strip width."));
    AssertThrow(simulator.get_parameters().coarsening_fraction == 0.,
                ExcMessage("Growing fault mesh refinement requires zero Coarsening fraction."));
    // A Cartesian Q2 phase times two affine factors and the cut-chord
    // Jacobian has degree at most seven along the outer strip coordinate.
    AssertThrow(quadrature_order >= 4,
                ExcMessage("Growing fault remeshing requires Section quadrature order >= 4 for phase-weighted history transfer."));
  }

  template <int dim>
  double StripMaterialHistory<dim>::incoming_seed_coordinate() const
  {
    return sections().coordinate(seed_tip_position) - simulator.get_parameters().surface_energy_model.length_scale;
  }

  template <int dim>
  Point<2> StripMaterialHistory<dim>::incoming_seed_anchor() const
  {
    const auto &box = Plugins::get_plugin_as_type<const GeometryModel::Box<dim>>(simulator.get_geometry_model());
    const auto tangent = seed_tangent();
    Point<2> tip = seed_tip_position;
    double distance = simulator.get_parameters().surface_energy_model.length_scale;
    for (unsigned int d=0; d<2; ++d)
      {
        const double lower = box.get_origin()[d];
        const double upper = lower + box.get_extents()[d];
        const double tolerance = 64.*std::numeric_limits<double>::epsilon()*box.get_extents()[d]/box.get_repetitions()[d];
        AssertThrow(tip[d] >= lower-tolerance && tip[d] <= upper+tolerance,
                    ExcMessage("Forward seed tip lies outside the mesh."));
        tip[d] = std::clamp(tip[d],lower,upper);
        if (tangent[d] != 0.)
          {
            const double wall = tangent[d] > 0. ? lower : upper;
            distance = std::min(distance, (tip[d]-wall)/tangent[d]);
          }
      }
    return tip - distance*tangent;
  }

  template <int dim>
  void StripMaterialHistory<dim>::prepare_history_transfer(parallel::distributed::Triangulation<dim> &mesh)
  {
    if constexpr (dim == 2)
      {
        unsigned int flags = 0;
        for (const auto &cell : mesh.active_cell_iterators())
          if (cell->is_locally_owned())
            flags = std::max(flags, cell->coarsen_flag_set() ? 2u : cell->refine_flag_set() ? 1u : 0u);
        flags = Utilities::MPI::max(flags,simulator.get_mpi_communicator());
        AssertThrow(flags != 2, ExcMessage("Growing fault history supports refinement only. Set Coarsening fraction = 0."));
        if (!flags || !has_native_history())
          return;
        validate_refinement();
        AssertThrow(transfer_handle == numbers::invalid_unsigned_int, ExcInternalError());
        trial.reset();
        parcel_parent.clear();
        transfer_handle = mesh.register_data_attach(
          [this](const auto &cell, const CellStatus status)
        {
          const auto &old = accepted.cells.at(cell->id());
          if (status == CellStatus::cell_will_persist)
            return dealii::Utilities::pack(old, false);
          AssertThrow(status == CellStatus::cell_will_be_refined, ExcInternalError());
          if (cell_rules)
            {
              const auto &cell_rule = native_quadrature(cell->id());
              const auto phase = accepted_phase_on_rule(simulator,cell,cell_rule,phase_field_index,accepted.step);
              std::vector<Point<2>> corners;
              for (const auto v : cell->vertex_indices())
                corners.push_back(GeometryInfo<2>::unit_cell_vertex(v));
              return dealii::Utilities::pack(fit_strip_patch(cell_rule,old,phase,0,old.size(),corners),false);
            }
          const auto &rule = geometry->cells.at(cell->id());
          const auto phase = accepted_phase_on_rule(simulator,cell,rule.quadrature,phase_field_index,accepted.step);
          std::array<double,4> station;
          for (const unsigned int v : cell->vertex_indices())
            station[v] = geometry->coordinate(cell->vertex(v));
          std::map<unsigned int,StripPatch> fits;
          unsigned int first = 0;
          while (first < old.size())
            {
              const unsigned int k = rule.section[first];
              unsigned int end = first+1;
              while (end < old.size() && rule.section[end] == k)
                ++end;
              fits.emplace(k,fit_strip_patch(rule.quadrature,old,phase,first,end,
                                             strip_corners(station,geometry->edges[k],geometry->edges[k+1])));
              first = end;
            }
          return dealii::Utilities::pack(fits, false);
        }, true);
      }
  }

  template <int dim>
  void StripMaterialHistory<dim>::finish_history_transfer(parallel::distributed::Triangulation<dim> &mesh,
                                                          const std::array<unsigned int,3>            &stress_fields)
  {
    if constexpr (dim == 2)
      {
        if (transfer_handle == numbers::invalid_unsigned_int)
          return;
        // Source station coordinates are fixed by the material resolution.
        // Rebuild only the intersections and rank-local ownership.
        if (geometry)
          {
            auto refined = std::make_unique<MaterialSections>(mesh, simulator.get_mpi_communicator(),
                                                              seed_angle_degrees, quadrature_order, requested_strip_width);
            AssertThrow(refined->edges == geometry->edges, ExcMessage("Growing fault refinement changed the physical strip partition."));
            geometry = std::move(refined);
          }
        else
          build_cartesian_cell_rules();
        accepted.cells.clear();
        std::set<CellId> children;
        mesh.notify_ready_to_unpack(transfer_handle,
                                    [this,&children](const auto &cell, const CellStatus status, const auto &bytes)
        {
          if (status == CellStatus::cell_will_persist)
            accepted.cells.emplace(cell->id(), dealii::Utilities::unpack<std::vector<PointHistory>>(bytes.begin(),bytes.end(),false));
          else
            {
              AssertThrow(status == CellStatus::cell_will_be_refined, ExcInternalError());
              StripPatch cell_fit;
              std::map<unsigned int,StripPatch> fits;
              if (cell_rules)
                cell_fit = dealii::Utilities::unpack<StripPatch>(bytes.begin(),bytes.end(),false);
              else
                fits = dealii::Utilities::unpack<std::map<unsigned int,StripPatch>>(bytes.begin(),bytes.end(),false);
              for (unsigned int child=0; child<cell->n_children(); ++child)
                {
                  const auto id = cell->child(child)->id();
                  children.insert(id);
                  const auto &rule = native_quadrature(id);
                  const auto phase = accepted_phase_on_rule(simulator,cell->child(child),rule,
                                                            phase_field_index,accepted.step);
                  auto &values = accepted.cells[id];
                  values.reserve(rule.size());
                  for (unsigned int q=0; q<rule.size(); ++q)
                    {
                      // The distributed p4est triangulation refines Cartesian
                      // quads isotropically. Use the parent's recorded case to
                      // map the new material point into its old reconstruction.
                      const auto parent_point = GeometryInfo<2>::child_to_cell_coordinates(rule.point(q),
                                                                                           child,
                                                                                           cell->refinement_case());
                      values.push_back((cell_rules ? cell_fit : fits.at(geometry->cells.at(id).section[q])).evaluate(parent_point,phase[q]));
                    }
                }
            }
        });
        // ASPECT has prolonged the authoritative DG stress with its own
        // solution transfer. Rebind native samples to that polynomial, including
        // its quadratic part on children of a formerly cut cell.
        const auto &field = accepted.step == simulator.get_timestep_number() ?
                            simulator.get_solution() : simulator.get_old_solution();
        sample_stress_fields(field, stress_fields, &children);
        transfer_handle = numbers::invalid_unsigned_int;
        AssertThrow(accepted.cells.size() == mesh.n_locally_owned_active_cells(), ExcMessage("Growing mesh transfer missed native cell records."));
      }
  }

  template <int dim>
  Point<2> StripMaterialHistory<dim>::phase_supported_tip(const std::vector<double>         &angles,
                                                          const std::vector<unsigned int>   &formed,
                                                          const LinearAlgebra::BlockVector  &solution) const
  {
    Point<2> tip=seed_tip_position;
    if constexpr (dim==2)
      {
        const auto &sections=this->sections();
        const double seed_xi=sections.coordinate(tip);
        std::vector<double> stations;
        for (unsigned int k=0; k<formed.size(); ++k)
          stations.push_back(.5*(sections.edges[k]+sections.edges[k+1]));
        const auto beyond=std::upper_bound(stations.begin(),stations.end(),seed_xi)-stations.begin();
        if (beyond==static_cast<std::ptrdiff_t>(stations.size()) || !formed[beyond])
          return tip;

        const auto graph=sections.accepted_graph(tip,angles,formed);
        const auto &fe=simulator.get_fe();
        const auto c=simulator.introspection().component_indices.compositional_fields[phase_field_index];
        const auto &element=fe.base_element(fe.component_to_base_index(c).first);
        std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
        const unsigned int anchor=std::lower_bound(stations.begin(),stations.end(),incoming_seed_coordinate())-stations.begin();
        for (unsigned int k=anchor; k<formed.size() && (k<beyond || formed[k]); ++k)
          {
            const auto position=graph.at(stations[k]);
            double trace=0.;
            for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
              if (cell->is_locally_owned() && cell->bounding_box().point_inside(position,1.e-12))
                {
                  const auto unit=simulator.get_mapping().transform_real_to_unit_cell(cell,position);
                  if (!GeometryInfo<2>::is_inside_unit_cell(unit,1.e-12)) continue;
                  cell->get_dof_indices(ids);
                  double value=0.;
                  for (unsigned int j=0; j<element.n_dofs_per_cell(); ++j)
                    value+=element.shape_value(j,unit)*solution[ids[fe.component_to_system_index(c,j)]];
                  trace=std::max(trace,value);
                }
            // A formed station carries the directional kernel forward only
            // while the maximum of its two DG phase traces supports the tip.
            constexpr double mechanical_tip_phase = 0.05;
            if (Utilities::MPI::max(trace,simulator.get_mpi_communicator()) < mechanical_tip_phase) break;
            if (stations[k]>seed_xi) tip=position;
          }
      }
    return tip;
  }

  template <int dim>
  SectionPressures StripMaterialHistory<dim>::section_pressures() const
  {
    require_native_history();
    SectionPressures result;
    result.values.assign(accepted.sections.size(), prescribed_compression);
    if constexpr (dim == 2)
      if (normal_stress.uses_adiabat())
        {
          const auto &box = Plugins::get_plugin_as_type<const GeometryModel::Box<dim>>(simulator.get_geometry_model());
          std::vector<double> angles;
          std::vector<unsigned int> formed;
          for (const auto &section : accepted.sections)
            {
              angles.push_back(section.angle);
              formed.push_back(section.formed);
            }
          result.stations = geometry->pressure_stations(seed_tip_position, box.get_origin() + box.get_extents(), angles, formed);
          for (unsigned int k = 0; k < result.values.size(); ++k)
            {
              const auto &point = result.stations[k];
              const double pressure = stage_pressure(point);
              if (!(std::isfinite(pressure) && pressure > 0.))
                {
                  std::ostringstream message;
                  message << "Invalid adiabatic fault compression " << pressure << " Pa at strip " << k
                          << " position " << point << " m. Friction requires finite positive compression.";
                  AssertThrow(false, ExcMessage(message.str()));
                }
              result.values[k] = pressure;
            }
        }
    return result;
  }

  namespace
  {
    using PlaneTensor = SymmetricTensor<2,2>;

    PlaneTensor in_plane(const Stress &tensor)
    {
      PlaneTensor result;
      result[0][0] = tensor[0][0];
      result[1][1] = tensor[1][1];
      result[0][1] = tensor[0][1];
      return result;
    }

    Stress deviator(const PlaneTensor &tensor)
    {
      Stress result;
      result[0][0] = tensor[0][0];
      result[1][1] = tensor[1][1];
      result[0][1] = tensor[0][1];
      result[2][2] = -(tensor[0][0] + tensor[1][1]);
      return result;
    }

    // Each cut-cell quadrature weight is a reference area. On the admitted
    // Cartesian boxes the physical Jacobian is constant and cancels between
    // the mass matrix and its RHS. Subtract a constant first to preserve a
    // uniform prestress (including the granite's 52.5 MPa) exactly.
    std::vector<PlaneTensor>
    project_tensor(const FiniteElement<2>          &element,
                   const Quadrature<2>             &rule,
                   const std::vector<PointHistory> &points,
                   Stress MaxwellState::*           member)
    {
      const PlaneTensor origin = in_plane(points.front().*member);
      std::vector<PlaneTensor> offsets;
      offsets.reserve(points.size());
      for (const auto &point : points)
        offsets.push_back(in_plane(point.*member) - origin);
      std::vector<PlaneTensor> coefficients(element.n_dofs_per_cell(), origin);
      if (std::any_of(offsets.begin(), offsets.end(), [](const auto &value) { return value != PlaneTensor(); }))
        {
          FullMatrix<double> projection(element.n_dofs_per_cell(),rule.size());
          // A physical strip may request order two. The native rule then
          // samples the RHS, while Gauss(3) still integrates the Q2 mass
          // exactly even on an uncut cell with only four material points.
          FETools::compute_projection_from_quadrature_points_matrix(element,QGauss<2>(3),rule,projection);
          FETools::compute_projection_from_quadrature_points(projection, offsets, coefficients);
          for (auto &coefficient : coefficients)
            coefficient += origin;
        }
      return coefficients;
    }

    Stress sample_tensor(const FiniteElement<2>          &element,
                         const std::vector<PlaneTensor> &coefficients,
                         const Point<2>                 &unit_point)
    {
      PlaneTensor value = coefficients.front();
      for (unsigned int j=1; j<coefficients.size(); ++j)
        value += element.shape_value(j,unit_point) * (coefficients[j] - coefficients.front());
      return deviator(value);
    }
  }

  template <int dim>
  void StripMaterialHistory<dim>::sample_stress_fields(const LinearAlgebra::BlockVector &solution,
                                                       const std::array<unsigned int,3> &stress_fields,
                                                       const std::set<CellId>           *children)
  {
    if constexpr (dim == 2)
      {
        const auto &system = simulator.get_fe();
        const auto &intro = simulator.introspection();
        const auto &element = system.base_element(intro.base_elements.compositional_fields[stress_fields[0]]);
        std::vector<types::global_dof_index> indices(system.n_dofs_per_cell());
        std::vector<PlaneTensor> coefficients(element.n_dofs_per_cell());
        bool finite = true;
        for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned() && (children == nullptr || children->count(cell->id())))
            {
              cell->get_dof_indices(indices);
              for (unsigned int c=0; c<stress_fields.size(); ++c)
                {
                  const auto component = intro.component_indices.compositional_fields[stress_fields[c]];
                  for (unsigned int j=0; j<coefficients.size(); ++j)
                    coefficients[j].access_raw_entry(c) = solution[indices[system.component_to_system_index(component,j)]];
                }
              const auto &rule = native_quadrature(cell->id());
              auto &points = accepted.cells.at(cell->id());
              for (unsigned int q=0; q<rule.size(); ++q)
                {
                  points[q].stress = sample_tensor(element,coefficients,rule.point(q));
                  for (unsigned int c=0; c<Stress::n_independent_components; ++c)
                    finite = finite && std::isfinite(points[q].stress.access_raw_entry(c));
                }
            }
        AssertThrow(Utilities::MPI::min(static_cast<int>(finite),simulator.get_mpi_communicator()),
                    ExcMessage("The DG stress fields must give finite native stress, including zz = -(xx + yy)."));
      }
  }

  namespace
  {
    // Cartesian components of the unresolved A/F, followed by the accumulated
    // positive and negative engineering shears. These live at native points.
    using NativeValues = Tensor<1,5>;
    using NativeField = std::map<CellId,std::vector<NativeValues>>;

    std::vector<double> interpolation_weights(const QGauss<1> &line, const double x)
    {
      const unsigned int n = line.size();
      std::vector<double> weights(n);
      for (unsigned int j=0; j<n; ++j)
        {
          const double node = line.point(j)[0];
          if (std::abs(x-node)<=16.*std::numeric_limits<double>::epsilon())
            {
              std::fill(weights.begin(),weights.end(),0.);
              weights[j]=1.;
              break;
            }
          long double weight = 1.;
          for (unsigned int k=0; k<n; ++k)
            if (j!=k)
              weight *= (x-line.point(k)[0])/(node-line.point(k)[0]);
          weights[j] = weight;
        }
      return weights;
    }

    // Each cut polygon consists of tensor Gauss blocks between consecutive
    // projected corners. The two chord ends are affine in station within a
    // block, so both reference coordinates are recovered from the stored rule.
    NativeValues sample_native_block(const Quadrature<2>              &rule,
                                     const std::vector<NativeValues> &data,
                                     const Tensor<1,2>               &station_gradient,
                                     const QGauss<1>                 &line,
                                     const Point<2>                  &point)
    {
      const unsigned int n = line.size();
      const double z0 = line.point(0)[0], span = line.point(n-1)[0]-z0;
      for (unsigned int b=0; b<rule.size(); b+=n*n)
        {
          const auto &p0 = rule.point(b);
          const auto &p1 = rule.point(b+(n-1)*n);
          const double row = (station_gradient*(point-p0))/(station_gradient*(p1-p0));
          const double u = z0 + span*row;
          if (u>1.+1e-11 && b+n*n<rule.size())
            continue;
          const Point<2> first = p0+row*(p1-p0);
          const Point<2> last = rule.point(b+n-1)+row*(rule.point(b+n*n-1)-rule.point(b+n-1));
          const auto chord = last-first;
          const double v = z0+span*((point-first)*chord)/chord.norm_square();
          const auto outer = interpolation_weights(line,std::clamp(u,0.,1.));
          const auto inner = interpolation_weights(line,std::clamp(v,0.,1.));
          NativeValues value = data[b];
          for (unsigned int i=0; i<n; ++i)
            for (unsigned int j=0; j<n; ++j)
              value += (outer[i]*inner[j])*(data[b+i*n+j]-data[b]);
          return value;
        }
      AssertThrow(false,ExcInternalError());
      return {};
    }

    // The signed DG update already transports the resolved part. Pull back
    // only its native remainder and the shear inventories using the same
    // accepted physical velocity. New rock has no unresolved mode or
    // accumulated slip. The inflow DG load supplies its prescribed strain.
    NativeField pull_back_native_history(const SimulatorAccess<2> &sim,
                                         const StripMaterialHistory<2> &material,
                                         const unsigned int        order,
                                         const NativeField        &native,
                                         const double              duration)
    {
      using Lookup = Utilities::MPI::RemotePointEvaluation<2>;
      const auto &box = Plugins::get_plugin_as_type<const GeometryModel::Box<2>>(sim.get_geometry_model());
      const auto lo = box.get_origin(), hi = lo+box.get_extents();
      const auto *reference = FaultLoadingReference<2>::get(sim.get_boundary_velocity_manager());
      std::vector<Point<2>> arrival;
      std::vector<Tensor<1,2>> initial_velocity;
      std::vector<std::pair<CellId,unsigned int>> keys;
      double inverse_time = 0.;
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            const auto &rule = material.native_quadrature(cell->id());
            FEValues<2> fe(sim.get_mapping(),sim.get_fe(),rule,update_values|update_quadrature_points);
            fe.reinit(cell);
            std::vector<Tensor<1,2>> velocity(rule.size());
            fe[sim.introspection().extractors.velocities].get_function_values(sim.get_old_solution(),velocity);
            for (unsigned int q=0; q<rule.size(); ++q)
              {
                arrival.push_back(fe.quadrature_point(q));
                if (reference)
                  velocity[q] += reference->velocity(arrival.back());
                for (unsigned int d=0; d<2; ++d)
                  inverse_time = std::max(inverse_time,std::abs(velocity[q][d])/(cell->vertex(3)[d]-cell->vertex(0)[d]));
                initial_velocity.push_back(velocity[q]);
                keys.emplace_back(cell->id(),q);
              }
          }
      inverse_time = Utilities::MPI::max(inverse_time,sim.get_mpi_communicator());
      if (inverse_time==0.)
        return native;
      const unsigned int steps = std::max(1.,std::ceil(2.*inverse_time*duration));
      const double dt = duration/steps;
      GridTools::Cache<2> cache(sim.get_triangulation(),sim.get_mapping());
      Lookup lookup(typename Lookup::AdditionalData(1e-10,true));
      std::vector<bool> exterior(arrival.size(),false);
      const auto sample_velocity = [&](std::vector<Point<2>> points)
      {
        for (auto &p : points)
          for (unsigned int d=0; d<2; ++d)
            p[d]=std::clamp(p[d],lo[d],hi[d]);
        lookup.reinit(cache,points);
        AssertThrow(lookup.all_points_found(),ExcMessage("Unable to locate a native parcel characteristic."));
        auto values = VectorTools::point_values<2>(lookup,sim.get_dof_handler(),sim.get_old_solution(),
                                                   VectorTools::EvaluationFlags::avg,sim.introspection().component_indices.velocities[0]);
        if (reference)
          for (unsigned int i=0; i<values.size(); ++i)
            values[i]+=reference->velocity(points[i]);
        return values;
      };
      std::vector<Point<2>> departure = arrival;
      for (unsigned int step=0; step<steps; ++step)
        {
          const auto velocity = step==0 ? initial_velocity : sample_velocity(departure);
          auto half = departure;
          for (unsigned int i=0; i<half.size(); ++i)
            half[i] -= .5*dt*velocity[i];
          const auto midpoint_velocity = sample_velocity(std::move(half));
          for (unsigned int i=0; i<departure.size(); ++i)
            for (unsigned int d=0; d<2; ++d)
              {
                departure[i][d] -= dt*midpoint_velocity[i][d];
                if (departure[i][d]<lo[d] || departure[i][d]>hi[d])
                  exterior[i]=true;
                departure[i][d]=std::clamp(departure[i][d],lo[d],hi[d]);
              }
        }
      lookup.reinit(cache,departure);
      AssertThrow(lookup.all_points_found(),ExcMessage("Unable to locate incoming native material history."));
      const QGauss<1> line(order);
      const auto carried = lookup.evaluate_and_process<NativeValues>(
                             [&](const ArrayView<NativeValues> &values,const Lookup::CellData &cells)
      {
        for (const auto c : cells.cell_indices())
          {
            const auto cell=cells.get_active_cell_iterator(c);
            const auto id=cell->id();
            const auto points=cells.get_unit_points(c);
            auto output=cells.get_data_view(c,values);
            Tensor<1,2> gradient;
            for (unsigned int d=0; d<2; ++d)
              gradient[d]=(material.has_material_sections() ? material.sections().tangent[d] : double(d==0))*(cell->vertex(3)[d]-cell->vertex(0)[d]);
            for (unsigned int i=0; i<points.size(); ++i)
              output[i]=sample_native_block(material.native_quadrature(id),native.at(id),gradient,line,points[i]);
          }
      });
      NativeField result=native;
      for (unsigned int i=0; i<keys.size(); ++i)
        {
          const auto &[id,q]=keys[i];
          if (departure[i]!=arrival[i] || exterior[i])
            result[id][q]=exterior[i] ? NativeValues() : carried[i];
        }
      return result;
    }
  }

  template <int dim>
  void StripMaterialHistory<dim>::include_parcel_traction(const double phase, const Stress &strain, const Stress &plane)
  {
    if (phase > 0.)
      {
        const auto law = point_law.degradation(phase);
        const double conjugate = 2.*(strain*plane) * law.intact_factor / law.excess_numerator;
        minimum_conjugate = std::min(minimum_conjugate,conjugate);
        maximum_conjugate = std::max(maximum_conjugate,conjugate);
      }
  }

  template <int dim>
  void StripMaterialHistory<dim>::inflow_mobile_strain(const History    &source,
                                                       const Point<dim> &point,
                                                       const double      time,
                                                       const double      phase,
                                                       Vector<double>   &values)
  {
    inlet_strain.set_time(time);
    inlet_strain.vector_value(point,values);
    if constexpr (dim == 2)
      {
        PlaneTensor strain;
        for (unsigned int c=0; c<3; ++c)
          strain.access_raw_entry(c) = values[c];
        const auto *nodal=prescribed_cohesive_curve(simulator);
        if (nodal)
          include_parcel_traction(phase,deviator(strain),nodal->plane(nodal->curve_at(time)));
        else
          {
            const auto &geometry = sections();
            const double xi = geometry.coordinate(point);
            const unsigned int k = std::clamp<std::ptrdiff_t>(std::upper_bound(geometry.edges.begin(),geometry.edges.end(),xi)
                                                              -geometry.edges.begin()-1,0,source.sections.size()-1);
            include_parcel_traction(phase,deviator(strain),geometry.shear(source.sections[k].angle));
          }
      }
    const double fraction = point_law.degradation(phase).fraction();
    if (fraction > 0.)
      values /= fraction;
    else
      AssertThrow(values.linfty_norm()==0.,ExcMessage("Incoming intact rock must have zero recoverable cohesive strain."));
  }

  template <int dim>
  Transport::CellStress
  StripMaterialHistory<dim>::project_mobile_strain(const unsigned int               stress_field,
                                                   const History                   &source,
                                                   const LinearAlgebra::BlockVector &fields,
                                                   const double                     time)
  {
    Transport::CellStress result;
    if constexpr (dim == 2)
      {
        const auto *nodal=prescribed_cohesive_curve(simulator);
        const Stress curve_plane=nodal ? nodal->plane(nodal->curve_at(time)) : Stress();
        native_remainder.clear();
        minimum_conjugate = std::numeric_limits<double>::infinity();
        maximum_conjugate = -minimum_conjugate;
        const auto &dg = simulator.get_fe().base_element(simulator.introspection().base_elements.compositional_fields[stress_field]);
        for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              const auto id = cell->id();
              const auto &rule = native_quadrature(id);
              const auto phase = phase_on_rule(simulator,cell,rule,phase_field_index,fields);
              auto points = source.cells.at(id);
              for (unsigned int q=0; q<points.size(); ++q)
                {
                  include_parcel_traction(phase[q],points[q].cohesive_strain,nodal ? curve_plane : geometry->shear(source.sections[geometry->cells.at(id).section[q]].angle));
                  const double fraction = point_law.degradation(phase[q]).fraction();
                  if (fraction > 0.)
                    points[q].cohesive_strain /= fraction;
                  else
                    AssertThrow(points[q].cohesive_strain == Stress(), ExcMessage("Intact parcel carries recoverable strain."));
                }
              result.emplace(id, project_tensor(dg,rule,points,&MaxwellState::cohesive_strain));
              auto &data=native_remainder[id];
              data.resize(rule.size());
              for (unsigned int q=0; q<rule.size(); ++q)
                {
                  const auto residual=in_plane(points[q].cohesive_strain-sample_tensor(dg,result.at(id),rule.point(q)));
                  for (unsigned int c=0; c<3; ++c)
                    data[q][c]=residual.access_raw_entry(c);
                  data[q][3]=.5*(points[q].absolute_shear+points[q].signed_shear);
                  data[q][4]=.5*(points[q].absolute_shear-points[q].signed_shear);
                }
            }
      }
    return result;
  }

  template <int dim>
  std::map<CellId,std::vector<IncomingPoint>>
  StripMaterialHistory<dim>::transported_native_history(const Transport::CellStress      &stress,
                                                        const Transport::CellStress      &strain_increment,
                                                        const unsigned int               stress_field,
                                                        const History                    &source,
                                                        const LinearAlgebra::BlockVector &fields,
                                                        const LinearAlgebra::BlockVector &arriving,
                                                        const double                     end_time,
                                                        const double                     duration)
  {
    std::map<CellId,std::vector<IncomingPoint>> result;
    if constexpr (dim == 2)
      {
        // DG transports the resolved part of A/F with the Cartesian stress.
        // The native remainder uses the upstream material point.
        const auto &dg = simulator.get_fe().base_element(simulator.introspection().base_elements.compositional_fields[stress_field]);
        // A cohesive crack has one shear mode P = sym(t x n), P:P = 1/2.
        // At an intact point the energy domain is {0}. A prospective plane
        // also carries no strain before formation (its direction may change).
        // Reconstruct the arriving increment in the receiving point's
        // admissible space. This is a projection of internal crack strain;
        // the Cartesian physical stress retains all transported components.
        std::vector<Stress> planes;
        const auto *nodal=prescribed_cohesive_curve(simulator);
        const Stress curve_plane=nodal ? nodal->plane(nodal->curve_at(end_time)) : Stress();
        if (!nodal) for (const auto &strip : source.sections)
          planes.push_back(geometry->shear(strip.angle));
        minimum_conjugate = Utilities::MPI::min(minimum_conjugate,simulator.get_mpi_communicator());
        maximum_conjugate = Utilities::MPI::max(maximum_conjugate,simulator.get_mpi_communicator());
        const auto carried=pull_back_native_history(simulator,*this,quadrature_order,native_remainder,duration);
        double maximum_discarded = 0.;
        for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              const auto id = cell->id();
              const auto &rule = native_quadrature(id);
              const auto phase = phase_on_rule(simulator,cell,rule,phase_field_index,fields);
              const auto arriving_phase = phase_on_rule(simulator,cell,rule,phase_field_index,arriving);
              auto &incoming = result[id];
              incoming.resize(rule.size());
              for (unsigned int q=0; q<rule.size(); ++q)
                {
                  incoming[q].phase = arriving_phase[q];
                  incoming[q].accepted_phase = phase[q];
                  incoming[q].stress = sample_tensor(dg,stress.at(id),rule.point(q));
                  const auto &donor=carried.at(id)[q];
                  const auto &local=native_remainder.at(id)[q];
                  PlaneTensor subcell_change;
                  for (unsigned int c=0; c<3; ++c)
                    subcell_change.access_raw_entry(c)=donor[c]-local[c];
                  const Stress increment = sample_tensor(dg,strain_increment.at(id),rule.point(q))+deviator(subcell_change);
                  const double positive=std::max(0.,donor[3]), negative=std::max(0.,donor[4]);
                  incoming[q].signed_shear = donor[3]==local[3] && donor[4]==local[4] ?
                                             source.cells.at(id)[q].signed_shear : positive-negative;
                  incoming[q].absolute_shear = donor[3]==local[3] && donor[4]==local[4] ?
                                               source.cells.at(id)[q].absolute_shear : positive+negative;
                  const double before = point_law.degradation(phase[q]).fraction();
                  const double after = point_law.degradation(physical_phase(arriving_phase[q])).fraction();
                  const Stress &plane=nodal ? curve_plane : planes[geometry->cells.at(id).section[q]];
                  const bool formed=nodal || source.sections[geometry->cells.at(id).section[q]].formed;
                  const Stress admissible = formed ? 2.*(increment*plane)*plane : Stress();
                  // D_t(A/F)=0 during transport, F=C/(1+C). Reconstruct
                  // at the incoming phase, including the transported native
                  // remainder, so strain and stored energy vanish at intact rock.
                  const Stress &native = source.cells.at(id)[q].cohesive_strain;
                  incoming[q].cohesive_strain = before == after ? native :
                                                (before > 0. ? (native / before) * after : Stress());
                  incoming[q].cohesive_strain += after * admissible;
                  // During the homogeneous transport substep the scalar
                  // a/C is carried with the same parcel as a and phi. Limit
                  // the reconstructed strain only if it would create a new
                  // extremum of that passive conjugate. Compare in extended
                  // precision to retain the finite-strain limit as phi -> 1.
                  const auto law = point_law.degradation(arriving_phase[q]);
                  if (formed && after>0. && law.intact_factor>0. &&
                      minimum_conjugate<=maximum_conjugate)
                    {
                      const double shear = 2.*(incoming[q].cohesive_strain*plane);
                      const long double conjugate = static_cast<long double>(shear)*law.intact_factor/law.excess_numerator;
                      if (conjugate<minimum_conjugate || conjugate>maximum_conjugate)
                        {
                          const long double bounded = std::clamp<long double>(conjugate,minimum_conjugate,maximum_conjugate);
                          incoming[q].cohesive_strain = static_cast<double>(bounded*law.excess_numerator/law.intact_factor)*plane;
                        }
                    }
                  maximum_discarded = std::max(maximum_discarded,(increment-admissible).norm());
                }
            }
        maximum_discarded = Utilities::MPI::max(maximum_discarded,simulator.get_mpi_communicator());
        simulator.get_pcout() << "   Maximum cohesive transport increment outside the crack shear space: "
                              << maximum_discarded << "." << std::endl;
      }
    return result;
  }

  template <int dim>
  void StripMaterialHistory<dim>::begin_attempt()
  {
    require_native_history();
    trial.reset();
    parcel_parent.clear();
    stage_pressure = normal_stress.stage_pressure_function(simulator);
  }

  template <int dim>
  void StripMaterialHistory<dim>::transport_history_leg(const std::array<unsigned int,3>  &stress_fields,
                                                        const LinearAlgebra::BlockVector &fields,
                                                        const Transport::StressInflow    &inflow,
                                                        const double                     start,
                                                        const double                     duration,
                                                        const bool                       outgoing,
                                                        LinearAlgebra::BlockVector       &destination)
  {
    if constexpr (dim == 2)
      {
        const History &source = outgoing ? *trial : accepted;
        const auto &boundary = simulator.get_boundary_composition_manager().stage_time_boundary_composition();
        const Transport::ScalarInflow<dim> phase_inflow = [&](const auto id, const auto &point, const double time)
        {
          return boundary(id,point,phase_field_index,time);
        };
        const Transport::StressInflow strain_inflow = [&](const auto id, const auto &point, const double time, Vector<double> &values)
        {
          const auto phase = phase_inflow(id,point,time);
          if (!phase)
            return false;
          inflow_mobile_strain(source,point,time,*phase,values);
          return true;
        };
        auto &receivers = outgoing ? destination : parcel_fields;
        receivers.reinit(fields);
        receivers = fields;
        if (outgoing)
          Transport::advect_phase_with_production(simulator,phase_field_index,phase_inflow,parcel_fields,fields,start,duration,receivers);
        else
          Transport::advect_scalar_into(simulator,phase_field_index,phase_inflow,true,fields,start,duration,receivers);
        auto strain = project_mobile_strain(stress_fields[0],source,fields,start);
        const auto &dg = simulator.get_fe().base_element(simulator.introspection().base_elements.compositional_fields[stress_fields[0]]);
        Transport::CellStress recovered;
        double projection = 0.;
        if (outgoing)
          for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                const auto &rule = native_quadrature(cell->id());
                const auto &points = source.cells.at(cell->id());
                auto &coefficients = recovered[cell->id()];
                coefficients = project_tensor(dg,rule,points,&MaxwellState::stress);
                for (unsigned int q=0; q<rule.size(); ++q)
                  {
                    const auto field = sample_tensor(dg,coefficients,rule.point(q));
                    const auto &native = points[q].stress;
                    projection += cell->measure()*rule.weight(q)*((field-native)*(field+native))/(4.*point_law.G);
                  }
              }
        const auto stress = Transport::advect_stress(simulator,stress_fields,simulator.get_old_solution(),
                                                     inflow,start,duration,&strain,strain_inflow,outgoing ? &recovered : nullptr);
        auto incoming = transported_native_history(stress,strain,stress_fields[0],source,fields,receivers,start+duration,duration);
        if (!outgoing)
          {
            parcel_parent = std::move(incoming);
            return;
          }

        const auto comm = simulator.get_mpi_communicator();
        double bulk = 0., cohesive = 0., fracture = 0., fracture_change = 0.;
        for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              const auto &rule = native_quadrature(cell->id());
              auto &points = trial->cells.at(cell->id());
              for (unsigned int q=0; q<rule.size(); ++q)
                {
                  const auto &point = incoming.at(cell->id())[q];
                  points[q] = point;
                  bulk += cell->measure()*rule.weight(q)*(point.stress*point.stress)/(4.*point_law.G);
                  cohesive += cell->measure()*rule.weight(q)*point_law.cohesive_energy(point.cohesive_strain,point.phase);
                }
            }
        const auto block = simulator.introspection().block_indices.compositional_fields[phase_field_index];
        const auto &energy = simulator.get_parameters().surface_energy_model;
        PhaseField::FractureRows(simulator,phase_field_index).add_energy_and_change(
          [&](const auto i){return receivers.block(block)[i];},[&](const auto i){return fields.block(block)[i];},
          energy.fracture_energy/(energy.geometry.normalization()*energy.length_scale),fracture,fracture_change);
        bulk = Utilities::MPI::sum(bulk,comm);
        cohesive = Utilities::MPI::sum(cohesive,comm);
        projection = Utilities::MPI::sum(projection,comm);
        const double change = bulk-trial_balance.bulk + cohesive-trial_balance.cohesive + Utilities::MPI::sum(fracture_change,comm);
        trial_balance.bulk = bulk;
        trial_balance.cohesive = cohesive;
        trial_balance.fracture = Utilities::MPI::sum(fracture,comm);
        trial_balance.projection_energy = projection;
        trial_balance.outgoing_transport_energy = change-projection;
        trial_balance.transport_energy += change-projection;
        trial_balance.storage_change += change;
        MaterialModel::write_fault_stress_fields(simulator,stress_fields,receivers,
                                                [&](const auto &cell) -> const auto & {return stress.at(cell->id());});
      }
  }

  template <int dim>
  void StripMaterialHistory<dim>::stage_candidate(History &&candidate, const Balance &ledger)
  {
    trial = std::make_unique<History>(std::move(candidate));
    trial_balance = ledger;
  }

  template <int dim>
  std::vector<double> StripMaterialHistory<dim>::checkpoint_parameters() const
  {
    const auto &energy = simulator.get_parameters().surface_energy_model;
    std::vector<double> signature = {energy.fracture_energy, energy.length_scale, simulator.get_parameters().phase_discontinuous_penalty,
                                     prescribed_compression, seed_tip_position[0], seed_tip_position[1], point_law.G, point_law.eta, point_law.m
                                    };
    const auto parameters = resistance_law->parameters();
    signature.insert(signature.end(), parameters.begin(), parameters.end());
    if (fix_phase)
      signature.push_back(1.);
    return signature;
  }

  template <int dim>
  void StripMaterialHistory<dim>::save(std::map<std::string, std::string> &status) const
  {
    if (!has_native_history())
      return;
    const auto pressure_profile = normal_stress.checkpoint_profile(simulator);
    using CellRecord = std::pair<std::array<Point<2>, 4>, std::vector<PointHistory>>;
    std::map<std::string, CellRecord> local;
    if constexpr(dim == 2)
      for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            auto &record = local[cell->id().to_string()];
            for (const auto v : cell->vertex_indices())
              record.first[v] = cell->vertex(v);
            record.second = accepted.cells.at(cell->id());
          }
    auto parts = Utilities::MPI::gather(simulator.get_mpi_communicator(), local);
    if (Utilities::MPI::this_mpi_process(simulator.get_mpi_communicator()) == 0)
      {
        std::map<std::string, CellRecord> all;
        for (auto &part : parts)
          all.merge(part);
        std::ostringstream out;
        {
          aspect::oarchive ar(out);
          ar << checkpoint_parameters() << quadrature_order;
          if (const auto *curve = prescribed_cohesive_curve(simulator))
            {
              const auto trace = curve->curve_at(accepted.time);
              std::vector<Point<2>> positions;
              for (const auto &label : trace.labels())
                positions.push_back(label.position);
              ar << accepted.step << accepted.time << resistance_law->name() << positions
                 << accepted.vertex_rates << accepted.vertex_tractions << accepted.vertex_slip << resistance_law->state();
            }
          else
            ar << seed_angle_degrees << geometry->edges << accepted.step << accepted.time
               << resistance_law->name() << accepted.sections << resistance_law->state();
          ar << all;
        }
        status[cell_rules ? "Prescribed cohesive curve v1" : "Transported growing fault v4"] = out.str();
        status["Growing fault crack geometry"] = simulator.get_parameters().surface_energy_model.geometry.name();
        if (geometry && requested_strip_width > 0.)
          status["Growing fault target strip width"] = Utilities::to_string(requested_strip_width);
        if (normal_stress.uses_adiabat())
          {
            std::ostringstream bytes;
            {
              aspect::oarchive archive(bytes);
              archive << pressure_profile << accepted.friction_pressures.stations
                      << accepted.friction_pressures.values;
            }
            status["Growing friction pressure profile"] = bytes.str();
          }
        if (balance_available)
          {
            std::ostringstream bytes;
            {
              aspect::oarchive archive(bytes);
              archive << last_balance << last_balance.outgoing_transport_energy;
            }
            status["Growing fault accepted balance v3"] = bytes.str();
          }
      }
  }

  template <int dim>
  void StripMaterialHistory<dim>::load(const std::map<std::string, std::string> &status)
  {
    const bool curve = prescribed_cohesive_curve(simulator);
    const auto named = status.find(curve ? "Prescribed cohesive curve v1" : "Transported growing fault v4");
    AssertThrow(!curve || named != status.end(), ExcMessage("A prescribed curve checkpoint must contain its material vertex histories."));
    const auto legacy = status.find("Transported growing fault v3");
    AssertThrow(named != status.end() || legacy != status.end(),
                ExcMessage("Growing fault restart requires a transported stress checkpoint. "
                           "Start from initial conditions: native-only archives lack the accepted DG stress fields."));
    // The v3 writer admitted only AT1. Version 4 requires an explicit
    // identity even when two choices give exactly the same degradation scale.
    const auto geometry = status.find("Growing fault crack geometry");
    AssertThrow(named == status.end() || geometry != status.end(),
                ExcMessage("Growing fault checkpoint is missing its crack geometry."));
    const std::string saved_law = named == status.end() ? "AT1" : geometry->second;
    const auto &selected_law = simulator.get_parameters().surface_energy_model.geometry.name();
    AssertThrow(saved_law == selected_law,
                ExcMessage("Growing fault crack geometry changed from " + saved_law +
                           " in the checkpoint to " + selected_law + " in the input."));
    const auto profile = status.find("Growing friction pressure profile");
    AssertThrow((profile != status.end()) == normal_stress.uses_adiabat(),
                ExcMessage("Growing fault friction pressure source differs from the checkpoint."));
    if (profile != status.end())
      {
        std::istringstream bytes(profile->second);
        aspect::iarchive archive(bytes);
        std::string definition;
        archive >> definition >> accepted.friction_pressures.stations >> accepted.friction_pressures.values;
        AssertThrow(definition == normal_stress.checkpoint_profile(simulator),
                    ExcMessage("Growing fault friction pressure profile differs from the checkpoint."));
      }
    checkpoint_bytes = (named != status.end() ? named : legacy)->second;
    auto entry = status.find("Growing fault accepted balance v3");
    const bool two_legs = entry != status.end();
    if (!two_legs)
      entry = status.find("Growing fault accepted balance v2");
    balance_available = entry != status.end();
    if (balance_available)
      {
        std::istringstream bytes(entry->second);
        aspect::iarchive archive(bytes);
        archive >> last_balance;
        if (two_legs)
          archive >> last_balance.outgoing_transport_energy;
      }
  }

  template class StripMaterialHistory<2>;
  template class StripMaterialHistory<3>;
}
