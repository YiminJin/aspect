/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault/stress_fields.h>
#include <aspect/phase_field/fracture_rows.h>
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/material_model/phase_field_fault/stationary_section.h>
#include <aspect/material_model/phase_field_fault/stationary_growth.h>
#include <aspect/material_model/phase_field_fault/cohesive_curve_history.h>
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
  void CohesiveCurveHistory<dim>::declare_parameters(ParameterHandler &prm)
  {
    prm.enter_subsection("Material model");
    prm.enter_subsection("Phase field fault");
    prm.declare_entry("Prescribed fault compression", "", Patterns::List(Patterns::Double(0.), 0, 1),
                      "Positive compression in Pa used by the signed fault resistance law. An empty entry "
                      "uses the explicitly supplied Surface pressure from legacy growing fault inputs.");
    prm.declare_entry("Fix cohesive phase", "false", Patterns::Bool(),
                      "Keep the incoming damage fixed during cohesive mechanics. "
                      "Slip, recoverable cohesive strain and rock stress continue to evolve. Inflow cohesive strain "
                      "supplies the dimensionless Cartesian xx, yy and xy tensor components at the boundary "
                      "stage time in seconds; xy is half the engineering shear on a horizontal plane.");
    prm.declare_entry("Cohesive integration", "transported nodal", Patterns::Selection("transported nodal|stationary elastic cuts"),
                      "Transported nodal carries history over both half steps. Stationary elastic cuts "
                      "use a prescribed straight elastic band with collocated signed rate and state. "
                      "Evolving phase requires a finite seed provider and full-depth Cartesian sections.");
    prm.declare_entry("Cell quadrature order", "6", Patterns::Integer(2),
                      "Gauss points per cell direction for prescribed cohesive curves.");
    prm.declare_entry("Cohesion", "1000", Patterns::Double(0),
                      "Magnitude of the effective shear in Pa at the homogeneous intact onset of phase growth.");
    prm.enter_subsection("Inflow cohesive strain");
    Functions::ParsedFunction<dim>::declare_parameters(prm,3);
    prm.leave_subsection();
    prm.leave_subsection();
    prm.leave_subsection();
  }

  template <int dim>
  CohesiveCurveHistory<dim>::CohesiveCurveHistory(const SimulatorAccess<dim> &simulator,
                                                  ParameterHandler           &prm,
                                                  const unsigned int          phase_field_index)
    : simulator(simulator),
      phase_field_index(phase_field_index)
  {
    const auto &p = simulator.get_parameters();
    const auto &energy = p.surface_energy_model;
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
    stationary = prm.get("Cohesive integration")=="stationary elastic cuts";
    if (stationary)
      {
#ifndef ASPECT_WITH_QUADMATH
        AssertThrow(false,ExcMessage("Stationary elastic cuts require a build with binary128 and libquadmath."));
#endif
        AssertThrow(dim==2 && !normal_stress.uses_adiabat() &&
                    prm.get("Resistance law")=="signed curve rate and state" &&
                    prm.get("Initial curve vertex ages").empty() && prm.get("Initial age").empty(),
                    ExcMessage("Stationary elastic cuts need constant compression and signed curve rate and state "
                               "with initial ages provided at the cuts."));
        AssertThrow(!p.initial_adaptive_refinement && !p.adaptive_refinement_interval &&
                    p.additional_refinement_times.empty() && !p.mesh_deformation_enabled,
                    ExcMessage("Stationary elastic cuts require a fixed mesh without adaptation or deformation."));
      }
    quadrature_order = stationary ? 8 : prm.get_integer("Cell quadrature order");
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
    point_law = {G, stationary ? std::numeric_limits<double>::infinity() : prm.get_double("Viscosity"), Kf * 2.*G *intact_slope / (strength * strength)};
    AssertThrow(G > 0. && point_law.eta > 0., ExcMessage("Growing fault requires positive Maxwell scales."));
    using Resistance = MaterialModel::Rheology::FaultResistance;
    resistance_law = Resistance::create(prm, stationary ? Resistance::Route::stationary_cuts : Resistance::Route::growing);
    prm.leave_subsection();
    prm.leave_subsection();
  }

  template <int dim>
  void CohesiveCurveHistory<dim>::accept_endpoint(const double duration)
  {
    if (trial)
      {
        if (stationary)
          {
            // Only this controller view is rounded. The next return reads
            // the binary128 age from the accepted station itself.
            if (const auto &growth=trial->stationary->growth)
              {
                AssertThrow(growth->retry_duration==0,ExcMessage("A bracketed loss requires a timestep retry."));
                resistance_law->set_initial_ages(trial->stationary->ages());
              }
            else
              resistance_law->restore_state(trial->stationary->ages());
          }
        else if (!resistance_law->state().empty())
          {
            const auto rates = resistance_law->curve_material_rates(trial->vertex_rates);
            for (unsigned int i=0; i<rates.size(); ++i)
              resistance_law->accept_rate(i, rates[i], duration);
          }
        accepted = std::move(*trial);
        trial.reset();
        last_balance = trial_balance;
        balance_available = true;
      }
  }

  template <int dim>
  void CohesiveCurveHistory<dim>::build_cartesian_cell_rules()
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
  MaterialFaultTrace<2> CohesiveCurveHistory<dim>::curve_at(const double time) const
  {
    const auto *provider = prescribed_cohesive_curve(simulator);
    auto curve = provider->curve_at(time);
    const auto &vertices = curve.labels();
    AssertThrow(vertices.size()>=2 && (accepted.vertex_rates.empty() || vertices.size()==accepted.vertex_rates.size()),
                ExcMessage("Prescribed cohesive curve must retain its ordered material vertices."));

    const auto &box = Plugins::get_plugin_as_type<const GeometryModel::Box<dim>>(simulator.get_geometry_model());
    const auto &origin = box.get_origin();
    const auto upper = origin + box.get_extents();
    const auto &first = vertices.front().position;
    // Only an explicitly full-depth guide has contacts. Do not relax the
    // interior check for a sharp band or a transported cohesive curve.
    if (stationary && (provider->stationary_band().section || provider->stationary_band().seed))
      {
        const double center=(origin[1]+upper[1])/2;
        AssertThrow(vertices.size()==2 && first==Point<2>(origin[0],center) &&
                    vertices.back().position==Point<2>(upper[0],center),
                    ExcMessage("A solved section requires two horizontal contacts spanning the box center."));
        return curve;
      }
    const auto chord = vertices.back().position-first;
    const double length = chord.norm();
    AssertThrow(std::isfinite(length) && length>0.,ExcMessage("Prescribed cohesive curve needs distinct endpoints."));
    const auto tangent = chord/length;
    const Tensor<1,2> normal({-tangent[1],tangent[0]});
    // Bound roundoff in distances (m) after subtracting translated coordinates.
    // Test the sign separately so even a very short backtrack is rejected.
    const double tolerance = 32.*std::numeric_limits<double>::epsilon()*(first.norm()+length);
    for (unsigned int i=0; i<vertices.size(); ++i)
      {
        const auto &x = vertices[i].position;
        for (unsigned int d=0; d<2; ++d)
          AssertThrow(x[d]>origin[d] && x[d]<upper[d],
                      ExcMessage("Prescribed cohesive curve vertices must be strictly inside the simulation box."));
        AssertThrow(std::abs((x-first)*normal)<=tolerance &&
                    (i==0 || (x-vertices[i-1].position)*tangent>0.),
                    ExcMessage("Prescribed cohesive curve must be straight and consistently ordered at time " +
                               Utilities::to_string(time,17) + " s, vertex " + std::to_string(i) + "."));
      }
    return curve;
  }

  template <int dim>
  void CohesiveCurveHistory<dim>::initialize_native_history(const std::array<unsigned int,3> &stress_fields)
  {
    if constexpr (dim == 2)
      {
        if (has_native_history())
          {
            AssertThrow(!stationary,ExcMessage("Cannot reinitialize stationary samples on a changed mesh."));
            // ASPECT has evaluated the initial composition model again after
            // refinement. Its new polynomial may differ from the prolonged
            // coarse field, even at native points on existing cells.
            Assert(simulator.get_timestep_number() == 0 && checkpoint_bytes.empty(), ExcInternalError());
            sample_stress_fields(simulator.get_old_solution(), stress_fields);
            return;
          }
        build_cartesian_cell_rules();
        if (stationary)
          {
            auto &initial=accepted.stationary.emplace();
            const auto data=prescribed_cohesive_curve(simulator)->stationary_band();
            AssertThrow(bool(data.seed)==!fix_phase,
                        ExcMessage("A finite seed requires evolving stationary phase. A frozen band requires Fix cohesive phase = true."));
            accepted.time=simulator.get_time();
            const auto &law = dynamic_cast<const MaterialModel::Rheology::CurveRateState &>(*resistance_law).cut_law();
            layout=std::make_unique<StationaryLayout>(simulator,curve_at(accepted.time),data,point_law,law,
                                                       curve_compression(),initial);
            if (!checkpoint_bytes.empty())
              {
                initial.restore(checkpoint_bytes,layout->signature(checkpoint_parameters()),accepted.step,accepted.time,last_balance);
                balance_available=accepted.step>0;
                checkpoint_bytes.clear();
              }
            if (initial.growth)
              initial.growth->validate(*layout,accepted.time);
            resistance_law->set_initial_ages(initial.ages());
            return;
          }
        const auto initialize_resistance = [this](const unsigned int vertices)
        {
          resistance_law->initialize(vertices);
          AssertThrow(resistance_law->linear_impedance() || !normal_stress.uses_adiabat(),
                      ExcMessage("Nonlinear cohesive resistance requires prescribed compression. "
                                 "Set Friction normal stress = prescribed constant."));
          AssertThrow(resistance_law->linear_impedance() || !resistance_law->curve_stations().empty(),
                      ExcMessage("A prescribed cohesive curve requires linear impedance or signed resistance at material stations."));
        };
        for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            accepted.cells[cell->id()].resize(native_quadrature(cell->id()).size());
        if (checkpoint_bytes.empty())
          {
            accepted.time = simulator.get_time();
            const auto count = curve_at(accepted.time).labels().size();
            initialize_resistance(count);
            accepted.vertex_rates.assign(count, 0.);
            accepted.vertex_tractions.assign(count, 0.);
            accepted.vertex_slip.assign(count, 0.);
            sample_stress_fields(simulator.get_old_solution(), stress_fields);
          }
        else
          {
            std::istringstream input(checkpoint_bytes);
            aspect::iarchive ar(input);
            unsigned int saved_quadrature_order;
            std::vector<double> signature;
            ar >> signature;
            std::vector<Point<2>> positions;
            std::string law;
            std::vector<double> state;
            ar >> saved_quadrature_order >> accepted.step >> accepted.time >> law >> positions
            >> accepted.vertex_rates >> accepted.vertex_tractions >> accepted.vertex_slip >> state;
            // The resumed Simulator clock may already be the next endpoint.
            // Bind stations to the saved material time (seconds) first.
            const auto trace = curve_at(accepted.time);
            const auto n = trace.labels().size();
            initialize_resistance(n);
            AssertThrow(signature == checkpoint_parameters(), ExcMessage("Growing fault physical parameters differ from the checkpoint."));
            AssertThrow(saved_quadrature_order == quadrature_order && law == resistance_law->name() &&
                        positions.size() == n && accepted.vertex_rates.size() == n &&
                        accepted.vertex_tractions.size() == n && accepted.vertex_slip.size() == n,
                        ExcMessage("Incompatible prescribed cohesive curve checkpoint."));
            for (unsigned int i=0; i<n; ++i)
              AssertThrow(trace.labels()[i].position == positions[i], ExcMessage("Checkpoint material vertices differ."));
            resistance_law->restore_state(std::move(state));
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

    /** Reconstruction on one old Cartesian cell in parent reference
     * coordinates. The native cohesive strain and accumulated shear use a
     * phase-weighted affine basis. ASPECT prolongs the DG stress separately. The constant Cartesian
     * Jacobian cancels from the local projection equations. */
    struct CellAffineFit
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

    CellAffineFit fit_cell_history(const Quadrature<2>             &rule,
                                   const std::vector<PointHistory> &history,
                                   const std::vector<double>       &phase,
                                   const std::vector<Point<2>>     &corners)
    {
      CellAffineFit fit {};
      // Enforce the constant and two linear test moments on this cell. Cohesive strain and shear use phase times an
      // affine function. They then vanish on intact material. In particular
      // cohesive energy remains integrable as phase tends to zero. Form the
      // phase-weighted mass and the native history load directly, avoiding
      // division by the tiny phase values near a crack's edge.
      long double mass = 0.;
      std::array<long double,2> centroid {};
      std::array<long double,Components {} .size()> sum {}, moment_x {}, moment_y {};
      for (unsigned int q=0; q<rule.size(); ++q)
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
      for (unsigned int q=0; q<rule.size(); ++q)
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
      // directions nearly cancel. The limiter preserves both cell integrals.
      double scale = 1.;
      for (const auto &corner : corners)
        {
          const auto d = corner-fit.phase_center;
          for (double sign :
               {
                 -1.,1.
               })
            {
              const double margin = fit.mean[absolute_index]+sign*fit.mean[signed_index];
              const double increment = (fit.dx[absolute_index]+sign*fit.dx[signed_index])*d[0]
                                       +(fit.dy[absolute_index]+sign*fit.dy[signed_index])*d[1];
              if (increment < 0. && margin < -increment)
                scale = std::min(scale, std::max(0.,margin)/(-increment));
            }
        }
      for (const unsigned int i :
      {
        signed_index,absolute_index
      })
      {
        fit.dx[i] *= scale;
        fit.dy[i] *= scale;
      }
      return fit;
    }
  }

  template <int dim>
  void CohesiveCurveHistory<dim>::validate_refinement() const
  {
    AssertThrow(!stationary,ExcMessage("Stationary elastic cuts cannot transfer history to a changed mesh."));
    AssertThrow(simulator.get_parameters().coarsening_fraction == 0.,
                ExcMessage("Growing fault mesh refinement requires zero Coarsening fraction."));
    AssertThrow(quadrature_order >= 4,
                ExcMessage("Growing fault remeshing requires Cell quadrature order >= 4 for phase-weighted history transfer."));
  }

  template <int dim>
  void CohesiveCurveHistory<dim>::prepare_history_transfer(parallel::distributed::Triangulation<dim> &mesh)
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
          const auto &cell_rule = native_quadrature(cell->id());
          const auto phase = accepted_phase_on_rule(simulator,cell,cell_rule,phase_field_index,accepted.step);
          std::vector<Point<2>> corners;
          for (const auto v : cell->vertex_indices())
            corners.push_back(GeometryInfo<2>::unit_cell_vertex(v));
          return dealii::Utilities::pack(fit_cell_history(cell_rule,old,phase,corners),false);
        }, true);
      }
  }

  template <int dim>
  void CohesiveCurveHistory<dim>::finish_history_transfer(parallel::distributed::Triangulation<dim> &mesh,
                                                          const std::array<unsigned int,3>            &stress_fields)
  {
    if constexpr (dim == 2)
      {
        if (transfer_handle == numbers::invalid_unsigned_int)
          return;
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
              const auto cell_fit = dealii::Utilities::unpack<CellAffineFit>(bytes.begin(),bytes.end(),false);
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
                      values.push_back(cell_fit.evaluate(parent_point,phase[q]));
                    }
                }
            }
        });
        // ASPECT has prolonged the authoritative DG stress with its own
        // solution transfer. Rebind native samples to that polynomial, including
        // its quadratic part on refined children.
        const auto &field = accepted.step == simulator.get_timestep_number() ?
                            simulator.get_solution() : simulator.get_old_solution();
        sample_stress_fields(field, stress_fields, &children);
        transfer_handle = numbers::invalid_unsigned_int;
        AssertThrow(accepted.cells.size() == mesh.n_locally_owned_active_cells(), ExcMessage("Growing mesh transfer missed native cell records."));
      }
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
      if (std::any_of(offsets.begin(), offsets.end(), [](const auto &value)
      {
        return value != PlaneTensor();
        }))
      {
        FullMatrix<double> projection(element.n_dofs_per_cell(),rule.size());
        // A cell rule may use order two. The native rule then
        // samples the RHS, while Gauss(3) still integrates the Q2 mass
        // exactly even on a cell with only four material points.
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
  void CohesiveCurveHistory<dim>::sample_stress_fields(const LinearAlgebra::BlockVector &solution,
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

    // Recover both interpolation coordinates from the stored Cartesian Gauss points.
    NativeValues sample_native_block(const Quadrature<2>              &rule,
                                     const std::vector<NativeValues> &data,
                                     const Tensor<1,2>               &station_gradient,
                                     const QGauss<1>                 &line,
                                     const Point<2>                  &point)
    {
      const unsigned int n = line.size();
      const double z0 = line.point(0)[0], span = line.point(n-1)[0]-z0;
      AssertDimension(rule.size(), n*n);
      const auto &p0 = rule.point(0);
      const auto &p1 = rule.point((n-1)*n);
      const double row = (station_gradient*(point-p0))/(station_gradient*(p1-p0));
      const double u = z0 + span*row;
      const Point<2> first = p0+row*(p1-p0);
      const Point<2> last = rule.point(n-1)+row*(rule.point(n*n-1)-rule.point(n-1));
      const auto chord = last-first;
      const double v = z0+span*((point-first)*chord)/chord.norm_square();
      const auto outer = interpolation_weights(line,std::clamp(u,0.,1.));
      const auto inner = interpolation_weights(line,std::clamp(v,0.,1.));
      NativeValues value = data[0];
      for (unsigned int i=0; i<n; ++i)
        for (unsigned int j=0; j<n; ++j)
          value += (outer[i]*inner[j])*(data[i*n+j]-data[0]);
      return value;
    }

    // The signed DG update already transports the resolved part. Pull back
    // only its native remainder and the shear inventories using the same
    // accepted physical velocity. New rock has no unresolved mode or
    // accumulated slip. The inflow DG load supplies its prescribed strain.
    NativeField pull_back_native_history(const SimulatorAccess<2> &sim,
                                         const CohesiveCurveHistory<2> &material,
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
              gradient[d]=double(d==0)*(cell->vertex(3)[d]-cell->vertex(0)[d]);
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

  // Range of a/C (signed elastic shear traction divided by G) over the
  // damaged source parcels and the inflow sampled at every SSPRK stage.
  struct ConjugateBounds
  {
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = -std::numeric_limits<double>::infinity();

    void include(const CohesiveMaxwell &point_law,
                 const double           phase,
                 const Stress          &strain,
                 const Stress          &plane)
    {
      if (phase > 0.)
        {
          const auto law = point_law.degradation(phase);
          const double conjugate = 2.*(strain*plane) * law.intact_factor / law.excess_numerator;
          minimum = std::min(minimum,conjugate);
          maximum = std::max(maximum,conjugate);
        }
    }

    void limit(const PhaseField::CohesiveDegradation &law,
               const Stress                          &plane,
               Stress                                &strain) const
    {
      // Compare a/C in extended precision to retain the finite-strain
      // limit as phase approaches one. At full damage C is infinite.
      if (law.intact_factor > 0. && minimum <= maximum)
        {
          const double shear = 2.*(strain*plane);
          const long double conjugate = static_cast<long double>(shear)*law.intact_factor/law.excess_numerator;
          if (conjugate < minimum || conjugate > maximum)
            {
              const long double bounded = std::clamp<long double>(conjugate,minimum,maximum);
              strain = static_cast<double>(bounded*law.excess_numerator/law.intact_factor)*plane;
            }
        }
    }
  };

  namespace
  {
    // Reconstruct A and accumulated shear at one native point. The receiver
    // supplies the two phases and keeps its full transported Cartesian stress.
    // Return the norm of the discarded part of the mobile strain increment.
    double reconstruct_native_strain_and_shear(const CohesiveMaxwell &point_law,
                                               const PointHistory    &source,
                                               const Stress          &resolved_increment,
                                               const NativeValues    &local,
                                               const NativeValues    &donor,
                                               const Stress          &plane,
                                               const ConjugateBounds &bounds,
                                               IncomingPoint         &receiver)
    {
      // The local A/F already contains r(local). Add only the change in
      // the remainder r = A/F - P_h(A/F) along the characteristic.
      PlaneTensor remainder_change;
      for (unsigned int c=0; c<3; ++c)
        remainder_change.access_raw_entry(c) = donor[c]-local[c];
      const Stress increment = resolved_increment + deviator(remainder_change);

      const double positive = std::max(0.,donor[3]);
      const double negative = std::max(0.,donor[4]);
      const bool unchanged = donor[3] == local[3] && donor[4] == local[4];
      receiver.signed_shear = unchanged ? source.signed_shear : positive-negative;
      receiver.absolute_shear = unchanged ? source.absolute_shear : positive+negative;

      // P:P = 1/2. Project the increment alone onto the receiving plane.
      // Intact rock admits only zero crack strain. Keep the original value
      // without dividing and rescaling when the mobile fraction is unchanged.
      const double before = point_law.degradation(receiver.accepted_phase).fraction();
      const double after = point_law.degradation(physical_phase(receiver.phase)).fraction();
      const Stress admissible = 2.*(increment*plane)*plane;
      const Stress &native = source.cohesive_strain;
      receiver.cohesive_strain = before == after ? native :
                                 (before > 0. ? (native / before) * after : Stress());
      receiver.cohesive_strain += after * admissible;
      const auto law = point_law.degradation(receiver.phase);
      if (after > 0.)
        bounds.limit(law,plane,receiver.cohesive_strain);
      return (increment-admissible).norm();
    }
  }

  template <int dim>
  struct CohesiveCurveHistory<dim>::MobileStrainLeg
  {
    // The DG companion holds P_h(A/F) until advection replaces it in
    // place with the resolved increment. The native values stay at source.
    Transport::CellStress resolved;
    NativeField native_remainder;
    ConjugateBounds source_bounds;
  };

  template <int dim>
  typename CohesiveCurveHistory<dim>::MobileStrainLeg
  CohesiveCurveHistory<dim>::project_mobile_strain(const unsigned int               stress_field,
                                                   const History                   &source,
                                                   const LinearAlgebra::BlockVector &fields,
                                                   const double                     time)
  {
    MobileStrainLeg result;
    if constexpr (dim == 2)
      {
        const Stress curve_plane = PrescribedCohesiveCurve::plane(curve_at(time));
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
                  result.source_bounds.include(point_law,phase[q],points[q].cohesive_strain,curve_plane);
                  const double fraction = point_law.degradation(phase[q]).fraction();
                  if (fraction > 0.)
                    points[q].cohesive_strain /= fraction;
                  else
                    AssertThrow(points[q].cohesive_strain == Stress(), ExcMessage("Intact parcel carries recoverable strain."));
                }
              result.resolved.emplace(id, project_tensor(dg,rule,points,&MaxwellState::cohesive_strain));
              auto &data = result.native_remainder[id];
              data.resize(rule.size());
              for (unsigned int q=0; q<rule.size(); ++q)
                {
                  const auto projected = sample_tensor(dg,result.resolved.at(id),rule.point(q));
                  const auto residual = in_plane(points[q].cohesive_strain-projected);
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
  CohesiveCurveHistory<dim>::transported_native_history(const Transport::CellStress      &stress,
                                                        const MobileStrainLeg            &mobile_strain,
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
        const auto &dg = simulator.get_fe().base_element(simulator.introspection().base_elements.compositional_fields[stress_field]);
        const Stress curve_plane = PrescribedCohesiveCurve::plane(curve_at(end_time));
        const auto comm = simulator.get_mpi_communicator();
        auto bounds = mobile_strain.source_bounds;
        bounds.minimum = Utilities::MPI::min(bounds.minimum,comm);
        bounds.maximum = Utilities::MPI::max(bounds.maximum,comm);
        const auto &local_values = mobile_strain.native_remainder;
        const auto departure_values = pull_back_native_history(simulator,*this,quadrature_order,local_values,duration);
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
                  const auto &donor = departure_values.at(id)[q];
                  const auto &local = local_values.at(id)[q];
                  const auto resolved_increment = sample_tensor(dg,mobile_strain.resolved.at(id),rule.point(q));
                  const double discarded = reconstruct_native_strain_and_shear(point_law,
                                                                               source.cells.at(id)[q],
                                                                               resolved_increment,
                                                                               local,
                                                                               donor,
                                                                               curve_plane,
                                                                               bounds,
                                                                               incoming[q]);
                  maximum_discarded = std::max(maximum_discarded,discarded);
                }
            }
        maximum_discarded = Utilities::MPI::max(maximum_discarded,comm);
        simulator.get_pcout() << "   Maximum cohesive transport increment outside the crack shear space: "
                              << maximum_discarded << "." << std::endl;
      }
    return result;
  }

  template <int dim>
  void CohesiveCurveHistory<dim>::begin_attempt()
  {
    require_native_history();
    trial.reset();
    parcel_parent.clear();
  }

  template <int dim>
  Transport::ScalarInflow<dim> CohesiveCurveHistory<dim>::phase_inflow() const
  {
    auto boundary = simulator.get_boundary_composition_manager().stage_time_boundary_composition();
    return [this,boundary=std::move(boundary)](const auto id, const auto &point, const double time)
    {
      return boundary(id,point,phase_field_index,time);
    };
  }

  template <int dim>
  Transport::CellStress
  CohesiveCurveHistory<dim>::advect_tensors(const std::array<unsigned int,3>   &stress_fields,
                                            const Transport::StressInflow     &stress_inflow,
                                            const Transport::ScalarInflow<dim> &phase_boundary,
                                            const double                       start,
                                            const double                       duration,
                                            MobileStrainLeg                   &mobile_strain,
                                            const Transport::CellStress       *projected_stress)
  {
    if constexpr (dim == 2)
      {
        // The boundary callback runs at each face point. Reuse the checked
        // plane within an SSPRK stage, never across transport calls.
        std::optional<double> plane_time;
        Stress plane;
        const Transport::StressInflow strain_inflow = [&](const auto id, const auto &point, const double time, Vector<double> &values)
        {
          const auto phase = phase_boundary(id,point,time);
          if (!phase)
            return false;
          if (!plane_time || *plane_time!=time)
            {
              plane = PrescribedCohesiveCurve::plane(curve_at(time));
              plane_time = time;
            }

          // The inlet prescribes Cartesian A. Include a/C before converting
          // A to the mobile strain A/F required by the DG boundary flux.
          inlet_strain.set_time(time);
          inlet_strain.vector_value(point,values);
          PlaneTensor strain;
          for (unsigned int c=0; c<3; ++c)
            strain.access_raw_entry(c) = values[c];
          mobile_strain.source_bounds.include(point_law,*phase,deviator(strain),plane);
          const double fraction = point_law.degradation(*phase).fraction();
          if (fraction > 0.)
            values /= fraction;
          else
            AssertThrow(values.linfty_norm()==0.,ExcMessage("Incoming intact rock must have zero recoverable cohesive strain."));
          return true;
        };
        // Stress returns in full. The companion changes in place from
        // projected mobile strain to its DG increment on this leg.
        return Transport::advect_stress(simulator,stress_fields,simulator.get_old_solution(),stress_inflow,
                                        start,duration,&mobile_strain.resolved,strain_inflow,projected_stress);
      }
    AssertThrow(false,ExcNotImplemented());
    return {};
  }

  template <int dim>
  void CohesiveCurveHistory<dim>::transport_accepted_to_midpoint(const std::array<unsigned int,3>  &stress_fields,
                                                                 const LinearAlgebra::BlockVector &accepted_fields,
                                                                 const Transport::StressInflow    &inflow,
                                                                 const double                      start,
                                                                 const double                      half_step)
  {
    if constexpr (dim == 2)
      {
        parcel_fields.reinit(accepted_fields);
        parcel_fields = accepted_fields;
        if (stationary)
          {
            const auto data=prescribed_cohesive_curve(simulator)->stationary_band();
            for (const double t :
            {
              start,start+half_step,start+2*half_step
            })
            layout->check_geometry(curve_at(t),data);
            return;
          }
        const auto phase_boundary = phase_inflow();
        Transport::advect_scalar_into(simulator,phase_field_index,phase_boundary,true,accepted_fields,start,half_step,parcel_fields);

        // The accepted DG stress is already available. Only A/F needs
        // projection, retaining its unresolved part at the native points.
        auto mobile_strain = project_mobile_strain(stress_fields[0],accepted,accepted_fields,start);
        const auto stress = advect_tensors(stress_fields,inflow,phase_boundary,start,half_step,mobile_strain);
        parcel_parent = transported_native_history(stress,mobile_strain,stress_fields[0],accepted,accepted_fields,
                                                   parcel_fields,start+half_step,half_step);
      }
  }

  template <int dim>
  void CohesiveCurveHistory<dim>::transport_trial_to_endpoint(const std::array<unsigned int,3>  &stress_fields,
                                                              const LinearAlgebra::BlockVector &stage_fields,
                                                              const Transport::StressInflow    &inflow,
                                                              const double                      midpoint,
                                                              const double                      half_step,
                                                              LinearAlgebra::BlockVector       &endpoint_fields)
  {
    if constexpr (dim == 2)
      {
        Assert(trial,ExcInternalError());
        endpoint_fields.reinit(stage_fields);
        endpoint_fields = stage_fields;
        if (stationary)
          {
            write_stationary_fields(*trial,stress_fields,endpoint_fields);
            return;
          }
        const auto phase_boundary = phase_inflow();
        Transport::advect_phase_with_production(simulator,phase_field_index,phase_boundary,parcel_fields,stage_fields,
                                                midpoint,half_step,endpoint_fields);
        auto mobile_strain = project_mobile_strain(stress_fields[0],*trial,stage_fields,midpoint);

        // Convert the native Maxwell endpoint to DGQ2 before advection.
        // Measure the projection energy change alone at the source points.
        const auto &dg = simulator.get_fe().base_element(simulator.introspection().base_elements.compositional_fields[stress_fields[0]]);
        Transport::CellStress recovered;
        double projection = 0.;
        for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              const auto &rule = native_quadrature(cell->id());
              const auto &points = trial->cells.at(cell->id());
              auto &coefficients = recovered[cell->id()];
              coefficients = project_tensor(dg,rule,points,&MaxwellState::stress);
              for (unsigned int q=0; q<rule.size(); ++q)
                {
                  const auto field = sample_tensor(dg,coefficients,rule.point(q));
                  const auto &native = points[q].stress;
                  projection += cell->measure()*rule.weight(q)*((field-native)*(field+native))/(4.*point_law.G);
                }
            }

        const auto stress = advect_tensors(stress_fields,inflow,phase_boundary,midpoint,half_step,mobile_strain,&recovered);
        const auto arriving = transported_native_history(stress,mobile_strain,stress_fields[0],*trial,stage_fields,
                                                         endpoint_fields,midpoint+half_step,half_step);

        const auto comm = simulator.get_mpi_communicator();
        double bulk = 0., cohesive = 0., fracture = 0., fracture_change = 0.;
        for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              const auto &rule = native_quadrature(cell->id());
              auto &points = trial->cells.at(cell->id());
              for (unsigned int q=0; q<rule.size(); ++q)
                {
                  const auto &point = arriving.at(cell->id())[q];
                  points[q] = point;
                  bulk += cell->measure()*rule.weight(q)*(point.stress*point.stress)/(4.*point_law.G);
                  cohesive += cell->measure()*rule.weight(q)*point_law.cohesive_energy(point.cohesive_strain,point.phase);
                }
            }
        const auto block = simulator.introspection().block_indices.compositional_fields[phase_field_index];
        const auto &energy = simulator.get_parameters().surface_energy_model;
        PhaseField::FractureRows(simulator,phase_field_index).add_energy_and_change(
          [&](const auto i)
        {
          return endpoint_fields.block(block)[i];
        },[&](const auto i)
        {
          return stage_fields.block(block)[i];
        },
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
        MaterialModel::write_fault_stress_fields(simulator,stress_fields,endpoint_fields,
                                                 [&](const auto &cell) -> const auto &
        {
          return stress.at(cell->id());
        });
      }
  }

  template <int dim>
  void CohesiveCurveHistory<dim>::write_stationary_fields(const History &state,
                                                          const std::array<unsigned int,3> &stress_fields,
                                                          LinearAlgebra::BlockVector &fields) const
  {
    if constexpr (dim==2)
      {
        // Conservative DG output. Neither stress nor phase here
        // supplies the next native return at the fitted points.
        const auto &intro=simulator.introspection();
        const auto &fe=simulator.get_fe();
        const auto component=intro.component_indices.compositional_fields[phase_field_index];
        const auto block=intro.block_indices.compositional_fields[phase_field_index];
        const auto begin=fields.get_block_indices().block_start(block);
        LinearAlgebra::Vector phase(intro.index_sets.system_partitioning[block],simulator.get_mpi_communicator());
        std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
        for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              cell->get_dof_indices(ids);
              for (unsigned int j=0; j<ids.size(); ++j)
                if (fe.system_to_component_index(j).first==component)
                  {
                    double value=layout->mean_phase.at(cell->id());
                    if (const auto &growth=state.stationary->growth)
                      value=double(growth->endpoint.phase.at(9*layout->cell_number(cell->vertex(0))+fe.system_to_component_index(j).second));
                    else if (const auto &section=layout->band.section)
                      {
                        // Tensor Bernstein ordering is x-fastest. Publish the
                        // actual normal polynomial, retaining wide traces in
                        // the immutable reference for mechanics and restart.
                        const auto row=layout->samples.at(cell->id()).front().segment;
                        value=double(section->cells.at(row).phase.at(fe.system_to_component_index(j).second/3));
                      }
                    phase[ids[j]-begin]=value;
                  }
            }
        phase.compress(VectorOperation::insert);
        fields.block(block)=phase;
        const auto count=fe.base_element(intro.base_elements.compositional_fields[stress_fields[0]]).n_dofs_per_cell();
        MaterialModel::write_fault_stress_fields(simulator,stress_fields,fields,[&](const auto &cell)
        {
          return std::vector<Stress>(count,state.stationary->cells.at(cell->id()).mean_stress);
        });
      }
  }

  template <int dim>
  void CohesiveCurveHistory<dim>::stage_candidate(History &&candidate, const Balance &ledger)
  {
    trial = std::make_unique<History>(std::move(candidate));
    trial_balance = ledger;
  }

  template <int dim>
  std::vector<double> CohesiveCurveHistory<dim>::checkpoint_parameters() const
  {
    const auto &energy = simulator.get_parameters().surface_energy_model;
    std::vector<double> signature = {energy.fracture_energy, energy.length_scale, simulator.get_parameters().phase_discontinuous_penalty,
                                     prescribed_compression, 0., 0. /* reserved in curve archive v1 */, point_law.G, point_law.eta, point_law.m
                                    };
    const auto parameters = resistance_law->parameters();
    signature.insert(signature.end(), parameters.begin(), parameters.end());
    if (fix_phase)
      signature.push_back(1.);
    return signature;
  }

  template <int dim>
  void CohesiveCurveHistory<dim>::save(std::map<std::string, std::string> &status) const
  {
    if (!has_native_history())
      return;
    if (stationary)
      {
        const auto comm=simulator.get_mpi_communicator();
        const auto bytes=accepted.stationary->save(comm,layout->signature(checkpoint_parameters()),accepted.step,accepted.time,last_balance);
        if (Utilities::MPI::this_mpi_process(comm)==0)
          {
            status["Stationary elastic cuts v1"]=bytes;
            status["Stationary resistance"]=resistance_law->name();
            status["Growing fault crack geometry"]=simulator.get_parameters().surface_energy_model.geometry.name();
          }
        return;
      }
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
          const auto trace = curve_at(accepted.time);
          std::vector<Point<2>> positions;
          for (const auto &label : trace.labels())
            positions.push_back(label.position);
          ar << accepted.step << accepted.time << resistance_law->name() << positions
             << accepted.vertex_rates << accepted.vertex_tractions << accepted.vertex_slip << resistance_law->state();
          ar << all;
        }
        status["Prescribed cohesive curve v1"] = out.str();
        status["Growing fault crack geometry"] = simulator.get_parameters().surface_energy_model.geometry.name();
        if (normal_stress.uses_adiabat())
          {
            std::ostringstream bytes;
            {
              aspect::oarchive archive(bytes);
              archive << pressure_profile;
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
  void CohesiveCurveHistory<dim>::load(const std::map<std::string, std::string> &status)
  {
    const auto cuts=status.find("Stationary elastic cuts v1");
    AssertThrow(stationary==(cuts!=status.end()),ExcMessage("Cohesive integration differs from the saved checkpoint."));
    if (stationary)
      {
        AssertThrow(status.at("Stationary resistance")==resistance_law->name() &&
                    status.at("Growing fault crack geometry")==simulator.get_parameters().surface_energy_model.geometry.name(),
                    ExcMessage("Stationary cut checkpoint law differs."));
        checkpoint_bytes=cuts->second;
        return;
      }
    const auto named = status.find("Prescribed cohesive curve v1");
    AssertThrow(named != status.end(), ExcMessage("A prescribed curve checkpoint must contain its material vertex histories."));
    const auto geometry = status.find("Growing fault crack geometry");
    AssertThrow(geometry != status.end(),
                ExcMessage("Growing fault checkpoint is missing its crack geometry."));
    const std::string saved_law = geometry->second;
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
        archive >> definition;
        AssertThrow(definition == normal_stress.checkpoint_profile(simulator),
                    ExcMessage("Growing fault friction pressure profile differs from the checkpoint."));
      }
    checkpoint_bytes = named->second;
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

  template class CohesiveCurveHistory<2>;
  template class CohesiveCurveHistory<3>;
}
