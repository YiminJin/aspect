/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/material_model/phase_field_fault/growth_criterion.h>
#include <aspect/material_model/rheology/fault_maxwell.h>

namespace aspect::GrowingFault
{
  namespace
  {
    // Verify the tip against the accepted DG field before installing any
    // formed plane. A taper may vanish at the tip: inspect the incoming
    // centreline over half a strip width, capped at one phase length. The
    // strip width is at most the smallest Cartesian cell altitude.
    void check_initial_seed_tip(const SimulatorAccess<2> &sim,
                                const Point<2>           &tip,
                                const Tensor<1, 2>       &tangent,
                                const double             reach,
                                const unsigned int       field)
    {
      const auto &fe = sim.get_fe();
      const auto phase = sim.introspection().extractors.compositional_fields[field];
      const QGauss<1> line(3); // Q2 restricted to an oblique line is at most quartic.
      bool tip_in_mesh = false;
      double phase_in_band = 0.;
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            // Work in unit coordinates: a face tolerance is measured in
            // roundoff multiples of the corresponding physical cell width.
            const auto &lo = cell->vertex(0);
            const auto &hi = cell->vertex(3);
            constexpr double face_tolerance = 64.*std::numeric_limits<double>::epsilon();
            double first = 0., last = reach;
            Point<2> unit_tip;
            Tensor<1, 2> direction;
            for (unsigned int d = 0; d < 2; ++d)
              {
                unit_tip[d] = (tip[d] - lo[d]) / (hi[d] - lo[d]);
                direction[d] = -tangent[d] / (hi[d] - lo[d]);
                if (direction[d] == 0.)
                  {
                    if (unit_tip[d] < -face_tolerance || unit_tip[d] > 1. + face_tolerance)
                      last = 0.;
                  }
                else
                  {
                    const double a = -unit_tip[d] / direction[d];
                    const double b = (1. - unit_tip[d]) / direction[d];
                    first = std::max(first, std::min(a, b));
                    last = std::min(last, std::max(a, b));
                  }
              }
            tip_in_mesh |= GeometryInfo<2>::is_inside_unit_cell(unit_tip, face_tolerance);
            if (last <= first)
              continue;
            std::vector<Point<2>> points;
            for (const auto &q : line.get_points())
              points.push_back(GeometryInfo<2>::project_to_unit_cell(unit_tip + (first + (last - first)*q[0])*direction));
            FEValues<2> values(sim.get_mapping(), fe, Quadrature<2>(points), update_values);
            values.reinit(cell);
            std::vector<double> trace(points.size());
            values[phase].get_function_values(sim.get_old_solution(), trace);
            // A DG face can have two traces. Positive support on either
            // incident cell suffices; no averaging across MPI owners.
            double integral = 0.;
            for (unsigned int q = 0; q < trace.size(); ++q)
              integral += line.weight(q) * trace[q];
            phase_in_band = std::max(phase_in_band, integral * ((last - first) / reach));
          }
      const auto comm = sim.get_mpi_communicator();
      AssertThrow(Utilities::MPI::max(static_cast<unsigned int>(tip_in_mesh), comm),
                  ExcMessage("Forward seed tip lies outside the mesh."));
      AssertThrow(Utilities::MPI::max(phase_in_band, comm) > 64.*std::numeric_limits<double>::epsilon(),
                  ExcMessage("No local phase support immediately behind the forward seed tip."));
    }
  }

  void FaultStageSystem::freeze_direction_neighborhood()
  {
    if (prescribed_cohesive_curve(sim)) return;
    const auto &geometry = material.sections();
    const double ell = sim.get_parameters().surface_energy_model.length_scale;
    const auto &seed = material.seed_tip();
    const double tip_xi = geometry.coordinate(seed);
    std::vector<double> stations;
    for (unsigned int k = 0; k < formed.size(); ++k)
      stations.push_back(.5 * (geometry.edges[k] + geometry.edges[k + 1]));
    const auto station = [&](const double xi)->unsigned int
    {return std::lower_bound(stations.begin(), stations.end(), xi) - stations.begin();};
    const unsigned int anchor = station(material.incoming_seed_coordinate());
    if (material.history().step == 0)
      {
        check_initial_seed_tip(sim,
                               seed,
                               geometry.tangent,
                               std::min(ell, 0.5 * geometry.width(0)),
                               field);
        std::vector<unsigned int> positive(formed.size());
        for (const auto &[id, cell] : cells)
          for (const auto &p : cell.points)
            if (p.incoming_phase > 0.) positive[p.strip.value()] = 1;
        Utilities::MPI::max(positive, comm, positive);
        AssertThrow(anchor < stations.size() && stations[anchor] <= tip_xi && positive[anchor], ExcMessage("The forward tip needs contiguous positive seed support one phase length behind the anchor."));
        unsigned int first = anchor, last = anchor + 1;
        while (first > 0 && positive[first - 1])
          --first;
        while (last < stations.size() && stations[last] <= tip_xi && positive[last])
          ++last;
        std::fill(formed.begin() + first, formed.begin() + last, 1u);
      }

    if (material.phase_is_fixed())
      {
        AssertThrow(std::all_of(formed.begin(), formed.end(), [](const unsigned int value)
        {
          return value != 0;
        }),
        ExcMessage("A fixed cohesive phase requires an established plane on every strip."));
        return;
      }

    const Point<2> center = material.history().step ?
                            material.phase_supported_tip(angles, formed, material.incoming_phase_field()) : seed;
    // Freeze both eligibility and the compact kernel from this accepted graph.
    const double radius = direction_search_radius(ell);
    for (auto &[id, cell] : cells)
      for (auto &p : cell.points)
        {
          const double factor = std::max(0., 1. - p.position.distance_square(center) / (radius * radius));
          p.kernel = factor * factor;
          if (factor > 0. && !formed[p.strip.value()])
            eligible[p.strip.value()] = 1;
        }
    Utilities::MPI::max(eligible, comm, eligible);
  }

  OnsetScore FaultStageSystem::score_plane(const unsigned int k,
                                         const double       *moments,
                                         const double       *centered_moments,
                                         const double       angle) const
  {
    const auto resistance = [&](const double free, const double mobility)
    {
      return solve_strip(k, free, mobility);
    };
    return candidate_onset(moments, centered_moments, resistance, G * B * h * material.sections().length(k, angle), angle);
  }

  bool FaultStageSystem::select_prospective_planes(const StageVector &stage_fields)
  {
    if (std::none_of(eligible.begin(), eligible.end(), [](unsigned int a)
    {
      return a != 0;
    })) return false;
    const auto &geometry = material.sections();
    // First three moments use the entire strip. Only the last six apply the
    // compact physical-area kernel to the squared candidate traction.
    Values moments(9 * angles.size()), centered(3 * angles.size());
    struct WeightedStress
    {
      unsigned int k;
      double weight, u, v;
    };
    std::vector<WeightedStress> samples;
    unsigned int incompatible_history = 0;
    const MaterialModel::Rheology::FaultMaxwellStress maxwell {G};
    const auto &t = geometry.tangent;
    const double cos2 = t[0] * t[0] - t[1] * t[1], sin2 = 2.*t[0] * t[1];
    evaluate_owned_cells([&](const CellId &id, const Cell &cell)
    {
        // Gather the stage coefficients once in the cell's independent shape
        // order. All native predictors then use the same dense contraction as
        // the small-system reference, including on a partition boundary.
        Values coefficients(cell.indices.size());
        for (unsigned int j = 0; j < coefficients.size(); ++j)
          coefficients[j] = stage_fields[cell.indices[j]];
        for (unsigned int q = 0; q < cell.points.size(); ++q)
          {
            const auto &p = cell.points[q];
            const auto k = p.strip.value();
            if (!eligible[k])
              continue;
            const auto &old = material.transported_parent(id)[q];
            incompatible_history |= old.cohesive_strain.norm() != 0. || old.absolute_shear != 0.;
            Stress increment;
            double stage_phase = p.incoming_phase;
            for (unsigned int j = 0; j < cell.indices.size(); ++j)
              {
                increment += coefficients[j] * p.shapes[j].strain;
                if (cell.indices[j] >= phase_begin)
                  stage_phase += (coefficients[j] - lower[cell.indices[j]]) * p.shapes[j].phase;
              }
            const Stress predictor = B * maxwell.trial_stress(old.stress, increment);
            const double u0 = .5 * (predictor[1][1] - predictor[0][0]), v0 = predictor[0][1];
            const double u = cos2 * u0 - sin2 * v0, v = sin2 * u0 + cos2 * v0;
            const auto local = onset_moments(p.area, p.kernel, material.maxwell().degradation(stage_phase), u, v);
            const double disk_weight = local[8];
            for (unsigned int j = 0; j < 9; ++j)
              moments[9 * k + j] += local[j];
            if (disk_weight > 0.)
              samples.push_back({k, disk_weight, u, v});
          }
    });
    AssertThrow(!Utilities::MPI::max(incompatible_history, comm),
                ExcMessage("Turning a plane carrying recoverable strain is unsupported."));
    Utilities::MPI::sum(moments, comm, moments);
    // Center before squaring when the creep resistance nearly cancels the
    // predictor. The second pass uses the same global weighted means on every rank.
    for (const auto &p : samples)
      {
        const auto *m = &moments[9 * p.k];
        const double du = p.u - m[6] / m[8], dv = p.v - m[7] / m[8];
        centered[3 * p.k] += p.weight * du * du;
        centered[3 * p.k + 1] += p.weight * du * dv;
        centered[3 * p.k + 2] += p.weight * dv * dv;
      }
    Utilities::MPI::sum(centered, comm, centered);
    bool changed = false;
    for (unsigned int k = 0; k < angles.size(); ++k)
      if (eligible[k])
        {
          const auto *m = &moments[9 * k];
          if (m[8] == 0. || (m[3] + m[4] == 0. && m[0] == 0. && m[1] == 0.))
            continue;
          const auto score = [&](const double angle)
          {
            return score_plane(k, m, &centered[3 * k], angle).score;
          };
          const double limit = maximum_turn_angle, spacing = 2.*limit / 128.;
          unsigned int best_grid_index = 0;
          double maximum = -1.;
          for (unsigned int j = 0; j <= 128; ++j)
            {
              const double value = score(-limit + j * spacing);
              if (value > maximum)
                {
                  maximum = value;
                  best_grid_index = j;
                }
            }
          AssertThrow(best_grid_index > 0 && best_grid_index < 128, ExcMessage("The preferred plane reaches the boundary of the forward sector."));
          double lower_angle = -limit + (best_grid_index - 1) * spacing, upper_angle = -limit + (best_grid_index + 1) * spacing;
          const double ratio = (std::sqrt(5.) - 1.) / 2.;
          double left = upper_angle - ratio * (upper_angle - lower_angle);
          double right = lower_angle + ratio * (upper_angle - lower_angle);
          double left_score = score(left);
          double right_score = score(right);
          // Retain the original scan and golden-section tie choices: the
          // winning angle becomes a material history variable at formation.
          while (upper_angle - lower_angle > 1.e-9)
            {
              if (left_score < right_score)
                {
                  lower_angle = left;
                  left = right;
                  left_score = right_score;
                  right = lower_angle + ratio * (upper_angle - lower_angle);
                  right_score = score(right);
                }
              else
                {
                  upper_angle = right;
                  right = left;
                  right_score = left_score;
                  left = upper_angle - ratio * (upper_angle - lower_angle);
                  left_score = score(left);
                }
            }
          const double selected = .5 * (lower_angle + upper_angle);
          if (score(selected) - score(angles[k]) > 128.*std::numeric_limits<double>::epsilon() * (m[3] + m[4])
              && std::abs(selected - angles[k]) > 1.e-7)
            {
              angles[k] = selected;
              changed = true;
            }
        }
    return changed;
  }
}
