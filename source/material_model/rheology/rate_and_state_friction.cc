/*
  This file is part of ASPECT, distributed under the GNU General Public
  License version 2 or later. See the file LICENSE for details.
*/

#include <aspect/material_model/rheology/curve_rate_state.h>
#include <deal.II/base/quadrature_lib.h>
#include <aspect/global.h>
#include <deal.II/base/parameter_handler.h>

namespace aspect
{
  namespace MaterialModel
  {
    namespace Rheology
    {
      namespace
      {
        // For positive speed, z = V exp[(f0 + b log(theta V0 / Dc))/a] / (2 V0).
        // Keep the friction-only slope with respect to log(V): even when df/dV
        // overflows at very low speed, the traction and this slope can be finite.
        template <typename Number>
        struct FixedAgeResponse
        {
          Number traction;                // Pa, including radiation damping
          Number friction_log_slope;      // Pa, excluding radiation damping
          Number compression_derivative;  // Pa/Pa
        };

        template <typename Number>
        FixedAgeResponse<Number>
        evaluate_fixed_age(const RateAndStateFriction &law,
                           const Number                speed,
                           const Number                log_scaled_speed,
                           const double                age,
                           const double                compression)
        {
          const Number log_z = log_scaled_speed +
                               (law.reference_coefficient + law.evolution_effect * std::log(age * law.reference_speed / law.slip_distance))
                               / static_cast<Number>(law.direct_effect);
          const Number small = std::exp(-std::abs(log_z));
          const Number norm = std::hypot(Number(1), small);
          const Number asinh_z = log_z > 0 ? log_z + std::log1p(norm) : std::asinh(small);
          const Number ratio = (log_z > 0 ? Number(1) : small) / norm;
          return {compression *law.direct_effect *asinh_z + law.damping * speed,
                  compression *law.direct_effect * ratio,
                  law.direct_effect * asinh_z
                 };
        }

        double aging_derivative(const double speed, const double age, const double h, const double Dc)
        {
          const double x = speed * h / Dc;
          const double kernel = x < 1e-3 ? -.5 + x * (1. / 3. + x * (-.125 + x * (1. / 30. + x * (-1. / 144. + x / 840.))))
                                : (std::expm1(-x) + x * std::exp(-x)) / (x * x);
          return h / Dc * (h * kernel - age * std::exp(-x));
        }
      }

      FaultTraction
      RateAndStateFriction::resistance(const double speed,
                                       const double age,
                                       const double compression,
                                       double      *age_derivative) const
      {
        AssertThrow(speed > 0. && age > 0. && compression > 0., ExcMessage("Regularized mature friction requires positive speed, age and compression."));
        const auto result = evaluate_fixed_age(*this, speed, std::log(speed) - std::log(2.*reference_speed), age, compression);
        if (age_derivative != nullptr)
          *age_derivative = result.friction_log_slope * (evolution_effect/direct_effect) / age;
        return {result.traction, result.friction_log_slope / speed + damping, result.compression_derivative};
      }

      FaultTraction RateAndStateFriction::signed_response(const double rate, const double age, const double h, const double pressure) const
      {
        const double w=std::abs(rate);
        const double theta=advance_age(w,age,h);
        if (w==0.)
          {
            const double log_k=(reference_coefficient+evolution_effect*std::log(theta*reference_speed/slip_distance))/direct_effect
                               -std::log(2.*reference_speed);
            return {0.,pressure *direct_effect *std::exp(log_k)+damping,0.};
          }
        const auto result=evaluate_fixed_age(*this,static_cast<long double>(w),
                                             std::log(static_cast<long double>(w)/(2.L*reference_speed)),theta,pressure);
        const auto slope=damping+result.friction_log_slope*(1.L/w+
                                                            evolution_effect/(direct_effect*theta)*aging_derivative(w,age,h,slip_distance));
        return {static_cast<double>(std::copysign(result.traction,rate)),static_cast<double>(slope),
                static_cast<double>(std::copysign(result.compression_derivative,rate))
               };
      }

      double
      RateAndStateFriction::advance_age(const double speed, const double age, const double dt) const
      {
        AssertThrow(speed >= 0. && age > 0. && dt >= 0., ExcMessage("Invalid aging inputs."));
        const double x = speed * dt / slip_distance;
        return age * std::exp(-x) + dt * (x == 0. ? 1. : -std::expm1(-x) / x);
      }

      std::vector<double> RateStateHistory::parameters() const
      {
        return {law.reference_coefficient, law.direct_effect, law.evolution_effect, law.reference_speed, law.slip_distance, law.damping};
      }

      RateStateHistory::RateStateHistory(const RateAndStateFriction &parameters,
                                         const double               age,
                                         std::vector<double>        supplied)
        : law(parameters), initial_age(age), ages(std::move(supplied))
      {
        AssertThrow(initial_age > 0. && law.direct_effect > 0. && law.reference_speed > 0. && law.slip_distance > 0.,
                    ExcMessage("RSF requires positive material, time and speed scales."));
      }

      void RateStateHistory::initialize(const unsigned int count)
      {
        if (ages.empty())
          ages.assign(count, initial_age);
        AssertThrow(ages.size() == count && std::all_of(ages.begin(), ages.end(), [](double v)
        {
          return v > 0.;
        }),
        ExcMessage("Expected one positive RSF age per material identity."));
      }

      FaultTraction RateStateHistory::at_speed(const unsigned int i,
                                               const double       xi,
                                               const double       speed,
                                               const double       pressure) const
      {
        return at_midpoint({i,xi},speed, {},0.,pressure);
      }

      double RateStateHistory::sample_age(const FaultSegmentCoordinate &point,
                                          const std::array<double,2>   &vertex_ages,
                                          std::array<double,2>         &derivatives) const
      {
        derivatives = point.shape_values();
        return point.interpolate(vertex_ages[0],vertex_ages[1]);
      }

      FaultTraction RateStateHistory::at_midpoint(const FaultSegmentCoordinate &point,
                                                  const double                  speed,
                                                  const std::array<double,2>   &vertex_rates,
                                                  const double                  h,
                                                  const double                  pressure) const
      {
        const auto j = point.first_vertex;
        const auto friction = coefficients_at(point);
        std::array<double,2> stage_ages = {{ages[j],ages[j+1]}}, weights;
        if (h > 0.)
          for (unsigned int k=0; k<2; ++k)
            stage_ages[k] = law.advance_age(vertex_rates[k],ages[j+k],h);
        const double age = sample_age(point,stage_ages,weights);
        double age_slope;
        auto response = friction.resistance(speed,age,pressure,&age_slope);
        if (h > 0.)
          for (unsigned int k=0; k<2; ++k)
            response.vertex_age_derivatives[k] = age_slope * weights[k] *
                                                 aging_derivative(vertex_rates[k],ages[j+k],h,law.slip_distance);
        return response;
      }

      double RateStateHistory::predict_age(const double rate, const double age, const double dt) const
      {
        return law.advance_age(std::abs(rate), age, dt);
      }

      double RateStateHistory::state_time_limit(const double rate, const double age, const double log_budget) const
      {
        AssertThrow(std::isfinite(age) && age > 0. && std::isfinite(rate) && log_budget > 0.,
                    ExcMessage("Invalid parent or logarithmic RSF budget."));
        if (rate == 0.)
          return age * std::expm1(log_budget);

        // Invert the exact aging solution used by advance_age:
        // (theta(t)-theta0)/theta0 = (theta_ss/theta0-1)*(1-exp(-t/theta_ss)).
        // A target beyond the steady state is never reached.
        const long double steady = static_cast<long double>(law.slip_distance)/std::abs(rate);
        const long double relative_change = steady/age-1.L;
        if (relative_change == 0.)
          return std::numeric_limits<double>::infinity();
        const long double fraction = std::expm1(std::copysign(static_cast<long double>(log_budget),relative_change))/relative_change;
        return fraction >= 1.L ? std::numeric_limits<double>::infinity() : -steady*std::log1p(-fraction);
      }

      void RateStateHistory::accept_rate(const unsigned int i, const double rate, const double dt)
      {
        ages[i] = predict_age(rate, ages[i], dt);
      }

      void RateStateHistory::restore_state(std::vector<double> values)
      {
        AssertThrow(values.size() == ages.size() && std::all_of(values.begin(), values.end(), [](double v)
        {
          return v > 0.;
        }),
        ExcMessage("Invalid RSF age history in checkpoint."));
        ages = std::move(values);
      }
    }
  }
}

namespace aspect::MaterialModel::Rheology
{
  CurveRateState::CurveRateState(const RateAndStateFriction &parameters, const double age, std::vector<double> vertex_ages)
    : RateStateHistory(parameters,age), initial_vertex_ages(std::move(vertex_ages))
  {}

  void CurveRateState::initialize(const unsigned int n_vertices)
  {
    AssertThrow(initial_vertex_ages.empty() || initial_vertex_ages.size()==n_vertices,
                ExcMessage("Supply one initial curve age per material vertex."));
    const QGauss<1> line(8);
    rule.clear();
    std::vector<double> ages;
    for (unsigned int i=0; i+1<n_vertices; ++i)
      for (unsigned int panel=0; panel<4; ++panel)
        for (unsigned int q=0; q<line.size(); ++q)
          {
            rule.push_back({{i,(panel+line.point(q)[0])/4.},line.weight(q)/4.});
            if (!initial_vertex_ages.empty())
              ages.push_back(rule.back().interpolate(initial_vertex_ages));
          }
    set_initial_ages(std::move(ages));
    RateStateHistory::initialize(rule.size());
  }

  std::vector<double> CurveRateState::station_rates(const std::vector<double> &vertices) const
  {
    std::vector<double> rates;
    rates.reserve(rule.size());
    for (const auto &station : rule)
      rates.push_back(station.interpolate(vertices));
    return rates;
  }

  FaultTraction CurveRateState::response(const double rate, const double age, const double h, const double pressure) const
  {
    return coefficients().signed_response(rate,age,h,pressure);
  }

  void CurveRateState::integrate(const MaterialFaultTrace<2> &curve,
                                 const Vector<double> &velocity,
                                 const double h,
                                 const double pressure,
                                 Vector<double> &force,
                                 FullMatrix<double> &slope) const
  {
    force.reinit(velocity.size());
    slope.reinit(velocity.size(),velocity.size());
    for (unsigned int q=0; q<rule.size(); ++q)
      {
        const auto &station=rule[q];
        const auto i=station.first_vertex;
        const auto result=response(station.interpolate(velocity),ages_in_seconds()[q],h,pressure);
        const double ds=curve.segment(i).length*station.weight;
        const auto N=station.shape_values();
        for (unsigned int a=0; a<2; ++a)
          {
            force[i+a]+=ds*N[a]*result.traction;
            for (unsigned int b=0; b<2; ++b)
              slope(i+a,i+b)+=ds*N[a]*result.speed_derivative*N[b];
          }
      }
  }

  std::pair<RateAndStateFriction, double>
  read_rate_state_parameters(const ParameterHandler &prm, const FaultResistance::Route route)
  {
    const bool growing = route == FaultResistance::Route::growing;
    const auto coefficient = [&](const char *name, const double trace_default, const double curve_default)
    {
      return prm.get(name).empty() ? (growing ? curve_default : trace_default) : prm.get_double(name);
    };
    const RateAndStateFriction law = {prm.get_double("Reference friction coefficient"), coefficient("Direct effect", .01, .015),
                                      coefficient("Evolution effect", .015, .02), coefficient("Reference speed", 1e-6, .001),
                                      prm.get_double("Slip distance"), coefficient("Radiation damping", 0., 1000.)};
    const double age = coefficient("Initial age", 1., 10.);
    AssertThrow(route == FaultResistance::Route::growing || law.reference_coefficient >= 0.,
                ExcMessage("Mature RSF requires a nonnegative reference friction coefficient."));
    return {law, age};
  }

  namespace
  {
    void declare_rsf(ParameterHandler &prm)
    {
      prm.declare_entry("Initial age", "", Patterns::List(Patterns::Double(0.), 0, 1),
                        "Initial state age in seconds. Omitted values are 1 on a prescribed trace and 10 on coupled phase mechanics.");
      prm.declare_entry("Reference friction coefficient", "0.6", Patterns::Double(),
                        "Dimensionless reference coefficient.");
      prm.declare_entry("Direct effect", "", Patterns::List(Patterns::Double(0.), 0, 1),
                        "Dimensionless direct effect. Omitted values are 0.01 on a prescribed trace and 0.015 on coupled phase mechanics.");
      prm.declare_entry("Evolution effect", "", Patterns::List(Patterns::Double(0.), 0, 1),
                        "Dimensionless evolution effect. Omitted values are 0.015 on a prescribed trace and 0.02 on coupled phase mechanics.");
      prm.declare_entry("Reference speed", "", Patterns::List(Patterns::Double(0.), 0, 1),
                        "Reference slip speed in m/s. Omitted values are 1e-6 on a prescribed trace and 0.001 on coupled phase mechanics.");
      prm.declare_entry("Slip distance", "0.01", Patterns::Double(0.),
                        "Characteristic slip distance in m.");
      prm.declare_entry("Radiation damping", "", Patterns::List(Patterns::Double(0.), 0, 1),
                        "Radiation impedance in Pa s/m. Omitted values are 0 on a prescribed trace and 1000 on coupled phase mechanics.");
    }

    std::unique_ptr<FaultResistance> read_rsf(const ParameterHandler &prm, const FaultResistance::Route route)
    {
      const auto [law, age] = read_rate_state_parameters(prm, route);
      AssertThrow(route == FaultResistance::Route::mature, ExcMessage("Select signed curve rate and state for cohesive curve mechanics."));
      return std::make_unique<RateStateHistory>(law, age);
    }
    void declare_curve_rsf(ParameterHandler &prm)
    {
      prm.declare_entry("Initial curve vertex ages", "", Patterns::List(Patterns::Double(0.)),
                        "Initial ages in seconds at ordered prescribed-curve vertices. "
                        "Q1 interpolation initializes the material integration stations once.");
    }

    std::unique_ptr<FaultResistance> read_curve_rsf(const ParameterHandler &prm, const FaultResistance::Route route)
    {
      AssertThrow(route==FaultResistance::Route::growing, ExcMessage("Signed curve RSF requires coupled cohesive mechanics."));
      const auto [law,age]=read_rate_state_parameters(prm,route);
      AssertThrow(law.direct_effect>law.evolution_effect,ExcMessage("Signed curve RSF requires rate strengthening."));
      auto seeds=Utilities::string_to_double(Utilities::split_string_list(prm.get("Initial curve vertex ages")));
      AssertThrow(std::all_of(seeds.begin(),seeds.end(),[](const double x)
      {
        return x>0. && std::isfinite(x);
      }),
      ExcMessage("Initial curve vertex ages must be finite and positive."));
      return std::make_unique<CurveRateState>(law,age,std::move(seeds));
    }
    const auto registered_curve=(FaultResistance::register_law("signed curve rate and state",declare_curve_rsf,read_curve_rsf),true);
    const auto registered_rsf = (FaultResistance::register_law("rate and state", declare_rsf, read_rsf), true);
  }
}
