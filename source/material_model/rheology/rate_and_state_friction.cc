/*
  This file is part of ASPECT, distributed under the GNU General Public
  License version 2 or later. See the file LICENSE for details.
*/

#include <aspect/material_model/rheology/rate_and_state_friction.h>
#include <aspect/material_model/phase_field_fault/input_compatibility.h>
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
        // overflows at a creeping strip, the root and this slope can be finite.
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
          return {compression * law.direct_effect * asinh_z + law.damping * speed,
                  compression * law.direct_effect * ratio,
                  law.direct_effect * asinh_z};
        }
      }

      FaultTraction
      RateAndStateFriction::resistance(const double speed,
                                       const double age,
                                       const double compression) const
      {
        AssertThrow(speed > 0. && age > 0. && compression > 0., ExcMessage("Regularized mature friction requires positive speed, age and compression."));
        const auto result = evaluate_fixed_age(*this, speed, std::log(speed) - std::log(2.*reference_speed), age, compression);
        return {result.traction, result.friction_log_slope / speed + damping, result.compression_derivative};
      }

      double
      RateAndStateFriction::advance_age(const double speed, const double age, const double dt) const
      {
        AssertThrow(speed >= 0. && age > 0. && dt >= 0., ExcMessage("Invalid aging inputs."));
        const double x = speed * dt / slip_distance;
        return age * std::exp(-x) + dt * (x == 0. ? 1. : -std::expm1(-x) / x);
      }

      SectionRoot RateAndStateFriction::solve_strip(const double free_rate,
                                                    const double mobility,
                                                    const double age,
                                                    const double h,
                                                    const double pressure) const
      {
        const double Dc = slip_distance, a = direct_effect, b = evolution_effect;
        AssertThrow(pressure > 0. && h > 0. && age > 0. && mobility >= 0. && damping >= pressure * h * b / Dc,
                    ExcMessage("Growing fault requires a monotone regularized section resistance at this duration."));
        const double scale = 2.*reference_speed * std::exp(-(reference_coefficient + b * std::log((age + h) * reference_speed / Dc)) / a);
        AssertThrow(scale > 0. && std::isfinite(scale), ExcMessage("Section creep scale exceeds floating-point range."));
        if (free_rate == 0.)
          {
            const long double compliance = scale / (static_cast<long double>(pressure) * a + damping * scale);
            const long double condensed = 1.L / (mobility + compliance);
            AssertThrow(condensed <= std::numeric_limits<double>::max(), ExcMessage("Locked section tangent exceeds floating-point range."));
            return {0., 0., static_cast<double>(condensed)};
          }
        const double target = std::abs(free_rate), sign = std::copysign(1., free_rate);
        long double lo = 0., hi = std::asinh(static_cast<long double>(target) / scale), y = .5L * hi;
        for (unsigned int iteration = 0; iteration < 100; ++iteration)
          {
            const double speed = mobility == 0. ? target : double(scale * std::sinh(y));
            AssertThrow(speed > 0., ExcMessage("Section rate is below floating-point resolution."));
            const double theta = advance_age(speed, age, h);
            const double x = speed * h / Dc;
            const double kernel = x < 1e-3 ? -.5 + x * (1. / 3. + x * (-.125 + x * (1. / 30. + x * (-1. / 144. + x / 840.))))
                                  : (std::expm1(-x) + x * std::exp(-x)) / (x * x);
            const double age_derivative = h / Dc * (h * kernel - age * std::exp(-x));
            long double traction, condensed, step_scale;
            // At extreme creep speed df/dV may exceed DBL_MAX. V df/dV is
            // finite. Form both the Newton step and its Schur coefficient there.
            if (static_cast<long double>(speed)*std::numeric_limits<double>::max() <= pressure * a * 2.)
              {
                const long double v = speed;
                const auto r = evaluate_fixed_age(*this, v, std::log(v / (2.L * reference_speed)), theta, pressure);
                traction = r.traction;
                // At fixed accepted age the stage age still varies with |V|.
                // Its chain-rule contribution is f_logV * b/(a theta) * dtheta/d|V|.
                const long double log_slope = r.friction_log_slope
                                              * (1.L + v * b * age_derivative / (a * theta)) + v * damping;
                const long double denominator = v + mobility * log_slope;
                condensed = log_slope / denominator;
                step_scale = denominator * scale / v;
              }
            else
              {
                const auto r = resistance(speed, theta, pressure);
                traction = r.traction;
                const double slope = r.speed_derivative + (r.speed_derivative - damping) * speed * b / (a * theta) * age_derivative;
                if (mobility > 1. && slope > std::numeric_limits<double>::max() / mobility)
                  {
                    condensed = 1.L / (mobility + 1.L / slope);
                    step_scale = (1.L + static_cast<long double>(mobility) * slope) * scale;
                  }
                else
                  {
                    condensed = slope / (1. + mobility * slope);
                    step_scale = (1. + mobility * slope) * scale;
                  }
              }
            const long double residual = static_cast<long double>(speed) + mobility * traction - target;
            if (std::abs(residual) <= 32.*std::numeric_limits<double>::epsilon()*target)
              {
                AssertThrow(std::abs(condensed) <= std::numeric_limits<double>::max(), ExcMessage("Section tangent exceeds floating-point range."));
                return {sign * speed, static_cast<double>(sign * traction), static_cast<double>(condensed)};
              }
            if (residual > 0.)
              hi = y;
            else lo = y;
            const long double trial = y - residual / (step_scale * std::cosh(y));
            y = trial > lo && trial < hi ? trial : .5L * (lo + hi);
          }
        AssertThrow(false, ExcMessage("Signed section RSF root failed its roundoff certificate."));
        return {};
      }

      SectionRoot RateStateHistory::solve_strip(const unsigned int i,
                                                const double       free,
                                                const double       mobility,
                                                const double       h,
                                                const double       pressure) const
      {
        return law.solve_strip(free, mobility, ages[i], h, pressure);
      }

      void RateStateHistory::validate_midpoint() const
      {
        AssertThrow(law.damping > 0. || law.evolution_effect == 0.,
                    ExcMessage("The growing fault monotonicity bound requires positive damping for nonzero state evolution."));
      }

      bool RateStateHistory::admits_duration(const double h, const double pressure) const
      {
        return law.damping >= pressure * h * law.evolution_effect / law.slip_distance;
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
        return law.resistance(speed, (1. - xi) * ages[i] + xi * ages[i + 1], pressure);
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
  namespace
  {
    void declare_rsf(ParameterHandler &prm, const FaultResistance::Route route)
    {
      const bool growing = route == FaultResistance::Route::growing;
      FaultInputCompatibility::declare_entry(prm, "Initial age", growing ? "10" : "1", Patterns::Double(0.),
                                     "Initial state age in seconds.");
      FaultInputCompatibility::declare_entry(prm, "Reference friction coefficient", "0.6", Patterns::Double(),
                                     "Dimensionless reference coefficient.");
      FaultInputCompatibility::declare_entry(prm, "Direct effect", growing ? "0.015" : "0.01", Patterns::Double(0.),
                                     "Dimensionless direct effect.");
      FaultInputCompatibility::declare_entry(prm, "Evolution effect", growing ? "0.02" : "0.015", Patterns::Double(0.),
                                     "Dimensionless evolution effect.");
      FaultInputCompatibility::declare_entry(prm, "Reference speed", growing ? "0.001" : "1e-6", Patterns::Double(0.),
                                     "Reference slip speed in m/s.");
      FaultInputCompatibility::declare_entry(prm, "Slip distance", "0.01", Patterns::Double(0.),
                                     "Characteristic slip distance in m.");
      FaultInputCompatibility::declare_entry(prm, "Radiation damping", growing ? "1000" : "0", Patterns::Double(0.),
                                     "Radiation impedance in Pa s/m.");
    }

    std::unique_ptr<FaultResistance> read_rsf(const ParameterHandler &prm, const FaultResistance::Route route)
    {
      const RateAndStateFriction law = {prm.get_double("Reference friction coefficient"), prm.get_double("Direct effect"),
                                        prm.get_double("Evolution effect"), prm.get_double("Reference speed"),
                                        prm.get_double("Slip distance"), prm.get_double("Radiation damping")
                                       };
      AssertThrow(route == FaultResistance::Route::growing || law.reference_coefficient >= 0.,
                  ExcMessage("Mature RSF requires a nonnegative reference friction coefficient."));
      return std::make_unique<RateStateHistory>(law, prm.get_double("Initial age"));
    }
    const auto registered_rsf = (FaultResistance::register_law("rate and state", declare_rsf, read_rsf), true);
  }
}
