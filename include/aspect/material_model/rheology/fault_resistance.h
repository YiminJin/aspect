/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_material_model_rheology_fault_resistance_h
#define _aspect_material_model_rheology_fault_resistance_h

#include <aspect/global.h>
#include <aspect/reconstructed_fault/segment_coordinate.h>
#include <optional>
#include <deal.II/base/parameter_handler.h>

namespace aspect::MaterialModel::Rheology
{
  /** Traction in Pa and its local rate slope in Pa s/m. */
  struct FaultTraction
  {
    double traction, speed_derivative;
    /** Partial derivative of traction with respect to compression (Pa/Pa),
     * at fixed speed and stage age. Needed by resolved-pressure Newton. */
    double compression_derivative = std::numeric_limits<double>::quiet_NaN();
    /** Additional mature traction derivatives (Pa s/m) through the ages of
     * the two segment vertices, at fixed interpolated speed and compression.
     * The signed station response includes aging in speed_derivative directly. */
    std::array<double,2> vertex_age_derivatives = {};
  };

  /** Dimensionless direct and evolution effects and slip distance (m) used to
   * resolve slip at a rate-weakening or neutral material identity. */
  struct SlipResolutionParameters
  {
    double direct_effect, evolution_effect, slip_distance;
  };

  /** Material-owned surface law. Index i follows the material, independent of
   * mesh ownership. Evaluations are local and read only throughout an attempt.
   * The default law history is empty. Only acceptance advances physical state. */
  class FaultResistance
  {
    public:
      virtual ~FaultResistance() = default;
      enum class Route
      {
        mature, growing, stationary_cuts
      };
      using Declare = void (*)(ParameterHandler &);
      using Create = std::unique_ptr<FaultResistance> (*)(const ParameterHandler &, Route);

      /** Register a surface law once for both the positive-speed and signed
       * contracts. Parameters are relative to the active material subsection. */
      static void register_law(const std::string &name, Declare declare, Create create);
      static void declare_parameters(ParameterHandler &prm);
      static std::unique_ptr<FaultResistance> create(const ParameterHandler &prm, Route route);
      /** Optional initial ages in seconds, ordered by material identity. */
      virtual void set_initial_ages(std::vector<double> ages)
      {
        AssertThrow(ages.empty(),ExcMessage("The selected fault resistance law does not accept initial ages."));
      }
      virtual const std::vector<double> &ages_in_seconds() const
      {
        static const std::vector<double> empty;
        return empty;
      }
      /** Stable checkpoint identifier of the law. */
      virtual std::string name() const = 0;
      /** Evaluate at the accepted state and Q1 coordinate xi between vertices i and i+1. */
      virtual FaultTraction at_speed(unsigned int i,
                                     double       xi,
                                     double       speed,
                                     double       compression) const = 0;
      /** Mature traction at the physical half-duration h (s) from the accepted
       * parent. speed is the sampled slip speed, vertex_rates are the two trial
       * rates in m/s. A memoryless law needs only the local speed. */
      virtual FaultTraction at_midpoint(const FaultSegmentCoordinate &point,
                                        double                        speed,
                                        const std::array<double,2>   &/*vertex_rates*/,
                                        double                        /*h*/,
                                        double                        compression) const
      {
        return at_speed(point.first_vertex,point.xi,speed,compression);
      }
      /** Material quadrature station on a cohesive segment. Its dimensionless
       * weight on [0,1] is multiplied by the current length by the curve operator. */
      struct CurveStation : FaultSegmentCoordinate
      {
        double weight;
      };

      /** Ordered material identities for nonlinear signed resistance. The
       * linear impedance uses the vertex rates directly and needs no stations. */
      virtual const std::vector<CurveStation> &curve_stations() const
      {
        static const std::vector<CurveStation> empty;
        return empty;
      }

      /** Signed rates (m/s) in history order for timestep prediction and acceptance.
       * Opposing vertex rates must cancel before an aging law takes the magnitude. */
      std::vector<double> curve_material_rates(const std::vector<double> &vertex_rates) const;

      /** Signed traction and total rate derivative at one station. Predict
       * from accepted history over the physical half-duration h (s), with
       * signed rate in m/s and prescribed compression in Pa. */
      virtual FaultTraction at_signed_rate(unsigned int station, double rate, double h, double compression) const;

      /** Characteristic slip distance (m), or infinity if the law has no slip scale. */
      virtual double characteristic_slip_distance() const
      {
        return std::numeric_limits<double>::infinity();
      }
      /** Local RSF parameters, if the law supports a weakening-dependent slip budget. */
      virtual std::optional<SlipResolutionParameters> slip_resolution_parameters(unsigned int /*id*/) const
      {
        return std::nullopt;
      }
      /** Predict the endpoint age in seconds, starting from parent_age (s)
       * at a constant signed slip rate (m/s) for duration (s). */
      virtual double predict_age(double /*rate*/, double /*parent_age*/, double /*duration*/) const
      {
        AssertThrow(false, ExcMessage("This resistance law does not supply an aging prediction."));
        return 0.;
      }
      /** Longest interval (s) at the given signed rate (m/s) for which the
       * absolute change in log age from parent_age (s) fits the dimensionless
       * budget. A law without age imposes no state restriction. */
      virtual double state_time_limit(double /*rate*/, double /*parent_age*/, double /*log_budget*/) const
      {
        return std::numeric_limits<double>::infinity();
      }
      /** Physical parameters whose values must agree on checkpoint restore. */
      virtual std::vector<double> parameters() const = 0;
      /** Initialize from the ordered vertices before checkpoint restore.
       * A station law builds its sampling rule and seeds history in that order. */
      virtual void initialize(unsigned int /*number_of_vertices*/) {}
      /** Publish one material identity at the accepted signed rate in m/s. */
      virtual void accept_rate(unsigned int /*material_id*/, double /*rate*/, double /*timestep*/) {}
      /** Optional scalar history for checkpoints. A stateful law supplies one
       * value per material identity; a state-free law supplies none. */
      virtual const std::vector<double> &state() const
      {
        static const std::vector<double> empty;
        return empty;
      }
      /** Constant signed impedance (Pa s/m) for f = eta V on a material
       * curve. Only linear laws supply this closed-form reduction. */
      virtual std::optional<double> linear_impedance() const
      {
        return std::nullopt;
      }

      virtual void restore_state(std::vector<double> values)
      {
        AssertThrow(values.empty(),ExcMessage("A state-free fault law cannot restore constitutive history."));
      }
  };
}
#endif
