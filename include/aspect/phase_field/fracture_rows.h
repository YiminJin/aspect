/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_phase_field_fracture_rows_h
#define _aspect_phase_field_fracture_rows_h

#include <aspect/simulator_access.h>

namespace aspect::PhaseField
{
  /**
   * Local rows of the DG crack-surface energy divided by Kf = Gc/(c0 ell).
   * Indices are global within the compositional phase block. Each rank stores
   * the test rows of its owned cells and includes neighbor trial functions on
   * interior faces. The midpoint solver combines the rows across ranks.
   */
  struct FractureRows
  {
      using Index = types::global_dof_index;
      using Matrix = std::map<std::pair<Index,Index>,double>;

      /** Check whether this geometry has the polynomial density used by the
       * discrete surface operator. Growing-fault admission is material-specific. */
      static void require_supported_geometry(const CrackGeometry &geometry);

      /** Assemble the configured crack-surface model for the given phase field. */
      FractureRows(const SimulatorAccess<2> &sim, unsigned int composition);

      /** Assemble a specified crack-surface model on the same FE phase space. */
      FractureRows(const SimulatorAccess<2> &sim,
                   unsigned int              composition,
                   const SurfaceEnergyModel &model);

      /** Integral of each Bernstein test function over its cell (m²). */
      std::map<Index,double> mass;

      /** Symmetric interior-penalty gradient operator, including 2 ell². */
      Matrix stiffness;

      /** Add the surface first variation to a phase-block residual, and its
       * derivative with respect to the stage coefficients to an optional
       * system matrix. Only the matrix uses the supplied block offset. The
       * caller provides ghosted trial values and sums the owned test rows. */
      template <class PhaseVector, class ResidualVector>
      void add_residual_and_tangent(const PhaseVector &stage,
                                    ResidualVector    &residual,
                                    Matrix            *tangent = nullptr,
                                    const Index        offset = 0) const
      {
        for (const auto &[i, weight] : mass)
          residual[i] += initial_slope * weight;

        for (const Matrix *part :
        {
          &stiffness, &density_tangent
        })
        for (const auto &[ij, value] : *part)
          {
            double &entry = residual[ij.first];
            entry = std::fma(value, stage[ij.second], entry);
            if (tangent)
              (*tangent)[ {offset + ij.first, offset + ij.second}] += value;
          }
      }

      /** Add this rank's full discrete endpoint energy and its change since
       * the incoming phase to the given totals (J/m for Kf in Pa). The two
       * readers return coefficients by phase-block index, including neighbor
       * traces. The quadratic part includes every interior SIPG face. */
      template <class Endpoint, class Incoming>
      void add_energy_and_change(const Endpoint &endpoint,
                                 const Incoming &incoming,
                                 const double    Kf,
                                 double         &energy,
                                 double         &change) const
      {
        for (const auto &[i, weight] : mass)
          {
            const double load = initial_slope * weight;
            energy += Kf * load * endpoint(i);
            change += Kf * load * (endpoint(i) - incoming(i));
          }

        for (const Matrix *part :
        {
          &stiffness, &density_tangent
        })
        for (const auto &[ij, value] : *part)
          {
            const double di = endpoint(ij.first), dj = endpoint(ij.second);
            energy += .5 * Kf * value * di * dj;
            change += .5 * Kf * value * (di * dj - incoming(ij.first) * incoming(ij.second));
          }
      }

    private:
      /** alpha'(0) in the polynomial crack geometry. */
      double initial_slope;

      /** alpha'' times the consistent cell mass matrix. Empty for AT1. */
      Matrix density_tangent;
  };

  /** Wide AT1 first variation on a uniform square grid. DG2 Bernstein
   * coefficients are ordered by cell and then control point, x fastest.
   * Keep the two face traces distinct even at a nearly tied obstacle. */
  struct CartesianAT1
  {
    CartesianAT1(const std::array<std::vector<double>,2> &lines,
                 const SurfaceEnergyModel                &model,
                 double                                   penalty);

    using Values = std::vector<long double>;
    Values variation(const Values &phase) const;

    unsigned int nx, ny;
    long double mass, tolerance; //!< Constant density row and absolute tolerance (J/m).
    std::vector<bool> interior;
    std::vector<std::map<unsigned int,long double>> stiffness; //!< Includes Kf and 2 ell^2.
  };

  /** Return the difference between the stage coefficient and its projected
   * gradient step. A positive gradient at the lower obstacle is admissible.
   * The caller supplies the gradient and row scaling in the same units. */
  inline double projected_gradient(double value, double gradient, double mass, double lower, double upper)
  {
    return value - std::clamp(value - gradient/mass, lower, upper);
  }
}
#endif
