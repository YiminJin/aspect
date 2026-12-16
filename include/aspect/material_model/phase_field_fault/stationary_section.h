/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_material_model_stationary_section_h
#define _aspect_material_model_stationary_section_h

#include <aspect/material_model/phase_field_fault/stationary_cut_history.h>

namespace aspect::GrowingFault
{
  /**
   * One solved, strike-invariant AT1 section with zero incoming resistance.
   * Uniform normal cells, continuous Q2 displacement from virgin rock,
   * discontinuous Bernstein Q2 phase. The whole reference, including intact
   * flanks, stays fixed while StationaryState advances increments from it.
   */
  struct StationarySection
  {
    struct Point
    {
      SectionNumber xi, dr; //!< Cell coordinate in (-1,1) and physical weight (m).
    };
    struct Cell
    {
      std::array<SectionNumber,3> previous, phase; //!< Left, middle and right control values.
      std::vector<StationaryState::Native> samples; //!< In rule order, before freezing.
    };

    SectionNumber origin, width; //!< Left wall and cell width (m).
    SectionNumber modulus, magnitude; //!< G (Pa) and dimensionless degradation magnitude m.
    SectionNumber length_scale, density, penalty; //!< ell (m), Kf (Pa), full dimensionless SIPG penalty.
    SectionNumber slip, reaction, travel, age; //!< U (m), T (Pa), total variation (m), initial clock (s).
    std::vector<Point> rule;
    std::vector<Cell> cells;

    /** Reconstruct phase and the mobile fraction on the original normal rule. */
    StationaryReference reference(unsigned int cell, unsigned int q) const;

    /** Unconstrained phase residual (J/m^2), including both exterior rows.
     * Supply t-f in Pa in cell-major order, without projecting the stress. */
    std::vector<SectionNumber> phase_rows(const std::vector<SectionNumber> &effective_stress) const;

    /** Check the original obstacle, absolute Q2 compatibility and weakening
     * bound before returning any frozen state. All ranks have the reference.
     * Cell i maps to coarse CellId(i,{}). Only owned histories are copied. */
    StationaryState initialize(const IndexSet                                     &owned,
                               const MaterialModel::Rheology::RateAndStateFriction &law,
                               SectionNumber                                       compression,
                               SectionNumber                                       row_tolerance,
                               SectionNumber                                       projected_tolerance) const;

    /** Checkpoint identity including both phase states and the native reference. */
    std::string signature(const std::vector<double> &parameters) const;
  };
}
#endif
