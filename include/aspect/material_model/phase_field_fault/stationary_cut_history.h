/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_material_model_stationary_cut_history_h
#define _aspect_material_model_stationary_cut_history_h

#include <aspect/material_model/rheology/curve_rate_state.h>
#include <aspect/material_model/rheology/cohesive_maxwell.h>
#include <aspect/reconstructed_fault/stationary_cuts.h>
#include <aspect/reconstructed_fault/material_fault_trace.h>

namespace aspect::GrowingFault
{
  using MaterialModel::Rheology::SectionNumber;
  struct StationarySection;
  struct StationaryGrowth;

  /**
   * By default a sharp band with balanced initial shear (Pa). The provider
   * supplies age in seconds at physical points. Force density (N/m^3) is
   * defined on the entire domain and is piecewise linear in time between
   * step boundaries. The signature identifies the prescribed loading.
   */
  struct StationaryBand
  {
    double half_width, phase, initial_shear;
    std::function<double(const Point<2> &)> initial_age;
    std::function<Tensor<1,2>(const Point<2> &,double)> body_force;
    std::vector<double> loading_parameters;
    /** A solved normal section selects a full horizontal extrusion. It
     * supplies the initial phase, stress, histories and clock itself. */
    std::shared_ptr<const StationarySection> section = nullptr;

    /** An initial lower obstacle at physical Bernstein control positions
     * selects a full-depth growing band. The prescribed shear rate is in
     * Pa/s. Targets (s) and strike panel breaks (m) are physical data. */
    struct Seed
    {
      std::function<double(const Point<2> &)> obstacle;
      std::vector<double> panel_breaks, targets;
      double loading_rate, ramp_end; //!< Pa/s before the displacement hold, and corner time (s).

      /** Intact wall shear in Pa, including the constant-displacement part. */
      double shear(const double time) const
      {
        return loading_rate*std::min(time,ramp_end);
      }

      /** Exact slope over one affine interval. For half-duration h the
       * shear increment is h times this slope, without cancellation from
       * subtracting nearly equal wall loads at a short entry step. */
      double interval_rate(const double start, const double end) const
      {
        AssertThrow(start<end && (end<=ramp_end || start>=ramp_end),
                    ExcMessage("A stationary loading interval must stay on one side of the ramp corner."));
        return end<=ramp_end ? loading_rate : 0.;
      }
    };
    std::shared_ptr<const Seed> seed = nullptr;
  };

  struct Balance;

  /** Immutable values at a native point. Displacements are increments
   * from this stress (Pa) and recoverable engineering shear. */
  struct StationaryReference
  {
    SectionNumber phase, fraction, stress, shear;

    /** Change of spring energy density (Pa). Intact rock has no spring. */
    SectionNumber storage_change(SectionNumber modulus, SectionNumber current_shear) const;

    /** Midpoint spring balance expressed as a recoverable shear increment. */
    SectionNumber spring_increment(SectionNumber modulus, SectionNumber effective_stress, SectionNumber old_shear) const;
  };

  /** One accepted or provisional state. Replicate material stations only.
   * Keep the two signed travel integrals distinct from their variations. */
  struct StationaryState
  {
    struct Station
    {
      SectionNumber age=0, slip=0, travel=0; //!< Endpoint s, m and m.
      SectionNumber rate=0, traction=0, midpoint_age=0; //!< Last step m/s, Pa and s.

      /** Advance the signed and absolute counters and age from this parent. */
      Station endpoint(const MaterialModel::Rheology::RateAndStateFriction &law,
                       const MaterialModel::Rheology::CutResponse          &response,
                       SectionNumber                                        duration) const;
    };
    struct Native
    {
      SectionNumber stress=0, shear=0; //!< Oriented shear stress (Pa) and recoverable engineering shear.
      SectionNumber signed_shear=0, absolute_shear=0;

      /** Contribution to the free displacement divided by dr. */
      SectionNumber inventory(const SectionNumber fraction, const SectionNumber modulus) const
      {
        return fraction*(stress/modulus+shear)-shear;
      }

      /** Local L return at fixed resistance. Both strains are half-step
       * engineering increments, so the endpoint advances by twice hq. */
      SectionNumber slip(const SectionNumber fraction,
                         const SectionNumber modulus,
                         const SectionNumber strain,
                         const SectionNumber resistance) const
      {
        return fraction*((stress-resistance)/modulus+shear+strain)-shear;
      }

      Native endpoint(const SectionNumber modulus, const SectionNumber strain, const SectionNumber hq) const
      {
        return {stress+2*modulus *(strain-hq),shear+2*hq,signed_shear+2*hq,absolute_shear+2*(hq<0 ? -hq : hq)};
      }
    };
    struct Cell
    {
      /** Endpoint displacement relative to initialization (m), then p/G if present. */
      std::vector<double> fields;
      std::vector<Native> samples;
      Stress mean_stress; //!< Physical endpoint for the DG output only, Pa.
    };
    /** Actual equilibria of a growing section. Frozen cuts retain their
     * existing cell and station records and archive format. */
    std::shared_ptr<StationaryGrowth> growth;
    std::map<CellId,Cell> cells;
    std::vector<Station> stations;
    SectionNumber work=0; //!< Accepted cumulative friction work in J/m.
    double energy=0; //!< Elastic and cohesive energy relative to initialization, J/m.
    double endpoint_residual=0, local_error=0, inventory_error=0, rate_error=0;
    double body_work=0, energy_error=0;

    std::vector<double> rates() const;
    std::vector<double> ages() const;

    /** Gather accepted cells on rank zero. Restore into a freshly initialized
     * partition with the same physical layout, immutable reference and law. */
    std::string save(MPI_Comm           comm,
                     const std::string &signature,
                     unsigned int       step,
                     double             time,
                     const Balance     &balance) const;
    void restore(const std::string &bytes,
                 const std::string &signature,
                 unsigned int      &step,
                 double            &time,
                 Balance           &balance);
  };

  /** Normal integrals for one collocated signed return. Measures are dr
   * in m, before weighting the line by ds. */
  struct StationaryMoments
  {
    SectionNumber compliance=0, inventory=0, strain=0; //!< m/Pa, m, m.

    /** Add the native contribution at one half-step strain increment. */
    void add(const StationaryState::Native &old,
             SectionNumber                  fraction,
             SectionNumber                  modulus,
             SectionNumber                  dr,
             SectionNumber                  strain_increment);

    /** Sum cut contributions from owned cells in rank order without narrowing. */
    static void sum(std::vector<StationaryMoments> &moments, MPI_Comm comm);
  };

  /** Fixed measures and material identities. The Cartesian whole-cell
   * quadrature never interpolates the ragged sample vectors. */
  struct StationaryLayout
  {
    StationaryLayout(const SimulatorAccess<2>                          &sim,
                     const MaterialFaultTrace<2>                       &curve,
                     const StationaryBand                               &band,
                     const CohesiveMaxwell                              &law,
                     const MaterialModel::Rheology::RateAndStateFriction &friction,
                     double                                              compression,
                     StationaryState                                    &initial);

    struct Sample : StationaryCuts::Sample
    {
      StationaryReference reference;
    };
    const StationaryBand band;
    const Stress plane;
    const StationaryCuts::Grid lines;
    const StationaryCuts rule;
    std::vector<Point<2>> vertices;
    std::map<CellId,std::vector<Sample>> samples;
    std::map<CellId,double> mean_phase;

    /** Row-major Cartesian cell index of the physical lower left corner. */
    unsigned int cell_number(const Point<2> &corner) const;

    /** Require the original physical positions and support at every stage. */
    void check_geometry(const MaterialFaultTrace<2> &curve, const StationaryBand &current) const;

    /** Physical rule, reference, law and loading, independent of ownership. */
    std::string signature(const std::vector<double> &parameters) const;
  };
}
#endif
