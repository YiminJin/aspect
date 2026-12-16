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

  /**
   * Sharp, uniform band with a balanced initial shear (Pa). The provider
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
  };

  /** One accepted or provisional state. Replicate material stations only.
   * Keep the two signed travel integrals distinct from their variations. */
  struct StationaryState
  {
    struct Station
    {
      SectionNumber age=0, slip=0, travel=0; //!< Endpoint s, m and m.
      SectionNumber rate=0, traction=0, midpoint_age=0; //!< Last step m/s, Pa and s.
    };
    struct Native
    {
      SectionNumber stress=0, shear=0; //!< Oriented shear stress (Pa) and recoverable engineering shear.
      SectionNumber signed_shear=0, absolute_shear=0;

      /** Contribution to the free displacement divided by dr. */
      SectionNumber inventory(const SectionNumber fraction, const double modulus) const
      {
        return fraction*(stress/modulus+shear)-shear;
      }

      /** Local L return at fixed resistance. Both strains are half-step
       * engineering increments, so the endpoint advances by twice hq. */
      SectionNumber slip(const SectionNumber fraction, const double modulus,
                         const SectionNumber strain, const SectionNumber resistance) const
      {
        return fraction*((stress-resistance)/modulus+shear+strain)-shear;
      }

      Native endpoint(const double modulus, const SectionNumber strain, const SectionNumber hq) const
      {
        return {stress+2*modulus *(strain-hq),shear+2*hq,signed_shear+2*hq,absolute_shear+2*(hq<0 ? -hq : hq)};
      }
    };
    struct Cell
    {
      /** Endpoint U (m) and p/G in cell-local Stokes shape order. */
      std::vector<double> fields;
      std::vector<Native> samples;
      Stress mean_stress; //!< Physical endpoint for the DG output only, Pa.
    };
    std::map<CellId,Cell> cells;
    std::vector<Station> stations;
    SectionNumber work=0; //!< Accepted cumulative friction work in J/m.
    double energy=0; //!< Elastic and cohesive energy relative to initialization, J/m.
    double endpoint_residual=0, local_error=0, inventory_error=0, rate_error=0;
    double body_work=0, energy_error=0;

    std::vector<double> rates() const;
    std::vector<double> ages() const;
  };

  struct Balance;

  /** Fixed measures and material identities. The Cartesian whole-cell
   * quadrature never interpolates the ragged sample vectors. */
  struct StationaryLayout
  {
    StationaryLayout(const SimulatorAccess<2>   &sim,
                     const MaterialFaultTrace<2> &curve,
                     const StationaryBand         &band,
                     const CohesiveMaxwell        &law,
                     StationaryState              &initial);

    const StationaryBand band;
    const Stress plane;
    const SectionNumber fraction, initial_strain;
    const StationaryCuts::Grid lines;
    const StationaryCuts rule;
    std::vector<Point<2>> vertices;
    std::map<CellId,std::vector<StationaryCuts::Sample>> samples;
    std::map<CellId,double> mean_phase;

    /** Require the original physical positions and support at every stage. */
    void check_geometry(const MaterialFaultTrace<2> &curve, const StationaryBand &current) const;

    /** Save on rank zero, restore by cell and physical rule on new owners.
     * The signature includes the law, geometry and loading parameters. */
    std::string save(MPI_Comm comm, const std::vector<double> &parameters,
                     unsigned int step, double time, const StationaryState &state,
                     const Balance &balance) const;
    void restore(const std::string &bytes, const std::vector<double> &parameters,
                 unsigned int &step, double &time, StationaryState &state, Balance &balance) const;
  };
}
#endif
