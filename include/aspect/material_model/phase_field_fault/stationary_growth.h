/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_material_model_stationary_growth_h
#define _aspect_material_model_stationary_growth_h

#include <aspect/phase_field/surface_energy_model.h>
#include <aspect/material_model/phase_field_fault/stationary_cut_history.h>

namespace aspect::GrowingFault
{
  /** Tensor Bernstein values at a reference point, x fastest. */
  inline std::array<double,9> section_basis(const Point<2> &point)
  {
    const auto basis=[](double t)
    {
      return std::array<double,3> {{(1-t) *(1-t),2*t *(1-t),t*t}};
    };
    const auto x=basis(point[0]), y=basis(point[1]);
    std::array<double,9> values;
    for (unsigned int i=0; i<9; ++i)
      values[i]=x[i%3]*y[i/3];
    return values;
  }

  /** Rational AT1 cohesive compliance and both derivatives with respect
   * to damage. All are dimensionless. The elastic fraction is 1/(1+H). */
  struct CohesiveCompliance
  {
    CohesiveCompliance(const long double d, const long double magnitude)
    {
      const auto inverse=1/(1-d);
      H=magnitude*d*(1+d)*inverse*inverse;
      F=H/(1+H);
      first=magnitude*(1+3*d)*inverse*inverse*inverse;
      second=6*magnitude*(1+d)*inverse*inverse*inverse*inverse;
    }
    long double H, F, first, second;
  };

  /** One equilibrium on a fixed grid. Physical tensor order, x fastest,
   * independent of the partition and global DoF numbering. */
  struct SectionEquilibrium
  {
    using Values = std::vector<long double>;
    double time=0, shear=0; //!< Physical seconds and affine shear load (Pa).
    Values mixed; //!< Q2 displacement correction (m) by component, then Q1 pressure/G.
    Values phase, reaction; //!< Bernstein coefficients and J/m, cell then control point.
    std::vector<unsigned char> lower; //!< Exact equality with this stage's obstacle.

    struct Station
    {
      unsigned int cut; //!< Physical strike index in the immutable panel rule.
      long double birth, age, rate, resistance; //!< s, s, m/s and Pa.
      long double slip, travel, compliance; //!< m, m and m/Pa.
    };
    std::vector<Station> stations; //!< Only formed or provisionally permitted cuts.
    Values local, variation; //!< A and its total variation, station then normal point.

    template <class Archive>
    void serialize(Archive &archive, const unsigned int)
    {
      archive &time &shear &mixed &phase &reaction &lower &local &variation;
      unsigned int count=stations.size();
      archive &count;
      stations.resize(count);
      for (auto &s : stations)
        archive &s.cut &s.birth &s.age &s.rate &s.resistance &s.slip &s.travel &s.compliance;
    }
  };

  /** Native pair for full-depth stationary growth. The target cursor and
   * pending columns belong to the accepted endpoint, never to the next
   * proposed Simulator time. High brackets and retry requests are transient. */
  struct StationaryGrowth
  {
    SectionEquilibrium midpoint, endpoint;
    unsigned int target=0;
    std::vector<unsigned int> pending, ties;
    long double wall_work=0, friction=0, radiation=0; //!< Cumulative J/m.
    double retry_duration=0;
    std::shared_ptr<StationaryGrowth> high;

    template <class Archive>
    void serialize(Archive &archive, const unsigned int)
    {
      archive &midpoint &endpoint &target &pending &ties &wall_work &friction &radiation;
    }

    /** Solve the zero-load obstacle problem, without advancing any clock. */
    void prepare(const StationaryLayout               &layout,
                 const PhaseField::SurfaceEnergyModel &energy,
                 double                               penalty,
                 const CohesiveMaxwell               &material);
    /** Check restored physical addresses and clock against the original rule. */
    void validate(const StationaryLayout &layout, double time) const;
  };
}
#endif
