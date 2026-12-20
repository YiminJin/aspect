/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef aspect_test_entry_h
#define aspect_test_entry_h
#include <aspect/material_model/phase_field_fault/stationary_growth.h>
#include <set>

namespace aspect::Entry
{
  using Grid = StationaryCuts::Grid;
  using Stage = GrowingFault::SectionEquilibrium;
  using Indices = std::vector<unsigned int>;

  /** Immutable section map for one mesh, graph and pair of Gauss orders.
   * The existing sample field dr carries W/ws = wz J (m). Multiply once
   * by R for inventory, twice for compliance. No history is held here. */
  struct Geometry
  {
    Geometry(const Grid &lines, double alpha, unsigned int strike, unsigned int normal, bool test_prefix=false);

    StationaryCuts rule;
    std::vector<Tensor<1,2>> tangent;
    std::vector<double> cosine, R;
    Indices first;
    std::vector<Indices> support;
    unsigned int prefix=0;
    double alpha;
    unsigned int strike, normal;

    unsigned int length(unsigned int k) const
    {
      return first[k+1]-first[k];
    }

    Indices offsets(const std::vector<Stage::Station> &stations) const;
    std::vector<bool> formed(const Stage::Values &damage) const;
    Indices missing(const Indices &rows, const Stage::Values &damage) const;
  };

  /** One prescribed rule per test process. All ranks rebuild the same map. */
  const Geometry &geometry(const Grid &lines);
}
#endif
