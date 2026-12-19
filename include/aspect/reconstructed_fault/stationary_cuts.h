/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_reconstructed_fault_stationary_cuts_h
#define _aspect_reconstructed_fault_stationary_cuts_h

#include <aspect/global.h>
#include <deal.II/base/point.h>
#include <deal.II/base/quadrature.h>
#include <map>

namespace aspect
{
  /**
   * Fixed straight interior band on a tensor product of Cartesian grid
   * lines (metres). Each cut is a material station. Increasing s, then r,
   * then Gauss index supplies a physical ordering independent of DoF and
   * cell ownership. Only the supporting cell maps a sample through FEValues.
   */
  struct StationaryCuts
  {
    using Grid = std::array<std::vector<double>,2>;
    struct Cut
    {
      Point<2> position;
      double ds;
    };
    struct Sample
    {
      unsigned int cut, segment, index;
      Point<2> unit;
      double dr;
    };

    StationaryCuts(const Point<2> &first,
                   const Point<2> &last,
                   double          half_width,
                   const Grid     &lines);

    /** Horizontal extrusion across the entire box, with the supplied
     * normal cell rule on [0,1]. Segment j is the j-th row from below. */
    StationaryCuts(const Grid                &lines,
                   const Quadrature<1>       &normal_rule,
                   const std::vector<double> &panel_breaks = {});

    std::vector<Cut> cuts;
    /** Lower left corner in metres to the samples owned by that cell.
     * Normal moments use dr. The physical area is ds times dr. */
    std::map<std::array<double,2>,std::vector<Sample>> samples;
    unsigned int n_samples = 0;
  };
}
#endif
