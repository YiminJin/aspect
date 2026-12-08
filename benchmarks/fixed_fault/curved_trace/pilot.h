/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_benchmark_curve_pilot_h
#define _aspect_benchmark_curve_pilot_h
#include <aspect/global.h>
namespace aspect::CurvePilot
{
  /** Measure the two representations on identical area samples. Only the
   * actual owner of the containing Cartesian mesh cell assembles each sample. */
  void run(const std::string &directory, MPI_Comm comm,
           const std::vector<std::pair<Point<2>,Point<2>>> &owned_boxes,
           const std::vector<unsigned int> &spacings, unsigned int order, unsigned int repeats);
}
#endif
