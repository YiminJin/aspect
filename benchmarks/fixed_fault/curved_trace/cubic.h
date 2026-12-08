/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_benchmark_prescribed_cubic_h
#define _aspect_benchmark_prescribed_cubic_h

#include <aspect/reconstructed_fault/material_fault_trace.h>
#include <deal.II/base/quadrature_lib.h>

namespace aspect::CurvePilot
{
  struct Foot
  {
    MaterialFaultTrace<2>::Projection projection;
    Point<2> position;
    Tensor<1,2> tangent;
    double station, parameter;
  };

  /** A local, prescribed, regular cubic Bézier chain. Its handles are input
   * geometry in metres. No fitted phase gradient or growth direction enters. */
  class CubicTrace
  {
    public:
      explicit CubicTrace(double radius) : radius(radius) {}
      void append(const std::array<Point<2>,4> &controls);
      Foot project(const Point<2> &x) const;
      double length() const;

    private:
      struct Span
      {
        std::array<Point<2>,4> controls;
        Point<2> lower, upper;
        double station, length;
        Tensor<1,2> derivative(double u) const;
        Point<2> value(double u) const;
        double arclength(double u) const;
      };
      std::vector<Span> spans;
      double radius;
  };
}
#endif
