/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef aspect_test_normal_sections_h
#define aspect_test_normal_sections_h

#include <aspect/reconstructed_fault/stationary_cuts.h>
#include <functional>

namespace aspect::NormalSections
{
  using Grid = StationaryCuts::Grid;

  /** Graph data at the horizontal foot coordinate (m). The provider
   * certifies a lower bound on 1-Y''(y-Y)/(1+Y'^2) over this box.
   * Include every transition to/from a flat piece in joins. */
  struct Graph
  {
    struct Jet
    {
      double height, slope, second;
    };
    std::function<Jet(double)> at;
    std::vector<double> joins;
    double minimum_jacobian;
  };

  /** A straight ray clipped to the box and split at Cartesian faces.
   * Offsets are signed metres along a unit direction. Cells are numbered
   * from the lower left, x fastest. A second cell flags a DG ambiguity. */
  struct Span
  {
    double lo, hi;
    unsigned int cell, other;
  };

  std::vector<Span> clip(const Grid              &lines,
                         const Point<2>          &origin,
                         const Tensor<1,2>       &direction);

  /** Physical panel endpoints, rule and strike node identify a station.
   * The ordered span and transverse node complete the sample address. */
  struct Panel
  {
    double left, right;
    unsigned int strike_order, normal_order;
  };

  struct Sample
  {
    unsigned int span, node;
    Point<2> point, unit;
    double z, wz, J;

    /** Line weight in metres for signed inventory. */
    double inventory_weight() const
    {
      return wz/J;
    }

    /** Conjugate dimensionless factor applied to a station force in Pa. */
    double resistance_factor() const
    {
      return 1/(J*J);
    }
  };

  /** A quadrature station, without material history. Tangent points to
   * increasing x. Normal points up. ws is arclength in m, curvature in /m. */
  struct Section
  {
    Panel panel;
    unsigned int node;
    Point<2> foot;
    Tensor<1,2> tangent, normal;
    double ws, curvature;
    std::vector<Span> spans;
    std::vector<Sample> samples;

    /** Physical area in m², before conversion to reference cell weights. */
    double area(const Sample &q) const
    {
      return ws*q.wz*q.J;
    }
  };

  /** Split at columns and joins, optionally resolving every vertex event.
   * Straight panels retain the existing eight-point strike rule. */
  std::vector<Panel> panels(const Grid  &lines,
                            const Graph &guide,
                            bool         split_vertices,
                            unsigned int bend_order,
                            unsigned int normal_order);

  /** Construct just this panel. No dependence on earlier panels or slots. */
  void append(std::vector<Section> &sections,
              const Grid           &lines,
              const Graph          &guide,
              const Panel          &panel);
}

#endif
