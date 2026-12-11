/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_reconstructed_fault_segment_coordinate_h
#define _aspect_reconstructed_fault_segment_coordinate_h

#include <array>

namespace aspect
{
  /** A material point on the ordered segment from first_vertex to first_vertex+1.
   * xi is its dimensionless reference arclength, from zero to one. The point
   * retains its identity as the vertices move. */
  struct FaultSegmentCoordinate
  {
    unsigned int first_vertex;
    double xi;

    /** Q1 test and trial weights in vertex order. */
    std::array<double,2> shape_values() const
    {
      return {{1.-xi,xi}};
    }

    /** Interpolate two endpoint values with the segment's Q1 weights. */
    double interpolate(const double left, const double right) const
    {
      const auto weights = shape_values();
      return weights[0]*left + weights[1]*right;
    }

    /** Sample an ordered vertex field at this material point. */
    template <typename VectorType>
    double interpolate(const VectorType &vertices) const
    {
      return interpolate(vertices[first_vertex],vertices[first_vertex+1]);
    }

    /** Difference form of Q1 interpolation. A spatially constant field returns
     * the first value exactly, as required when subtracting a reference load. */
    double interpolate_from_first(const double left, const double right) const
    {
      return left + xi*(right-left);
    }
  };
}
#endif
