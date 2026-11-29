/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_reconstructed_fault_planar_fault_frame_h
#define _aspect_reconstructed_fault_planar_fault_frame_h

#include <aspect/global.h>

namespace aspect
{
  /**
   * Orient an in-plane slip surface from its unit tangent in physical x,y
   * coordinates. Its normal points to the left of the tangent. A positive
   * engineering shear rate multiplies the dyad t ⊗ n in the bulk velocity
   * gradient. Its symmetric part pairs with deviatoric stress to give the
   * corresponding shear traction in Pa. A prescribed opposite slip sense
   * changes the sign of the dyad.
   *
   * The growing plane-strain law embeds the same x,y frame in a 3-D
   * tensor so that it can contract with the full deviator, including zz.
   */
  template <int dim>
  struct PlanarFaultFrame
  {
    explicit PlanarFaultFrame(const Tensor<1,dim> &unit_tangent)
    {
      normal[0] = -unit_tangent[1];
      normal[1] = unit_tangent[0];
      dyad = outer_product(unit_tangent, normal);
    }

    /**
     * Symmetric shear tensor P = sym(t ⊗ n) for the in-plane tangent t.
     * Form the difference of squares directly. Building two rounded dyad
     * entries and then adding them can move the maximum of a flat plane
     * selection score even though the exact tensor is the same.
     */
    static SymmetricTensor<2,dim> shear_plane(const Tensor<1,dim> &unit_tangent)
    {
      const double x = unit_tangent[0], y = unit_tangent[1];
      SymmetricTensor<2,dim> plane;
      plane[0][0] = -x * y;
      plane[1][1] = x * y;
      plane[0][1] = .5 * (x * x - y * y);
      return plane;
    }

    Tensor<1,dim> normal;
    Tensor<2,dim> dyad;
  };
}

#endif
