/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_material_model_phase_field_fault_prescribed_contact_region_h
#define _aspect_material_model_phase_field_fault_prescribed_contact_region_h

#include <deal.II/base/bounding_box.h>
#include <optional>

namespace aspect
{
  /** Optional physical region (metres) supplied by a mesh refinement plugin.
   * The mature section may pass signed raw traction here to its normal filter
   * only on fully prescribed segments. An empty region requests strict closure. */
  template <int dim>
  struct PrescribedContactRegion
  {
    virtual ~PrescribedContactRegion() = default;
    virtual std::optional<dealii::BoundingBox<dim>> prescribed_contact_region() const = 0;
  };
}
#endif
