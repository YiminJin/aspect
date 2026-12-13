/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/reconstructed_fault/loading_reference.h>
#include <aspect/material_model/phase_field_fault.h>

namespace aspect
{
  template <int dim>
  const FaultLoadingReference<dim> *FaultLoadingReference<dim>::get(const BoundaryVelocity::Manager<dim> &manager)
  {
    const FaultLoadingReference *reference = nullptr;
    for (const auto &plugin : manager.get_active_plugins())
      if (const auto *candidate = dynamic_cast<const FaultLoadingReference *>(plugin.get()))
        {
          AssertThrow(!reference || reference->checkpoint_identity() == candidate->checkpoint_identity(),
                      ExcMessage("Inconsistent fault loading references on the prescribed boundaries."));
          reference = candidate;
        }
    return reference;
  }

  template <int dim>
  FaultLoadingReference<dim>::PhysicalVelocityGradient::PhysicalVelocityGradient(const SimulatorAccess<dim> &sim)
    : reference(get(sim.get_boundary_velocity_manager())),
      analytic(dynamic_cast<const FaultLoadingVelocityGradient<dim> *>(reference))
  {
    if (reference && !analytic)
      {
        // validate_trace() checked the stationary, straight, contact-completed
        // trace against this provider's sense of slip and reference velocity.
        const auto *material = dynamic_cast<const MaterialModel::PhaseFieldFault<dim> *>(&sim.get_material_model());
        AssertThrow(material && !material->uses_coupled_phase_mechanics(),
                    ExcMessage("Physical strain-rate output with balanced loading requires the boundary "
                               "velocity provider to implement FaultLoadingVelocityGradient::velocity_gradient "
                               "when there is no prescribed mature trace to orient its shear."));
        shear = reference->reference_speed() * material->phase_profile().slip_dyad(0);
      }
  }

  template <int dim>
  void FaultLoadingReference<dim>::add_velocity(const std::vector<Point<dim>> &positions,
                                                std::vector<Tensor<1,dim>>    &velocities) const
  {
    AssertDimension(positions.size(), velocities.size());
    for (unsigned int q=0; q<positions.size(); ++q)
      velocities[q] += velocity(positions[q]);
  }

  template <int dim>
  void FaultLoadingReference<dim>::add_to_thermal_inputs(const SimulatorAccess<dim>               &sim,
                                                         MaterialModel::MaterialModelInputs<dim> &inputs) const
  {
    add_velocity(inputs.position, inputs.velocity);
    const PhysicalVelocityGradient physical_gradient(sim);
    for (unsigned int q=0; q<inputs.strain_rate.size(); ++q)
      inputs.strain_rate[q] += symmetrize(physical_gradient({}, inputs.position[q]));
  }

#define INSTANTIATE(dim) template class FaultLoadingReference<dim>;
  ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
}
