/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/reconstructed_fault/loading_reference.h>
#include <aspect/postprocess/interface.h>
#include <aspect/geometry_model/box.h>
#include <aspect/reconstructed_fault/material_fault_trace.h>
#include <aspect/material_model/phase_field_fault/slip_speed_prescription.h>

namespace aspect::BoundaryVelocity
{
  // Exercise the same loading-provider interface used by external wall models.
  template <int dim>
  class StrainRateLoading : public StageTimeInterface<dim>, public FaultLoadingReference<dim>
  {
    public:
      static void declare_parameters(ParameterHandler &prm)
      {
        prm.enter_subsection("Boundary velocity model");
        prm.enter_subsection("Strain rate loading");
        prm.declare_entry("Oblique", "false", Patterns::Bool(),
                          "Use a quadratic shear velocity along the dipping trace.");
        prm.declare_entry("Fixed walls", "false", Patterns::Bool(),
                          "Prescribe zero physical velocity at the walls.");
        prm.leave_subsection();
        prm.leave_subsection();
      }

      void parse_parameters(ParameterHandler &prm) override
      {
        prm.enter_subsection("Boundary velocity model");
        prm.enter_subsection("Strain rate loading");
        oblique = prm.get_bool("Oblique");
        fixed = prm.get_bool("Fixed walls");
        prm.leave_subsection();
        prm.leave_subsection();
        tangent[0] = oblique ? .8 : 1.;
        tangent[1] = oblique ? -.6 : 0.;
      }

      Tensor<1,dim> velocity(const Point<dim> &p) const override
      {
        const double r = oblique ? .6*p[0]+.8*p[1] : p[1];
        return (oblique ? r + .5*r *r : r) * tangent;
      }
      double density(const Point<dim> &p) const override
      {
        return oblique ? 1.+.6*p[0]+.8*p[1] : 1.;
      }
      Tensor<1,dim> boundary_velocity_at_time(const types::boundary_id id, const Point<dim> &p, double) const override
      {
        return boundary_velocity(id,p);
      }
      Tensor<1,dim> boundary_velocity(const types::boundary_id, const Point<dim> &p) const override
      {
        return fixed ? Tensor<1,dim>() : velocity(p);
      }
      double reference_speed() const override
      {
        return 1.;
      }
      double normal_integral() const override
      {
        return 1.;
      }
      std::string checkpoint_identity() const override
      {
        return oblique ? "oblique quadratic shear" : "horizontal affine shear";
      }
      void validate_trace(const MaterialFaultTrace<dim> &trace, const int sense) const override
      {
        AssertThrow(sense == 1 && (trace.segment(0).tangent-tangent).norm()<1.e-13,
                    ExcMessage("The manufactured lift and trace must have the same oriented frame."));
      }
    protected:
      Tensor<1,dim> tangent;

    private:
      bool oblique = false, fixed = false;
  };
  ASPECT_REGISTER_BOUNDARY_VELOCITY_MODEL(StrainRateLoading,"strain rate loading","Manufactured physical velocity and reference lift.")

#ifndef LEGACY_LOADING_INTERFACE_ONLY
  // Ordinary Stokes materials can use this provider's analytic derivative
  // without owning a reconstructed fault trace.
  template <int dim>
  class AnalyticStrainRateLoading : public StrainRateLoading<dim>, public FaultLoadingVelocityGradient<dim>
  {
    public:
      Tensor<2,dim> velocity_gradient(const Point<dim> &p) const override
      {
        Tensor<1,dim> normal;
        normal[0] = -this->tangent[1];
        normal[1] = this->tangent[0];
        return this->density(p) * outer_product(this->tangent, normal);
      }
      static void declare_parameters(ParameterHandler &) {}
  };
  ASPECT_REGISTER_BOUNDARY_VELOCITY_MODEL(AnalyticStrainRateLoading,"analytic strain rate loading","Manufactured shear with its analytic derivative.")
#endif

  namespace
  {
    // At 1 m/s the lifted shear and the imposed section rate cancel in mechanics.
    MaterialModel::SlipSpeedPrescription::Rule unit_speed(const ParameterHandler &)
    {
      return [](double) -> std::optional<double> { return 1.; };
    }

    const bool registered = (MaterialModel::SlipSpeedPrescription::register_rule(
    "manufactured unit speed", [](ParameterHandler &) {}, unit_speed), true);
  }
}

#ifndef LEGACY_LOADING_INTERFACE_ONLY
namespace aspect::Postprocess
{
  /** Differentiate the active provider's own velocity in space, independently
   * of its density, orientation, material, Stokes correction and visualization. */
  template <int dim>
  class CheckLoadingDerivative : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        const auto *reference = FaultLoadingReference<dim>::get(this->get_boundary_velocity_manager());
        const auto *provider = dynamic_cast<const FaultLoadingVelocityGradient<dim> *>(reference);
        AssertThrow(provider, ExcMessage("Expected an analytic loading derivative."));
        const auto &box = Plugins::get_plugin_as_type<const GeometryModel::Box<dim>>(this->get_geometry_model());
        const auto origin = box.get_origin(), size = box.get_extents();
        double peak = 0., error = 0.;
        const double h = 1.e-5 * size[0];
        const std::array<double,3> sample_x = {{.1,.3,.6}};
        const std::array<double,3> sample_y = {{.2,.5,.9}};
        for (const double x : sample_x)
          for (const double y : sample_y)
            {
              Point<dim> position(origin);
              position[0] += x*size[0];
              position[1] += y*size[1];
              const auto gradient = provider->velocity_gradient(position);
              for (unsigned int j=0; j<2; ++j)
                {
                  auto left=position, right=position;
                  left[j] -= h;
                  right[j] += h;
                  const auto derivative = (reference->velocity(right)-reference->velocity(left))/(2.*h);
                  for (unsigned int i=0; i<2; ++i)
                    {
                      peak = std::max(peak,std::abs(derivative[i]));
                      error = std::max(error,std::abs(gradient[i][j]-derivative[i]));
                    }
                }
            }
        AssertThrow(peak>0. && error < 2.e-7*peak,ExcMessage("The loading gradient disagrees with the returned velocity."));
        this->get_pcout() << "   Loading derivative maximum absolute error " << error
                          << " 1/s, peak centered derivative " << peak << " 1/s." << std::endl;
        return {};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(CheckLoadingDerivative,"check loading derivative","Compare the analytic loading gradient to centered differences of its velocity.")
}
#endif
