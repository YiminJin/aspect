/* Test-only FE and material evaluation on owned Cartesian cells. */
#include <aspect/material_model/rheology/curve_rate_state.h>
#include <aspect/material_model/rheology/cohesive_maxwell.h>
#include <aspect/postprocess/interface.h>
#include <aspect/reconstructed_fault/nodal_cohesive_transfer.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_q.h>
#include <fstream>
#include <iomanip>

namespace aspect::Postprocess
{
  namespace
  {
    using namespace GrowingFault;
    using namespace MaterialModel::Rheology;

    constexpr double G=80.e9/3., strength=85.e6, pressure=70.e6, threshold=6.e4;
    const CohesiveMaxwell material
    {
      G,std::numeric_limits<double>::infinity(),2.*G *threshold/(strength*strength)
    };
    const RateAndStateFriction stage_law
    {
      .75,.0137,.010,1.e-6,1.e-6,4203173.4
    };

    struct Balance
    {
      double rate, force, derivative, residual;
    };

    // In m/s, at fixed geometry, positive constant C and monotone R.
    // Bracket also covers reversal, exactly zero load and C=0.
    Balance balance(const RateAndStateFriction &law, const double age, const double h,
                    const double load, const double mobility)
    {
      double low=std::min(0.,load), high=std::max(0.,load);
      auto v=load;
      for (unsigned int j=0; j<180; ++j)
        {
          const auto r=law.signed_response(v,age,h,pressure);
          const double residual=std::fma(mobility,r.traction,v-load);
          const double slope=1.+mobility*r.speed_derivative;
          if (std::abs(residual)<=8.e-16*std::abs(load))
            return {v,r.traction,r.speed_derivative/slope,residual};
          if (residual>0.)
            high=v;
          else
            low=v;
          const double trial=v-residual/slope;
          v=(low<trial && trial<high) ? trial : .5*(low+high);
        }
      AssertThrow(false,ExcMessage("Unconverged signed section."));
      return {};
    }

#include "cuts.h"
#ifdef CANCELLATION
#include "cancellation.h"
#endif
  }

  template <int dim>
  class SectionExperiment : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim==2)
          {
            const auto comm=this->get_mpi_communicator();
            if (std::ifstream("queries"))
              cuts(*this,comm);
#ifdef CANCELLATION
            if (std::ifstream("cancellation"))
              cancellation(comm);
#endif
          }
        return {"Section experiments","finished"};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(SectionExperiment,"section experiment","Independent cut and balance tests.")
}
