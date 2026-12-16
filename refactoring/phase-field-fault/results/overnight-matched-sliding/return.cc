/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault/cohesive_curve_history.h>
#include <aspect/postprocess/interface.h>
#include <quadmath.h>
#include <fstream>
#include <iomanip>

namespace aspect::Postprocess
{
  /** Exercise the shared local solve with a fixed-wall compliance in SI. */
  template <int dim>
  class SectionReturn : public Interface<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        using namespace GrowingFault;
        using namespace MaterialModel::Rheology;
        const RateAndStateFriction law{.75,.009,.010,1.e-6,1.e-6,4203173.4};
        const SectionNumber compliance=strtoflt128("8.1283033003225637427e-13",nullptr);
        const SectionNumber stiffness=SectionNumber(80.e9)/3/.5;
        std::ofstream out("return.csv");
        out << std::setprecision(17) << "count,step,U_um,travel_um,work_J_m2,age_s,f_MPa,mid_um_s\n";

        for (const unsigned int count : {1,2048,8192})
          {
            const SectionNumber h=SectionNumber(.125)/count;
            const SectionNumber initial=strtoflt128("48.44761593e-6",nullptr);
            StationaryState::Station state{2,initial,initial};
            SectionNumber force=0, work=0;
            for (unsigned int k=0; k<2*count; ++k)
              {
                const SectionNumber wall=SectionNumber(k<count ? 193 : -579)/100000/count;
                const auto response=solve_signed_cut(law,70.e6,state.age,h,compliance,
                                                     compliance*(force+stiffness*wall/2));
                state=state.endpoint(law,response,2*h);
                force=2*response.traction-force;
                work+=response.traction*2*h*response.rate;
                out << count << ',' << k+1 << ',' << double(1.e6*state.slip) << ','
                    << double(1.e6*(state.travel-initial)) << ',' << double(work) << ','
                    << double(state.age) << ',' << double(force/1.e6) << ',' << double(1.e6*state.rate) << '\n';
              }
          }
        AssertThrow(out,ExcIO());
        return {"Shared signed return","completed"};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(SectionReturn,"section return","Replay the frozen wall reversal.")
}
