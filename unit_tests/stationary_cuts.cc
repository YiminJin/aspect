/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include "common.h"
#include <aspect/reconstructed_fault/stationary_cuts.h>
#include <aspect/material_model/rheology/curve_rate_state.h>

TEST_CASE("Stationary normal sections integrate a shifted cell polynomial")
{
  using namespace aspect;
  StationaryCuts::Grid grid;
  for (auto &axis : grid)
    for (unsigned int j=0; j<=16; ++j)
      axis.push_back(j/16.);
  const Point<2> center(.5+.37/16,.5-.259/16);
  const Tensor<1,2> tangent({std::sqrt(.75),.5});
  const StationaryCuts rule(center-.375*tangent,center+.375*tangent,.0625,grid);
  REQUIRE(rule.samples.size()==43);
  double moment=0;
  for (const auto &cell : rule.samples)
    for (const auto &sample : cell.second)
      {
        const auto &cut=rule.cuts[sample.cut];
        const double s=((cut.position-center)*tangent)/.375;
        moment+=cut.ds*sample.dr*(1+.5*s-.2*s*s)*std::pow(sample.unit[0],2)*sample.unit[1];
      }
  // Independent clipped polygons integrated on triangles (Gauss order 7).
  CHECK(std::abs(moment-.014553844050034044)<1.e-15);
  const Point<2> first(.125,.5), last(.875,.5);
  const StationaryCuts horizontal(first,last,.0625,grid);
  CHECK(horizontal.cuts.size()==96);
  CHECK(horizontal.n_samples==768);
  CHECK_THROWS(StationaryCuts(first,last,.5,grid));
}

#ifdef ASPECT_WITH_QUADMATH
TEST_CASE("Stationary signed section uses one midpoint age and the total force slope")
{
  using namespace aspect::MaterialModel::Rheology;
  const RateAndStateFriction law
  {
    .75,.0137,.01,1.e-6,1.e-6,4203173.4
  };
  const double h=.0005, compliance=1.e-12;
  const auto solve=[&](double displacement)
  {
    return solve_signed_cut(law,70.e6,1.,h,compliance,displacement);
  };
  const auto rest=solve(0.);
  REQUIRE(double(rest.rate)==0.);
  REQUIRE(double(rest.midpoint_age)==1.+h);
  const std::array<double,4> velocities {{-1.e-4,1.e-4,-1.e-25,1.e-25}};
  for (const double v : velocities)
    {
      const auto response=law.signed_response(v,1.,h,70.e6);
      const double displacement=h*v+compliance*response.traction;
      const auto result=solve(displacement);
      REQUIRE(std::abs(double(result.rate)/v-1)<1.e-12);
      const double eps=1.e-6*std::abs(displacement);
      const double fd=double(solve(displacement+eps).traction-solve(displacement-eps).traction)/(2*eps);
      REQUIRE(std::abs(fd/double(result.traction_derivative)-1)<1.e-8);
    }
  CHECK_THROWS(solve_signed_cut(law,70.e6,0.,h,compliance,0.));
}
#endif
