/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include "common.h"
#include <aspect/material_model/rheology/cohesive_maxwell.h>
#include <deal.II/base/quadrature_lib.h>
#include <iomanip>

TEST_CASE("Intact cohesive Maxwell response has the analytic locked and phase derivative limits")
{
  using namespace aspect::GrowingFault;
  const CohesiveMaxwell law
  {
    1.e6,1.e8,80.
  };
  const double h=.0025;
  Stress plane, increment;
  plane[0][1]=.5;
  increment[0][1]=.0001;
  increment[2][2]=-.00003;
  increment[0][0]=.00003;
  MaxwellState old;
  old.stress[0][1]=-20.;
  const auto response=law.response(old,increment,0.,h,plane,30.);
  const auto predictor=(old.stress+2.*law.G*increment)/(1.+h*law.G/law.eta);
  const double traction=predictor*plane-30.;
  REQUIRE((response.stress-predictor).norm()<1.e-13);
  const double above=std::nextafter(1.,2.);
  const auto damaged=law.response(old,increment,1.,h,plane,30.);
  REQUIRE(law.response(old,increment,above,h,plane,30.).rate==damaged.rate);
  REQUIRE(law.cohesive_energy(damaged.cohesive_strain,above)==0.);
  REQUIRE_THROWS(law.response(old,increment,1.+1.e-8,h,plane,30.));
  REQUIRE(response.rate==0.);
  REQUIRE(response.cohesive_strain.norm()==0.);
  REQUIRE(law.cohesive_energy(response.cohesive_strain,0.)==0.);
  REQUIRE(response.driving==Approx(law.m*traction*traction/(2.*law.G)));
  const auto derivative=law.derivative(response, {},1.,h,plane,0.);
  REQUIRE(derivative.rate==Approx(law.m*traction*(1.+h*law.G/law.eta)/(law.G*h)));
}

TEST_CASE("Sliding on a fixed cohesive plane stores energy even at fixed phase")
{
  using namespace aspect::GrowingFault;
  const CohesiveMaxwell law {10., 40., 3.};
  const double phi = .25, h = .125, f = 2., rate = .08, incoming_shear = .04;
  const double H = law.m * phi * (1.+phi) / std::pow(1.-phi, 2);
  const double B = 1./(1.+h*law.G/law.eta);
  Stress plane;
  plane[0][1] = .5;
  MaxwellState parent;
  parent.cohesive_strain = incoming_shear * plane;
  parent.stress[0][1] = f + law.G*incoming_shear/H;

  // Solve the constant-phase shear and rock Maxwell equations backwards for
  // the imposed half-step strain. The recovered strain a=2*A:P has units 1.
  const double stage_shear = B*(incoming_shear + h*rate);
  const double stage_traction = f + law.G*stage_shear/H;
  const double predictor = stage_traction + law.G*B*h*rate;
  Stress increment;
  increment[0][1] = (predictor/B - parent.stress[0][1])/(2.*law.G);
  const auto stage = law.response(parent, increment, phi, h, plane, f);
  const auto physical = law.response(parent, increment, phi, h, plane, f, CohesiveMaxwell::ResponseMode::physical);
  REQUIRE_FALSE(physical.phase_derivatives.has_value());
  REQUIRE(stage.phase_derivatives.has_value());
  REQUIRE(physical.stress == stage.stress);
  REQUIRE(physical.cohesive_strain == stage.cohesive_strain);
  REQUIRE(physical.rate == stage.rate);
  REQUIRE(physical.driving == stage.driving);
  REQUIRE(stage.rate == Approx(rate));
  REQUIRE(stage.stress[0][1] == Approx(stage_traction));
  REQUIRE(stage.stress[0][1] - f == Approx(law.G*stage_shear/H));
  const Stress endpoint = 2.*stage.cohesive_strain - parent.cohesive_strain;
  const double energy_change = law.cohesive_energy(endpoint, phi) - law.cohesive_energy(parent.cohesive_strain, phi);
  const double spring_work = 2.*h*(stage_traction-f)*(rate-law.G/law.eta*stage_shear);
  REQUIRE(energy_change == Approx(spring_work));
  REQUIRE(energy_change > .001);

  // Independent one-variable perturbations at fixed transported parent.
  // Positive phase stays strictly below one on either side of the difference.
  const double epsilon = 1.e-5;
  Stress direction;
  direction[0][1] = .2;
  direction[0][0] = .05;
  direction[2][2] = -.05;
  for (const bool perturb_phase : {false,true})
    {
      const Stress dE = perturb_phase ? Stress() : direction;
      const double dphi = perturb_phase ? 1. : 0.;
      const auto plus = law.response(parent, increment + epsilon*dE, phi + epsilon*dphi, h, plane, f);
      const auto minus = law.response(parent, increment - epsilon*dE, phi - epsilon*dphi, h, plane, f);
      const auto tangent = law.derivative(stage, dE, dphi, h, plane, 0.);
      const auto stress_difference = (plus.stress - minus.stress)/(2.*epsilon);
      const double drive_difference = (plus.driving - minus.driving)/(2.*epsilon);
      const Stress stress_variation = 2.*law.G * (B*dE - tangent.slip_strain*plane);
      REQUIRE((stress_difference - stress_variation).norm() < 1.e-8);
      REQUIRE(std::abs(drive_difference - tangent.driving) < 1.e-8);
      REQUIRE(stress_difference.norm() > .1);
      REQUIRE(std::abs(drive_difference) > .01);
    }
}

TEST_CASE("A small cohesive shear load survives a large transported prestress")
{
  using namespace aspect::GrowingFault;
  const CohesiveMaxwell law
  {
    1., 1., 1.
  };
  const double h = 1., phi = .5;
  Stress plane;
  plane[0][1] = .5;
  MaxwellState parent;
  parent.stress[0][1] = std::ldexp(1.,49);
  const double predictor = .5 * parent.stress[0][1];
  // The resistance nearly balances the predictor. The remaining
  // force is 1/8 Pa and the mobile fraction at phi=1/2 is 3/4.
  const auto stage = law.response(parent, {}, phi, h, plane, predictor - .125);
  REQUIRE(stage.stress[0][1] == predictor - .09375);
  REQUIRE(stage.slip_strain == .09375);
  REQUIRE(stage.rate == .1875);
  const auto variation = law.derivative(stage, {}, 0., h, plane, 1.);
  REQUIRE(variation.slip_strain == -.75);
  // Vary the signed resistance at fixed parent and plane.
  const double epsilon = .0625;
  const auto plus = law.response(parent, {}, phi, h, plane, predictor - .125 + epsilon);
  const auto minus = law.response(parent, {}, phi, h, plane, predictor - .125 - epsilon);
  REQUIRE((plus.slip_strain-minus.slip_strain)/(2.*epsilon) == variation.slip_strain);
}

TEST_CASE("Cohesive slip and rate resolve the same signed perturbation of incoming history")
{
  using namespace aspect::GrowingFault;
  Stress plane;
  plane[0][1] = .5;
  MaxwellState parent;
  parent.cohesive_strain = .03 * plane;
  const double h = 1.;
  const CohesiveMaxwell law
  {
    1., 2., 1.
  };
  for (const double r :
  {
    0., 1.e-20, -1.e-20
  })
  {
    const auto stage = law.response(parent, {}, 1., h, plane, -r);
    INFO(std::scientific << std::setprecision(17) << "r = " << r << " Pa, slip strain = " << stage.slip_strain
         << ", rate = " << stage.rate << " /s");
    CHECK(stage.slip_strain == r);
    CHECK(stage.stress[0][1] == -r);
    CHECK(std::abs(stage.rate - 1.5*r) <= 1.e-15*std::abs(r));
    CHECK(stage.rate == stage.slip_strain/(law.relaxation(h)*h));
  }

  // At this partially damaged point B=1/2, F=3/4. The predictor
  // contribution (3/4)*(1/4)/2 balances the locked shear (1/4)*(3/8).
  const CohesiveMaxwell partial
  {
    2., 2., 1.
  };
  parent.cohesive_strain = .75 * plane;
  parent.stress[0][1] = .5;
  const double r = -std::ldexp(1.,-47);
  const auto stage = partial.response(parent, {}, .5, h, plane, -r);
  CHECK(std::abs(stage.slip_strain - .375*r) <= 1.e-35);
  CHECK(stage.rate == 2.*stage.slip_strain);
  Stress direction;
  direction[0][1] = .125;
  const double dphi = .25, df = -.5, epsilon = 1.e-6;
  const auto tangent = partial.derivative(stage, direction, dphi, h, plane, df);
  const auto plus = partial.response(parent, epsilon*direction, .5+epsilon*dphi, h, plane, epsilon*df-r);
  const auto minus = partial.response(parent, -epsilon*direction, .5-epsilon*dphi, h, plane, -epsilon*df-r);
  CHECK(std::abs((plus.slip_strain-minus.slip_strain)/(2.*epsilon)-tangent.slip_strain) < 1.e-9);
  CHECK(std::abs((plus.rate-minus.rate)/(2.*epsilon)-tangent.rate) < 1.e-9);
  CHECK(std::abs((plus.driving-minus.driving)/(2.*epsilon)-tangent.driving) < 1.e-9);

  const Stress stress_tangent = 2.*partial.G*(.5*direction-tangent.slip_strain*plane);
  CHECK(((plus.stress-minus.stress)/(2.*epsilon)-stress_tangent).norm() < 1.e-9);

  // F=5/8 and 1-F=3/8. Both weighted terms round to the same
  // double. Their exact difference for these binary inputs is 2^-55.
  const CohesiveMaxwell balanced
  {
    1., 1., 3.
  };
  parent.cohesive_strain = 2.*0x1.ffffffffffffap-1*plane;
  parent.stress[0][1] = 2.*0x1.3333333333330p-1;
  const auto near_balance = balanced.response(parent, {}, .25, h, plane, 0.);
  CHECK(near_balance.slip_strain == std::ldexp(1.,-55));

  // At phi=1/4, m=1 the weights are 5/14 and 9/14. Their separately
  // rounded binary values would leave a spurious slip of order 1e-16.
  const CohesiveMaxwell nonbinary
  {
    1., 1., 1.
  };
  parent.cohesive_strain = 10.*plane;
  parent.stress[0][1] = 18.;
  const auto rational_balance = nonbinary.response(parent, {}, .25, h, plane, -r);
  CHECK(std::abs(rational_balance.slip_strain - (5./14.)*r) < 1.e-35);

  parent.cohesive_strain = .75 * plane;
  parent.stress[0][1] = .5;
  // F rounds to one while the locked part of the incoming shear survives.
  const double phi = std::nextafter(1., 0.);
  const double locked = std::pow(1.-phi, 2)/(phi*(1.+phi)+std::pow(1.-phi, 2));
  const auto nearly_mobile = partial.response(parent, {}, phi, h, plane, .25);
  CHECK(std::abs(nearly_mobile.slip_strain + locked*.375) < 1.e-46);

  // Large finite compliance and strain can overflow their unnormalized
  // product. With full mobility the physical slip still equals traction/G.
  const CohesiveMaxwell compliant
  {
    1., 1., 1.e200
  };
  parent.stress[0][1] = 2.e120;
  const auto large = compliant.response(parent, {}, 1., h, plane, 0.);
  CHECK(large.slip_strain == 1.e120);
  CHECK(large.rate == 2.e120);
}

TEST_CASE("A fully damaged uniform segment releases its cohesive storage")
{
  using namespace aspect::GrowingFault;
  // Unit length and width, so a volume energy density in Pa has the same
  // numerical value as energy per out-of-plane metre. Prescribe a path
  // in phase and recoverable engineering shear. The positive friction is
  // held fixed to isolate the work of the spring.
  const CohesiveMaxwell law
  {
    10.,40.,3.
  };
  const double h = .125, friction = 2., B = 1./(1.+h*law.G/law.eta);
  const auto stiffness = [&](const double phi)
  {
    return law.G*std::pow(1.-phi,2)/(law.m*phi*(1.+phi));
  };
  const auto minus_stiffness_derivative = [&](const double phi)
  {
    return law.G*(1.-phi)*(1.+3.*phi)/(law.m*std::pow(phi*(1.+phi),2));
  };
  const std::array<double,5> phase {{.25,.70,.70,1.,1.}};
  const std::array<double,5> shear {{.04,.06,.085,.11,.16}};
  Stress plane;
  plane[0][1] = .5;
  MaxwellState parent;
  parent.cohesive_strain = shear.front()*plane;
  parent.stress[0][1] = friction + stiffness(phase.front())*shear.front();
  const dealii::QGauss<1> rule(16);
  for (unsigned int i=1; i<phase.size(); ++i)
    {
      const double phi = .5*(phase[i]+phase[i-1]);
      const double a = .5*(shear[i]+shear[i-1]);
      const double delta_phi = phase[i]-phase[i-1];
      const double delta_a = shear[i]-shear[i-1];
      const double predictor = friction + stiffness(phi)*a + law.G*(a-B*shear[i-1]);
      Stress increment;
      increment[0][1] = (predictor/B-parent.stress[0][1])/(2.*law.G);
      const auto stage = law.response(parent,increment,phi,h,plane,friction);
      const Stress endpoint = 2.*stage.cohesive_strain-parent.cohesive_strain;
      const double old_energy = law.cohesive_energy(parent.cohesive_strain,phase[i-1]);
      const double energy = law.cohesive_energy(endpoint,phase[i]);
      REQUIRE(stage.rate > 0.);
      REQUIRE(2.*(stage.cohesive_strain*plane) == Approx(a));
      REQUIRE(stage.stress[0][1] == Approx(friction + stiffness(phi)*a));
      REQUIRE(stage.driving == Approx(.5*minus_stiffness_derivative(phi)*a*a).margin(1.e-15));

      // Integrate the two conjugates independently along the path. Their
      // midpoint approximation has a finite chain-rule remainder while
      // damage evolves, exactly the term in the production work ledger.
      double spring_work = 0., released = 0.;
      for (unsigned int q=0; q<rule.size(); ++q)
        {
          const double xi = rule.point(q)[0];
          const double s = shear[i-1]+xi*delta_a;
          const double p = phase[i-1]+xi*delta_phi;
          spring_work += rule.weight(q)*stiffness(p)*s*delta_a;
          released += rule.weight(q)*.5*minus_stiffness_derivative(p)*s*s*delta_phi;
        }
      REQUIRE(std::abs(spring_work-released-(energy-old_energy)) < 3.e-15);
      const double midpoint_work = (stage.stress[0][1]-friction)*delta_a;
      const double midpoint_drive = stage.driving*delta_phi;
      const double remainder = (midpoint_work-spring_work) - (midpoint_drive-released);
      REQUIRE(std::abs(midpoint_work-midpoint_drive-remainder-(energy-old_energy)) < 3.e-15);
      if (i==2)
        REQUIRE(energy > old_energy);
      if (i==3)
        REQUIRE(released > spring_work);
      if (phase[i]==1.)
        REQUIRE(energy == 0.);
      if (phase[i-1]==1.)
        REQUIRE(std::abs(midpoint_work) < 1.e-15);
      parent = {2.*stage.stress-parent.stress,endpoint};
    }
}
