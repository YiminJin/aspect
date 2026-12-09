/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include "common.h"
#include <aspect/material_model/rheology/rate_and_state_friction.h>
#include <aspect/material_model/rheology/cohesive_maxwell.h>
#include <aspect/reconstructed_fault/material_sections.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/material_model/phase_field_fault/growth_criterion.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <iomanip>
#include <numeric>

TEST_CASE("Material sections preserve the signed work of an oblique distributed strip")
{
  using namespace aspect;
  using namespace GrowingFault;
  const MPI_Comm comm=MPI_COMM_WORLD;
  parallel::distributed::Triangulation<2> mesh(comm);
  GridGenerator::subdivided_hyper_rectangle(mesh, {2,1},Point<2>(),Point<2>(2.,1.));
  const MaterialSections geometry(mesh,comm,45.,4);
  REQUIRE(geometry.edges.size()==4);
  SectionTransfer rates(3), perturbed(3);
  double total=0., area=0., moment=0., point_work=0.;
  unsigned int active=0;
  const std::array<double,3> forces= {{2.,-3.,1.}};
  for (const auto &cell:mesh.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        const auto &rule=geometry.cells.at(cell->id());
        const auto first_shared=std::find(rule.section.begin(),rule.section.end(),1u)-rule.section.begin();
        for (unsigned int q=0; q<rule.quadrature.size(); ++q)
          {
            const auto x=cell->vertex(0)+rule.quadrature.point(q);
            const double J=rule.quadrature.weight(q); // unit squares
            const auto k=rule.section[q];
            REQUIRE(k==static_cast<unsigned int>(std::floor(x[0]+x[1])));
            total+=J;
            if (k==0)
              {
                area+=J;
                moment+=J*x[0];
              }
            if (k==1) active=1;
            // The point rate is an engineering shear rate (1/s). Its normal
            // integral over area/current arclength gives the strip rate (m/s).
            const double w = x[0] - 2.*x[1];
            const double dn = J/geometry.length(k,.1*k);
            rates.add(k,dn,w,.01);
            perturbed.add(k,dn,w+(cell->center()[0]<1. && q==first_shared?.1:0.),.01);
            point_work+=J*w*forces[k];
          }
      }
  REQUIRE(dealii::Utilities::MPI::sum(total,comm)==Approx(2.));
  REQUIRE(dealii::Utilities::MPI::sum(area,comm)==Approx(.5));
  REQUIRE(dealii::Utilities::MPI::sum(moment,comm)==Approx(1./6.));
  REQUIRE(dealii::Utilities::MPI::sum(active,comm)==std::min(2u,dealii::Utilities::MPI::n_mpi_processes(comm)));
  rates.sum(comm);
  perturbed.sum(comm);
  double strip_work=0.;
  for (unsigned int k=0; k<3; ++k) strip_work+=geometry.length(k,.1*k)*forces[k]*rates.free_rate[k];
  REQUIRE(std::abs(strip_work-dealii::Utilities::MPI::sum(point_work,comm))<1.e-13);
  const aspect::MaterialModel::Rheology::RateAndStateFriction law= {.6,.015,.02,.001,.01,1000.};
  const auto force=[&](const SectionTransfer &t)
  {
    return law.solve_strip(t.free_rate[1],t.mobility[1],10.,.0025,200.).resistance;
  };
  REQUIRE(std::abs(force(perturbed)-force(rates))>1.e-6);
  const auto positive=law.solve_strip(.1,.0003,10.,.0025,200.);
  REQUIRE(positive.rate+positive.resistance*.0003==Approx(.1));
  REQUIRE(law.solve_strip(-.1,.0003,10.,.0025,200.).rate==Approx(-positive.rate));
  REQUIRE(law.solve_strip(0.,.0003,10.,.0025,200.).resistance==0.);
  const double d=1.e-6;
  const auto plus=law.solve_strip(.1+d,.0003+d*.001,10.,.0025,200.);
  const auto minus=law.solve_strip(.1-d,.0003-d*.001,10.,.0025,200.);
  REQUIRE((plus.resistance-minus.resistance)/(2.*d)==Approx(positive.slope*(1.-.001*positive.resistance)).epsilon(1.e-8));
}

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
  const auto physical = law.response(parent, increment, phi, h, plane, f, 0., CohesiveMaxwell::ResponseMode::physical);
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
  parent.stress[0][1] = std::ldexp(1.,55);
  const double predictor = .5 * parent.stress[0][1];
  // The high part of resistance balances the predictor. The remaining
  // force is 1/8 Pa and the mobile fraction at phi=1/2 is 3/4.
  const auto stage = law.response(parent, {}, phi, h, plane, predictor, .125);
  REQUIRE(stage.stress[0][1] == predictor);
  REQUIRE(stage.slip_strain == .09375);
  REQUIRE(stage.rate == .1875);
  const auto variation = law.derivative(stage, {}, 0., h, plane, 1.);
  REQUIRE(variation.slip_strain == -.75);
  // Vary the low part of the signed resistance at fixed parent and plane.
  const double epsilon = .0625;
  const auto plus = law.response(parent, {}, phi, h, plane, predictor, .125-epsilon);
  const auto minus = law.response(parent, {}, phi, h, plane, predictor, .125+epsilon);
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
    const auto stage = law.response(parent, {}, 1., h, plane, 0., r);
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
  const double r = -1.e-20;
  const auto stage = partial.response(parent, {}, .5, h, plane, 0., r);
  CHECK(std::abs(stage.slip_strain - .375*r) <= 1.e-35);
  CHECK(stage.rate == 2.*stage.slip_strain);
  Stress direction;
  direction[0][1] = .125;
  const double dphi = .25, df = -.5, epsilon = 1.e-6;
  const auto tangent = partial.derivative(stage, direction, dphi, h, plane, df);
  const auto plus = partial.response(parent, epsilon*direction, .5+epsilon*dphi, h, plane, epsilon*df, r);
  const auto minus = partial.response(parent, -epsilon*direction, .5-epsilon*dphi, h, plane, -epsilon*df, r);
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
  const auto rational_balance = nonbinary.response(parent, {}, .25, h, plane, 0., r);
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

TEST_CASE("Prospective disk retains the locked area just below complete damage")
{
  using namespace aspect::GrowingFault;
  const double almost = 1.-std::ldexp(1.,-27);
  const std::array<double,4> phases = {{0., .5, almost, 1.}};
  for (const double phase : phases)
    {
      const long double p = phase, d = (1.L-p)*(1.L-p), n = p*(1.L+p);
      const long double locked = d/(n+d), w = locked*locked;
      const auto m = onset_moments(1.,1.,{phase,1.},1.,2.);
      const auto outside = onset_moments(1.,0.,{phase,1.},1.,2.);
      INFO("phase " << std::setprecision(17) << phase);
      REQUIRE(m[2] == static_cast<double>(n/(n+d)));
      REQUIRE(outside[2] == m[2]);
      REQUIRE(outside[8] == 0.);
      REQUIRE(outside[4] == 0.);
      REQUIRE(std::abs(m[8]-w) <= 8.*std::numeric_limits<double>::epsilon()*w);
      REQUIRE(std::abs(m[4]-4.*w) <= 8.*std::numeric_limits<double>::epsilon()*4.*w);
    }

  // Exact binary input gives C = 1/36028796616310786. The two seed-frame
  // predictors yield a resolved interior maximum with a free, zero-drag root.
  const long double locked = 1.L/36028796616310786.L;
  const double weight = locked*locked;
  auto moments = onset_moments(1.,1., {almost,1.},1.,2.);
  const auto other = onset_moments(1.,1., {almost,1.},-.5,1.);
  for (unsigned int j=0; j<moments.size(); ++j)
    moments[j] += other[j];
  const std::array<double,9> expected = {{.5,3.,2.,1.25*weight,5.*weight,1.5*weight,.5*weight,3.*weight,2.*weight}};
  for (unsigned int j=0; j<moments.size(); ++j)
    REQUIRE(std::abs(moments[j]/expected[j]-1.) < 1.e-15);
  const auto free_slip = [](const double free, const double)
  {
    return aspect::MaterialModel::Rheology::SectionRoot {free,0.,0.};
  };
  const double centered[3] = {1.125*weight,.75*weight,.5*weight};
  const std::array<double,3> angles = {{0., .25*std::atan(.8), .23}};
  for (const double beta : angles)
    {
      const auto score = candidate_onset(moments.data(),centered,free_slip,1.,beta);
      const double s = std::sin(2.*beta), c = std::cos(2.*beta);
      REQUIRE(std::abs(score.score/(weight*(1.25*s*s+3.*s*c+5.*c*c))-1.) < 1.e-15);
    }

  // At beta=0 these two shears straddle 1 Pa by 2^-28 Pa. With unit
  // mobility and impedance 2^55, the resistance rounds to 1 Pa. Only
  // the centered variance resolves the leading contribution to the score.
  const double spread = std::ldexp(1.,-28), impedance = std::ldexp(1.,55);
  moments = onset_moments(1.,1., {almost,1.},0.,1.+spread);
  const auto second = onset_moments(1.,1., {almost,1.},0.,1.-spread);
  for (unsigned int j=0; j<moments.size(); ++j)
    moments[j] += second[j];
  const auto dashpot = [impedance](const double free, const double mobility)
  {
    const double rate = free/(1.+mobility*impedance);
    return aspect::MaterialModel::Rheology::SectionRoot {rate,impedance*rate,impedance/(1.+mobility*impedance)};
  };
  const double variance[3] = {0.,0.,2.*weight *spread*spread};
  const auto score = candidate_onset(moments.data(),variance,dashpot,2.,0.);
  const double mean_excess = 1./(1.+impedance);
  const double reference = 2.*weight*(spread*spread+mean_excess*mean_excess);
  REQUIRE(score.resistance == 1.);
  REQUIRE(std::abs(score.score/reference-1.) < 1.e-15);
}

TEST_CASE("Remote shear controls the resistance inside an onset disk")
{
  using namespace aspect::GrowingFault;
  const aspect::MaterialModel::Rheology::RateAndStateFriction law= {.6,.015,.02,.001,.01,1000.};
  const auto local=onset_moments(.13,.64, {.5,1./22.},0.,0.);
  const auto remote=onset_moments(.78,0., {.5,7./29.},30.,220.);
  for (unsigned int j=3; j<remote.size(); ++j) REQUIRE(remote[j]==0.);
  auto total=local;
  for (unsigned int j=0; j<total.size(); ++j) total[j]+=remote[j];
  const double variance[3]= {};
  const double angle=.17, h=.0025, length=.21/std::cos(angle), GBh=1.e6*h/(1.+h*.01);
  const auto resistance=[&](double free,double mobility)
  {
    return law.solve_strip(free,mobility,10.,h,200.);
  };
  const auto cold=candidate_onset(local.data(),variance,resistance,GBh*length,angle);
  const auto loaded=candidate_onset(total.data(),variance,resistance,GBh*length,angle);
  REQUIRE(cold.resistance==0.);
  REQUIRE(loaded.resistance>100.);
  REQUIRE(loaded.score==Approx(.13*.64*.88*.88*loaded.resistance*loaded.resistance));
  REQUIRE(loaded.score>100.);
}

TEST_CASE("Cold creep resolves the disk traction under either loading sign")
{
  using namespace aspect::GrowingFault;
  using aspect::MaterialModel::Rheology::SectionRoot;
  const double impedance = std::ldexp(1.,58);
  const auto dashpot = [impedance](const double free_rate, const double mobility)
  {
    const double rate = free_rate / (1. + impedance * mobility);
    return SectionRoot{rate, impedance * rate, impedance / (1. + impedance * mobility)};
  };

  // Two unit areas with F = 1/2, only the first inside the disk.
  // The section mean is +/-1 Pa and M = 1/4 (m/s)/Pa. The dashpot
  // resistance rounds to +/-1 Pa, but its small rate is still resolved.
  const double scale = 4.;
  const double contrast = std::numeric_limits<double>::epsilon();
  const double centered[3] = {};
  for (const double sign : {-1., 1.})
    {
      auto moments = onset_moments(1.,1.,{.5,1./3.},0.,sign * (1. + contrast));
      const auto remote = onset_moments(1.,0.,{.5,1./3.},0.,sign * (1. - contrast));
      for (unsigned int j=0; j<moments.size(); ++j)
        moments[j] += remote[j];
      const auto score = candidate_onset(moments.data(),centered,dashpot,scale,0.);

      // The exact disk traction minus resistance is
      // sign * (contrast + 1/(1 + M*impedance)). Its score has weight 1/4.
      const double residual = contrast + 1. / (1. + .25 * impedance);
      const double expected = .25 * residual * residual;
      REQUIRE(score.resistance == sign);
      REQUIRE(std::abs(score.score / expected - 1.) < 1.e-14);
    }

  // F = 0 gives zero mobility and zero free rate. The small disk shear
  // still drives onset and exercises the centered score at zero mobility.
  const auto intact = onset_moments(1.,1., {0.,1.},1.,1.e-8);
  const auto score = candidate_onset(intact.data(),centered,dashpot,scale,0.);
  REQUIRE(score.resistance == 0.);
  REQUIRE(std::abs(score.score / 1.e-16 - 1.) < 1.e-14);
}

TEST_CASE("Cold creep has a finite condensed section tangent")
{
  using namespace aspect::GrowingFault;
  const aspect::MaterialModel::Rheology::RateAndStateFriction law= {.72,.001,0.,.001,.01,1000.};
  const double mobility=.0003;
  for (const double free :
  {
    0.,.0008,-.0008
  })
  {
    const auto root=law.solve_strip(free,mobility,10.,.0025,200.);
    // At this stiffness f = Vfree/M within 1e-306 Pa. Independently
    // invert the constant-state asinh law in extended precision.
    const long double f=free/mobility;
    const long double v=2.L*law.reference_speed*std::exp(-static_cast<long double>(law.reference_coefficient)/law.direct_effect)
                        *std::sinh(f/(200.L*law.direct_effect));
    REQUIRE(root.resistance==Approx(static_cast<double>(f)).margin(1.e-13));
    REQUIRE(std::abs(root.rate-v)<=1.e-12L*std::abs(v));
    REQUIRE(root.slope==Approx(1./mobility).epsilon(1.e-13));
  }
  const auto free=law.solve_strip(.0008,0.,10.,.0025,200.);
  REQUIRE(free.rate==.0008);
  REQUIRE(std::isfinite(free.slope));
  REQUIRE_THROWS(law.solve_strip(0.,0.,10.,.0025,200.));
}

TEST_CASE("Translated material strips preserve membership and cell measures")
{
  using namespace aspect;
  using namespace GrowingFault;
  const MPI_Comm comm=MPI_COMM_WORLD;
  parallel::distributed::Triangulation<2> mesh(comm);
  GridGenerator::subdivided_hyper_rectangle(mesh, {8,4},Point<2>(),Point<2>(2.,1.));
  const MaterialSections original(mesh,comm,30.,6);
  Tensor<1,2> shift;
  shift[0]=10000.;
  GridTools::shift(shift,mesh);
  const MaterialSections moved(mesh,comm,30.,6);
  REQUIRE(original.edges==moved.edges);
  const Point<2> seed(1.4330127018922194,.75);
  REQUIRE(std::abs(original.coordinate(seed)-moved.coordinate(seed+shift))<1.e-12);
  double area_error=0., position_error=0.;
  unsigned int count=0;
  for (const auto &cell:mesh.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        const auto &a=original.cells.at(cell->id()), &b=moved.cells.at(cell->id());
        REQUIRE(a.section==b.section);
        REQUIRE(a.quadrature.get_weights()==b.quadrature.get_weights());
        area_error=std::max(area_error,std::abs(std::accumulate(b.quadrature.get_weights().begin(),b.quadrature.get_weights().end(),0.)-1.));
        for (unsigned int q=0; q<b.quadrature.size(); ++q)
          {
            const auto physical=cell->vertex(0)+.25*b.quadrature.point(q);
            const auto reference=(cell->vertex(0)-shift)+.25*a.quadrature.point(q);
            position_error=std::max(position_error,reference.distance(physical-shift));
            ++count;
          }
      }
  for (unsigned int k=0; k+1<original.edges.size(); ++k)
    REQUIRE(original.length(k,-.147)==moved.length(k,-.147));
  area_error=dealii::Utilities::MPI::max(area_error,comm);
  position_error=dealii::Utilities::MPI::max(position_error,comm);
  REQUIRE(dealii::Utilities::MPI::sum(count,comm)==4968);
  REQUIRE(area_error<1.e-12);
  REQUIRE(position_error<1.e-12);
  if (dealii::Utilities::MPI::this_mpi_process(comm)==0)
    std::cout<<"Translated strip maximum normalized area error "<<area_error<<", physical position error "<<position_error<<" m\n";
}

TEST_CASE("Bent fault graph locates material stations before clipping pressure segments")
{
  using namespace aspect;
  const MPI_Comm comm=MPI_COMM_WORLD;
  parallel::distributed::Triangulation<2> mesh(comm);
  GridGenerator::subdivided_hyper_rectangle(mesh, {4,2},Point<2>(),Point<2>(2.,1.));
  const GrowingFault::MaterialSections strips(mesh,comm,0.,4);
  const Point<2> tip(.9,.5);
  const std::vector<double> angles= {0.,0.,std::atan(.5),std::atan(1.)};
  const std::vector<unsigned int> formed= {1,1,1,1};
  const auto graph=strips.accepted_graph(tip,angles,formed);
  REQUIRE(graph.at(1.25).distance(Point<2>(1.25,.675))<1.e-14);
  REQUIRE(graph.at(1.75).distance(Point<2>(1.75,1.175))<1.e-14);
  // Last strip starts at (1.5,.925); the rising fault reaches the top at 1.575.
  const auto pressures=strips.pressure_stations(tip,Point<2>(2.,1.),angles,formed);
  REQUIRE(pressures.back().distance(Point<2>(1.5375,.9625))<1.e-14);
}

TEST_CASE("Growing granite friction selects the slip-admissible stage-aged root")
{
  using namespace aspect::MaterialModel::Rheology;
  const RateAndStateFriction law{.75, .0137, .0156, 1.e-6, 1.e-6, 4.2031734e6};
  constexpr double h = .00125/2, parent = 1., pressure = 70.e6, mobility = 5.e-9;
  constexpr double budget = .1, cap = budget*1.e-6/(2*h), target = 56.e6*mobility;

  // Independent magnitude residual, using the steady-state form of the aging
  // solution and direct asinh in extended precision. The second and third
  // unrestricted roots lie beyond the maximum admissible speed.
  const auto traction = [&](const long double v)
  {
    if (v == 0.) return 0.L;
    const long double decay = std::exp(-v*h/law.slip_distance);
    const long double theta = parent*decay + law.slip_distance/v*(1.L-decay);
    const long double coefficient = law.reference_coefficient +
                                    law.evolution_effect*std::log(theta*law.reference_speed/law.slip_distance);
    return pressure*law.direct_effect*std::asinh(v/(2*law.reference_speed)*std::exp(coefficient/law.direct_effect)) +
           law.damping*v;
  };
  const auto bisect = [&](const double free, long double lo, long double hi)
  {
    const auto residual = [&](long double v) { return v + mobility*traction(v) - std::abs(free); };
    const bool increasing = residual(lo) < 0.;
    REQUIRE(increasing != (residual(hi) < 0.));
    for (unsigned int i = 0; i < 90; ++i)
      {
        const long double mid = .5L*(lo+hi);
        if ((residual(mid) < 0.) == increasing)
          lo = mid;
        else
          hi = mid;
      }
    return std::copysign(.5L*(lo+hi),free);
  };
  const double first = bisect(target,0.,cap);
  REQUIRE(first == Approx(.0000391915596).epsilon(1.e-9));
  REQUIRE(bisect(target,.010,.013) == Approx(.0117570913143).epsilon(1.e-9));
  REQUIRE(bisect(target,.020,.027) == Approx(.0236513798664).epsilon(1.e-9));

  for (const auto solver : {GrowingRSFSolver::safeguarded_newton,GrowingRSFSolver::lagged_state})
    {
      StripSolveWork work;
      for (const double sign : {-1.,1.})
        {
          const double free = sign * target;
          const auto root = law.solve_strip(free,mobility,parent,h,pressure,solver,budget,&work);
          REQUIRE(std::abs(root.rate/(sign*first)-1.) < 1.e-11);
          REQUIRE(root.resistance == Approx(double(sign*traction(first))).epsilon(1.e-13));
          for (const double d : {1.e-6,3.e-7,1.e-7})
            {
              // Re-solve the perturbed equation at unchanged mobility and parent.
              const auto resistance_at = [&](double u)
              {
                return std::copysign(traction(std::abs(bisect(u,0.,cap))),u);
              };
              const double fd = (resistance_at(free+d)-resistance_at(free-d))/(2*d);
              REQUIRE(std::abs(root.slope/fd-1.) < 1.e-8);
              const double fixed = law.resistance(std::abs(root.rate),law.advance_age(first,parent,h),pressure).speed_derivative;
              REQUIRE(std::abs((fixed/(1.+mobility*fixed))/fd-1.) > 2.e-4);
            }
        }
      REQUIRE(work.evaluations > 0);
      REQUIRE((work.refreshes != 0) == (solver == GrowingRSFSolver::lagged_state));
      REQUIRE(work.fallbacks == 0);
      REQUIRE_THROWS_AS(law.solve_strip(57.e6*mobility,mobility,parent,h,pressure,solver,budget), ExcInadmissibleStrip);
      const double at_cap = cap+mobility*traction(cap);
      REQUIRE(law.solve_strip(at_cap,mobility,parent,h,pressure,solver,budget).rate == cap);
      REQUIRE(law.solve_strip(0.,mobility,parent,h,pressure,solver,budget).rate == 0.);
      REQUIRE(law.solve_strip(-cap/2,0.,parent,h,pressure,solver,budget).rate == -cap/2);
      REQUIRE_THROWS_AS(law.solve_strip(2*cap,0.,parent,h,pressure,solver,budget), ExcInadmissibleStrip);
      // A shorter interval retries from the original age and admits the 57 MPa root.
      const auto retry = law.solve_strip(57.e6*mobility,mobility,parent,h/4,pressure,solver,budget);
      REQUIRE(retry.rate > cap);
      REQUIRE(retry.rate < 4*cap);

      // The global damping certificate admits this cold-creep case even
      // without a slip cap; both methods must preserve the small signed rate.
      const RateAndStateFriction cold{.72,.001,0.,.001,.01,1000.};
      const auto locked = cold.solve_strip(-.0008,.0003,10.,.0025,200.,solver);
      const long double v = 2.L*cold.reference_speed*std::exp(-static_cast<long double>(cold.reference_coefficient)/cold.direct_effect)
                            *std::sinh(-.0008L/.0003L/(200*cold.direct_effect));
      REQUIRE(std::abs(locked.rate/v-1.) < 1.e-12);
      REQUIRE(locked.slope == Approx(1./.0003).epsilon(1.e-13));
      const auto other_budget = law.solve_strip(target,mobility,parent,h,pressure,solver,.075);
      REQUIRE(other_budget.rate == Approx(first).epsilon(1.e-10));
      REQUIRE_THROWS_AS(law.solve_strip(target,mobility,parent,h,pressure,solver,2.), ExcInadmissibleStrip);
      REQUIRE_THROWS_AS(law.solve_strip(target,mobility,parent,h,pressure,solver), ExcInadmissibleStrip);
    }
}
