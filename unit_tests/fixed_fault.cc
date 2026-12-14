/*
  This file is part of ASPECT, distributed under the GNU General Public
  License version 2 or later. See the file LICENSE for details.
*/
#include "common.h"
#include <aspect/adiabatic_conditions/interface.h>
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/material_model/rheology/fault_maxwell.h>
#include <aspect/material_model/rheology/friction_normal_stress.h>
#include <aspect/material_model/rheology/rate_and_state_friction.h>
#include <aspect/reconstructed_fault/material_fault_trace.h>
#include <aspect/reconstructed_fault/nodal_cohesive_transfer.h>
#include <aspect/simulator.h>
#include <aspect/simulator/solver/fault_newton.h>
#include <aspect/simulator/solver/fault_stokes_coupling.h>

TEST_CASE("Balanced mature slip produces exactly zero projected stress at plate speed")
{
  const double plate_speed = 1.e-9, chi = .025, viscosity = 1.e16;
  // These coordinates expose one-ulp errors in the weighted sum with either
  // ordering of fused multiply-adds as well as with separate products.
  aspect::FaultPhaseProfile<2>::Sample point {{{1,0.},true},chi,plate_speed};
  dealii::SymmetricTensor<2,2> plane;
  plane[0][1] = .5;
  std::vector<double> rates = {4.*plate_speed,plate_speed,plate_speed};
  const auto stress = [&]()
  {
    return aspect::FaultStokesCoupling<2>::projected_slip_stress(point,plane,viscosity,rates);
  };
  const std::array<double,3> coordinates = {{.0003,.4712,.03}};
  for (const double xi : coordinates)
    {
      point.foot.xi = xi;
      REQUIRE(point.rate(rates) == plate_speed);
      REQUIRE(stress().norm() == 0.);
    }

  point.foot.xi = .03;
  rates[2] = 2.*plate_speed;
  const double shear = -viscosity*chi*.03*plate_speed;
  REQUIRE(std::abs(stress()[0][1]-shear) < 1.e-14*std::abs(shear));
}

TEST_CASE("Mature section support and relative force scale")
{
  using Coupling = aspect::FaultStokesCoupling<2>;
  using namespace aspect::MaterialModel::Rheology;
  class ConstantResistance : public FaultResistance
  {
    public:
      explicit ConstantResistance(const double value) : value(value) {}
      std::string name() const override
      {
        return "constant";
      }
      std::vector<double> parameters() const override
      {
        return {value};
      }
      FaultTraction at_speed(unsigned int, double, double, double) const override
      {
        return {value,0.,0.,{{0.,0.}}};
      }
    private:
      const double value;
  };

  const auto comm = MPI_COMM_WORLD;
  const auto rank = dealii::Utilities::MPI::this_mpi_process(comm);
  const auto ranks = dealii::Utilities::MPI::n_mpi_processes(comm);
  constexpr double tolerance = 32.*std::numeric_limits<double>::epsilon();
  // Unit segment and transverse width. The two Gauss points integrate
  // N_i and N_i N_j exactly. Test split ownership and an empty rank.
  const bool split_points[] = {false,true};
  for (const bool split : split_points)
    {
      if (split && ranks==1)
        continue;
      struct Trial
      {
        double drive, resistance, speed, reference, chi;
        double force, scale;
      };
      const Trial trials[] =
      {
        // D, T (Pa), V, V_ref (m/s), chi (1/m), R and S (Pa m).
        {2.,1.,1.,0.,1.,0.,1.},
        {2.,.5,1.,0.,1.,.25,1.},
        {0.,0.,1.,1.,1.,0.,0.},
        {0.,0.,2.,1.,1.,-.5,0.},
        {0.,0.,1.,1.,0.,0.,0.},
        {1.e-18,0.,1.,1.,1.,5.e-19,5.e-19}
      };
      for (const auto &trial : trials)
        {
          CAPTURE(split, trial.drive, trial.resistance, trial.speed, trial.chi);
          const ConstantResistance law(trial.resistance);
          const std::vector<double> rates(2,trial.speed);
          std::vector<Coupling::BulkPoint> points;
          for (unsigned int q=0; q<2; ++q)
            if (rank==(split ? q : 0))
              {
                const double xi = .5*(1.+(2.*q-1.)/std::sqrt(3.));
                points.push_back({{{{0,xi},true},trial.chi,trial.reference},.5,trial.drive,1.,1.});
              }
          Coupling::SectionBalance rows(2);
          for (const auto &point : points)
            rows.add_point(point,rates,law,.5);
          std::ostringstream message;
          try
            {
              rows.sum(comm,points);
            }
          catch (const dealii::ExceptionBase &error)
            {
              error.print_info(message);
            }
          const std::string diagnostic = message.str();

          const auto first = rows.rate_tangent({1.,0.});
          const auto second = rows.rate_tangent({0.,1.});
          // For chi = 1/m and kappa = 1 Pa s the integrals of N_i^2
          // and N_0 N_1 are 1/3 and 1/6. With zero chi the matrix vanishes.
          const double diagonal = trial.chi==0. ? 0. : 1./3.;
          const double off_diagonal = trial.chi==0. ? 0. : 1./6.;
          const double determinant = first[0]*second[1]-first[1]*second[0];
          CHECK(std::abs(determinant-(trial.chi==0. ? 0. : 1./12.)) <= tolerance);
          for (unsigned int i=0; i<2; ++i)
            {
              CHECK(std::abs(first[i]-(i==0 ? diagonal : off_diagonal)) <= tolerance);
              CHECK(std::abs(second[i]-(i==1 ? diagonal : off_diagonal)) <= tolerance);
              // Scale nonzero expectations themselves, including 5e-19 Pa m.
              CHECK(std::abs(rows.residual[i]-trial.force) <= tolerance*(trial.force==0. ? 1. : std::abs(trial.force)));
              CHECK(std::abs(rows.scale[i]-trial.scale) <= tolerance*(trial.scale==0. ? 1. : trial.scale));
              if (trial.scale>0.)
                CHECK(std::abs(std::abs(rows.residual[i])/rows.scale[i]-trial.force/trial.scale) <= tolerance);
            }
          if (trial.scale>0.)
            CHECK(diagnostic.empty());
          else
            {
              CHECK_THAT(diagnostic,Contains("material vertex 0"));
              CHECK_THAT(diagnostic,Contains("S=0 Pa m"));
              if (trial.chi==0.)
                {
                  CHECK_THAT(diagnostic,Contains("no resolved bulk support"));
                  CHECK_THAT(diagnostic,Contains("M=0 m"));
                }
              else
                {
                  CHECK_THAT(diagnostic,Contains("zero force scale"));
                  CHECK_THAT(diagnostic,Contains("M=0.5 m"));
                  CHECK_THAT(diagnostic,Contains(trial.force==0. ? "R=0 Pa m" : "R=-0.5 Pa m"));
                }
            }
        }
    }

  // Even one bad sample on the last rank invalidates the replicated rows.
  // Neither a negative basis weight nor a NaN may masquerade as no support.
  const ConstantResistance law(1.);
  const std::vector<double> rates = {1.,1.,1.};
  const auto assemble = [&](const Coupling::BulkPoint &sample)
  {
    Coupling::SectionBalance rows(3);
    const std::vector<Coupling::BulkPoint> points = {sample};
    rows.add_point(sample,rates,law,.5);
    rows.sum(comm,points);
  };
  Coupling::BulkPoint point = {{{{0,.5},true},1.,0.},1.,2.,1.,1.};
  // Only the first segment participates. Its single center gives a singular
  // two-by-two submatrix, but both vertices have positive support.
  REQUIRE_THROWS_WITH(assemble(point),Contains("material vertex 2") && Contains("no resolved bulk support"));
  const double invalid_volumes[] = {-1.,std::numeric_limits<double>::quiet_NaN()};
  for (const double invalid : invalid_volumes)
    {
      if (rank==ranks-1)
        point.volume = invalid;
      REQUIRE_THROWS_WITH(assemble(point),Contains("Invalid fault section quadrature weight"));
    }
  point.volume = 1.;
  if (rank==ranks-1)
    point.transfer.foot.xi = 1.5;
  REQUIRE_THROWS_WITH(assemble(point),Contains("Invalid fault section quadrature weight"));
  point.transfer.foot.xi = .5;
  if (rank==ranks-1)
    point.driving_shear = std::numeric_limits<double>::quiet_NaN();
  REQUIRE_THROWS_WITH(assemble(point),Contains("Nonfinite fault force balance"));
}

TEST_CASE("Finite cohesive layers retain shear that is invisible to the section slip")
{
  using namespace aspect::GrowingFault;
  // Two 1 m layers. H = (1,3), B = .8, kappa = 2 Pa s, unit impedance.
  const CohesiveMaxwell law
  {
    10.,10.,1.
  };
  using Stage = aspect::MaterialModel::Rheology::MaxwellStageCoefficients;
  Stress plane;
  plane[0][1] = .5;
  Stress oblique = .02*plane;
  oblique[0][0] = .03;
  oblique[1][1] = -.03;
  CHECK(std::abs(law.cohesive_energy(oblique,.5)-10.*(.0002+.0018)/3.) < 1.e-10);

  struct Patch
  {
    double parent[2], gradient[2], rate[2], shear[2];
    double speed, work, excess;
  };
  const Patch patches[] =
  {
    // Compatible wall motion, imposed shear jump, incompatible history.
    {{.005,.015}, {.100,.200}, {.050,.150}, {.340,.340}, .200,.051,0.},
    {{.005,.015}, {.074,.226}, {.036,.168}, {.316,.356}, .204,.05192,.00024},
    {{.006,.014}, {.096,.204}, {.046,.154}, {.340,.340}, .200,.051,1./150000}
  };
  for (const auto &patch : patches)
    {
      double speed = 0., work = 0., stored = 0., recoverable_slip = 0.;
      for (unsigned int i=0; i<2; ++i)
        {
          const double phase = i==0 ? 1./3. : .5;
          const MaxwellState old
          {
            .60*plane,patch.parent[i]*plane
          };
          const auto point = law.response(old,.25*patch.gradient[i]*plane,phase,.25,plane,patch.speed);
          const auto end = Stage::endpoint(old.cohesive_strain,point.cohesive_strain);
          const auto stress = Stage::endpoint(old.stress,point.stress);
          CHECK(std::abs(stress*plane-(2.*patch.shear[i]-.3)) < 1.e-10);
          const double a = 2.*(end*plane);
          CHECK(std::abs(point.rate-patch.rate[i]) < 1.e-10);
          CHECK(std::abs(point.stress*plane-patch.shear[i]) < 1.e-10);
          CHECK(std::abs(a-(1.6*(patch.parent[i]+.25*patch.rate[i])-patch.parent[i])) < 1.e-10);
          CHECK(std::abs(law.cohesive_energy(end,phase)-5.*a*a/(1.+2.*i)) < 1.e-10);
          speed += point.rate;
          work += .5*(point.stress*plane)*patch.gradient[i];
          stored += law.cohesive_energy(end,phase);
          recoverable_slip += a;
        }
      // Total work includes the internal traction at the moving interface.
      CHECK(std::abs(speed-patch.speed) < 1.e-10);
      CHECK(std::abs(work-patch.work) < 1.e-10);
      CHECK(std::abs(stored-10.*recoverable_slip*recoverable_slip/8.-patch.excess) < 1.e-10);
    }
}

TEST_CASE("Cohesive and mature sections pair friction with the same physical area")
{
  using namespace aspect;
  using namespace aspect::GrowingFault;
  using namespace aspect::MaterialModel::Rheology;
  using Coupling = FaultStokesCoupling<2>;
  class UnitDashpot : public FaultResistance
  {
    public:
      std::string name() const override
      {
        return "unit dashpot";
      }
      std::vector<double> parameters() const override
      {
        return {1.};
      }
      FaultTraction at_speed(unsigned int, double, double speed, double) const override
      {
        return {speed,1.,0.};
      }
  };
  const UnitDashpot resistance;
  const CohesiveMaxwell law
  {
    10.,10.,1.
  };
  const std::vector<Point<2>> vertices = {{0.,1.},{1.,1.}};
  MaterialFaultTrace<2> curve, spanning;
  curve.initialize({-1.,0.}, {3.,2.},vertices,.1,1.,true);
  spanning.initialize({0.,0.}, {1.,2.},vertices,.1,1.);
  const auto plane = PrescribedCohesiveCurve::plane(curve);
  FaultPhaseProfile<2> profile(spanning);
  profile.restore_completed_integrals(1., {4.,4.});

  // Same unit segment, two unit thicknesses, no lift. Each MPI owner
  // contributes its layer to both operators. The line mass is replicated.
  struct Sample
  {
    Point<2> x;
    double area, phase, gradient, parent;
  };
  const auto comm = MPI_COMM_WORLD;
  const auto rank = dealii::Utilities::MPI::this_mpi_process(comm);
  const auto ranks = dealii::Utilities::MPI::n_mpi_processes(comm);
  const QGauss<1> rule(2);
  std::vector<Sample> samples;
  for (unsigned int i=0; i<2; ++i)
    if (i%ranks == rank)
      for (unsigned int j=0; j<rule.size(); ++j)
        {
          const Sample layer =
          {
            {rule.point(j)[0],i+.5},rule.weight(j),
            i==0 ? 1./3. : .5,
            i==0 ? .074 : .226,
            i==0 ? .005 : .015
          };
          samples.push_back(layer);
        }
  if (ranks<=2)
    CHECK(!samples.empty());

  // Integral of the square of the affine speed, independent of the
  // assembled mass. A lumped pairing must fail for nonconstant V.
  const auto check_power = [&](const double left, const double right, const double local)
  {
    const double exact = (left*left+left*right+right*right)/3.;
    CHECK(std::abs(dealii::Utilities::MPI::sum(local,comm)-exact) < 1.e-10);
    if (std::abs(left-right)>.01)
      CHECK(std::abs(.5*(left*left+right*right)-exact) > 1.e-5);
  };
  // Adding 1.3*d to both gradients increases integrated q by d
  // for this forced patch. The last case reverses the signed line rate.
  const double slopes[] = {0.,.18,.42};
  for (const double slope : slopes)
    {
      const auto response = [&](const Sample &point, const double traction)
      {
        const double gradient = point.gradient+1.3*slope*(2.*point.x[0]-1.);
        return law.response({.60*plane,point.parent*plane},.25*gradient*plane,point.phase,.25,plane,traction);
      };
      NodalCohesiveTransfer transfer(curve);
      for (const auto &point : samples)
        {
          const auto free = response(point,0.);
          transfer.add(curve.project(point.x),point.area,free.rate,free.fraction/2.);
        }
      transfer.sum(comm);
      dealii::Vector<double> rates(2);
      transfer.inverse_rate_operator(1.).vmult(rates,transfer.load);
      CHECK(std::abs(rates[0]-(.204-slope)) < 1.e-10);
      CHECK(std::abs(rates[1]-(.204+slope)) < 1.e-10);
      double power = 0.;
      for (const auto &point : samples)
        {
          const double f = curve.project(point.x).interpolate(rates[0],rates[1]);
          const auto stage = response(point,f);
          power += point.area*f*stage.rate;
          if (slope==.18 && point.x[0]<.5 && point.x[1]<1.)
            CHECK(stage.rate<0.);
        }
      check_power(rates[0],rates[1],power);
    }

  // Separately initialized mature fault. The forced solution has
  // q=(.06875,.20625) and t=(.245,.285), without a spring.
  std::vector<Coupling::BulkPoint> points;
  for (const auto &point : samples)
    points.push_back({profile.sample(point.x,point.phase),point.area,point.x[1]<1. ? .3825 : .6975,1.,2.});
  const auto balance = [&](const std::vector<double> &rates)
  {
    double power = 0.;
    Coupling::SectionBalance rows(2);
    for (const auto &point : points)
      {
        const auto traction = rows.add_point(point,rates,resistance,.25);
        const double speed = point.transfer.rate(rates);
        const double q = profile.slip_gradient(point.transfer,speed)[0][1];
        power += point.volume*traction.value().traction*q;
      }
    rows.sum(comm,points);
    check_power(rates[0],rates[1],power);
    return rows;
  };
  for (const auto &point : points)
    {
      const bool lower = point.driving_shear<.5;
      const double q = profile.slip_gradient(point.transfer,.275)[0][1];
      CHECK(std::abs(q-(lower ? .06875 : .20625)) < 1.e-10);
      CHECK(std::abs(point.mechanical_shear(.275)-(lower ? .245 : .285)) < 1.e-10);
    }
  const auto equilibrium = balance({.275,.275});
  for (const double force : equilibrium.residual)
    CHECK(std::abs(force) < 1.e-10);
  balance({.024,.384});
  // Hold the left vertex. The right force vanishes, the left is a
  // reaction. Differentiate both original rows also at an unsolved trial.
  const auto held = balance({.235,.295});
  CHECK(std::abs(held.residual[0]-.0225) < 1.e-10);
  CHECK(std::abs(held.residual[1]) < 1.e-10);
  const auto trial = balance({.235,.265});
  CHECK(std::abs(trial.residual[1]) > .01);
  const auto action = trial.rate_tangent({-.4,.7});
  const double steps[] = {1./64,1./256,1./1024};
  for (const double step : steps)
    {
      const auto plus = balance({.235-.4*step,.265+.7*step});
      const auto minus = balance({.235+.4*step,.265-.7*step});
      for (unsigned int i=0; i<2; ++i)
        CHECK(std::abs(action[i]+(plus.residual[i]-minus.residual[i])/(2.*step)) < 1.e-10);
    }
}

TEST_CASE("Fault Newton tests absolute errors independently of trial ranking")
{
  using aspect::FaultNewton::ConvergenceTest;
  const double epsilon = std::numeric_limits<double>::epsilon();
  const auto exact = ConvergenceTest {{0., 0.}, {2., 2.}};
  const auto small = ConvergenceTest {{epsilon, 0.}, {0., 2.}};
  const auto invalid = ConvergenceTest {{0., 1.}, {std::numeric_limits<double>::quiet_NaN(), 2.}};
  CHECK(exact.converged());
  CHECK_FALSE(small.converged());
  CHECK(small.merit() == exact.merit());
  CHECK_FALSE(invalid.converged());
  CHECK(invalid.merit() == std::numeric_limits<double>::infinity());
}

TEST_CASE("Fault Newton keeps both errors of the selected trial")
{
  using namespace aspect::FaultNewton;
  // The first direction qualifies at a quarter step. A second valid
  // direction has smaller bulk error but larger section error. Its trial
  // overwrites scratch storage, so retaining only the last test is wrong.
  double retained = 0., trial = 0., saved = 0.;
  unsigned int direction = 0, evaluations = 0, backtracks = 0;
  std::vector<double> primary, secondary;
  Callbacks callbacks;
  callbacks.evaluate_initial = [&](bool)
  {
    ++evaluations;
    return ConvergenceTest {{8.,1.}, {8.,1.}};
  };
  callbacks.report_iteration = [&](const unsigned int iteration, const ConvergenceTest &test)
  {
    CHECK(iteration == primary.size());
    CHECK(test.mechanics.error == 8.-retained);
    primary.push_back(test.mechanics.error);
    secondary.push_back(test.secondary.error);
  };
  callbacks.compute_direction = [&](const unsigned int index)
  {
    direction = index;
    return true;
  };
  callbacks.evaluate_trial = [&](const double fraction) -> std::optional<ConvergenceTest>
  {
    if (retained == 6.5)
      {
        trial = 8.;
        return ConvergenceTest {{0.,1.}, {0.,1.}};
      }
    if (direction == 1)
      {
        trial = 7.;
        return ConvergenceTest {{1.,1.}, {3.,1.}};
      }
    trial = 26.*fraction;
    if (trial > 8.)
      return std::nullopt;
    return ConvergenceTest {{1.5,1.}, {2.,1.}};
  };
  callbacks.save_best_trial = [&]()
  {
    saved = trial;
  };
  callbacks.install_next_iterate = [&]()
  {
    retained = saved;
  };
  CHECK(iterate(2, {2,2,false}, callbacks, backtracks) == 2);
  CHECK(backtracks == 2);
  CHECK(primary == std::vector<double>({8.,1.5,0.}));
  CHECK(secondary == std::vector<double>({8.,2.,0.}));
  CHECK(evaluations == 1);
}

TEST_CASE("Fault Newton line search at its last permitted fraction")
{
  using namespace aspect::FaultNewton;
  // The physical merit exactly meets the Armijo threshold at the smallest
  // admissible fraction. All larger fractions give inadmissible states.
  const auto check = [](const Search search)
  {
    double state = 2., trial = 0.;
    unsigned int evaluations = 0, installed = 0, backtracks = 0;
    Callbacks callbacks;
    callbacks.evaluate_initial = [&](bool)
    {
      return ConvergenceTest {{state, 1.}, {0., 1.}};
    };
    callbacks.compute_direction = [](unsigned int)
    {
      return true;
    };
    callbacks.evaluate_trial = [&](const double alpha) -> std::optional<ConvergenceTest>
    {
      ++evaluations;
      if (!installed && alpha > std::ldexp(1., -static_cast<int>(search.max_halvings)))
        return std::nullopt;
      trial = installed ? 0. : state * (1. - 1.e-4 * alpha);
      return ConvergenceTest {{trial, 1.}, {0., 1.}};
    };
    callbacks.install_next_iterate = [&]()
    {
      state = trial;
      ++installed;
    };
    if (search.inclusive_decrease)
      {
        CHECK(iterate(2, search, callbacks, backtracks) == 2);
        CHECK(installed == 2);
        CHECK(state == 0.);
        CHECK(evaluations == search.max_halvings + 2);
      }
    else
      {
        CHECK_THROWS_AS(iterate(2, search, callbacks, backtracks), aspect::ExcNonlinearSolverNoConvergence);
        CHECK(installed == 0);
        CHECK(state == 2.);
        CHECK(evaluations == search.max_halvings + 1);
      }
    CHECK(backtracks == search.max_halvings);
  };
  check({24, 1, true});
  check({12, 1, false});
}

TEST_CASE("Fault Newton retains the current fields until a trial qualifies")
{
  using namespace aspect::FaultNewton;
  double field = 4., increment = -7., trial = 0., saved = 0.;
  unsigned int max_corrections = 1, backtracks = 0;
  std::vector<unsigned int> directions;
  std::vector<double> trials, installed;
  std::vector<bool> requested_jacobians;
  Callbacks callbacks;
  callbacks.evaluate_initial = [&](const bool can_correct)
  {
    CHECK(can_correct == (max_corrections > 0));
    requested_jacobians.push_back(can_correct);
    return ConvergenceTest {{field, 1.}, {0., 1.}};
  };
  callbacks.compute_direction = [&](const unsigned int index)
  {
    directions.push_back(index);
    return true;
  };
  callbacks.evaluate_trial = [&](const double fraction) -> std::optional<ConvergenceTest>
  {
    trial = field + fraction * increment;
    trials.push_back(trial);
    if (trial < 0.)
      return std::nullopt;
    return ConvergenceTest {{trial, 1.}, {0., 1.}};
  };
  callbacks.save_best_trial = [&]()
  {
    saved = trial;
  };
  callbacks.install_next_iterate = [&]()
  {
    field = saved;
    installed.push_back(field);
  };

  const Search search
  {
    2, 1, true
  };
  SECTION("An equilibrated initial field needs no correction")
  {
    field = 1.;
    CHECK(iterate(max_corrections, search, callbacks, backtracks) == 0);
    CHECK(directions.empty());
    CHECK(trials.empty());
    CHECK(installed.empty());
    CHECK(backtracks == 0);
  }
  SECTION("The half step reaches equilibrium on the last correction")
  {
    CHECK(iterate(max_corrections, search, callbacks, backtracks) == 1);
    CHECK(directions.size() == 1);
    CHECK(trials == std::vector<double>({-3., .5}));
    CHECK(installed == std::vector<double>({.5}));
    CHECK(backtracks == 1);
  }
  SECTION("A finite full trial increases the error and the half step passes")
  {
    callbacks.evaluate_trial = [&](const double fraction) -> std::optional<ConvergenceTest>
    {
      CHECK(field == 4.);
      trials.push_back(fraction);
      trial = fraction == 1. ? 6. : .8;
      return ConvergenceTest {{trial, 1.}, {0., 1.}};
    };
    CHECK(iterate(max_corrections, {12, 2, false}, callbacks, backtracks) == 1);
    CHECK(directions == std::vector<unsigned int>({0}));
    CHECK(trials == std::vector<double>({1., .5}));
    CHECK(backtracks == 1);
    CHECK(installed == std::vector<double>({.8}));
    CHECK(requested_jacobians == std::vector<bool>({true}));
  }
  SECTION("Exhausting all fractions preserves the retained field")
  {
    increment = -20.;
    CHECK_THROWS_AS(iterate(max_corrections, search, callbacks, backtracks), aspect::ExcNonlinearSolverNoConvergence);
    CHECK(trials == std::vector<double>({-16., -6., -1.}));
    CHECK(installed.empty());
    CHECK(field == 4.);
    CHECK(backtracks == 2);
  }
  SECTION("A correction beyond the budget is never attempted")
  {
    increment = -1.;
    CHECK_THROWS_AS(iterate(max_corrections, search, callbacks, backtracks), aspect::ExcNonlinearSolverNoConvergence);
    CHECK(directions.size() == 1);
    CHECK(installed == std::vector<double>({3.}));
    CHECK(backtracks == 0);
  }
  SECTION("An unavailable direction leaves the alternative eligible")
  {
    callbacks.compute_direction = [&](const unsigned int index)
    {
      directions.push_back(index);
      return index == 1;
    };
    CHECK(iterate(max_corrections, {12, 2, false}, callbacks, backtracks) == 1);
    CHECK(directions == std::vector<unsigned int>({0, 1}));
    CHECK(installed == std::vector<double>({.5}));
    CHECK(backtracks == 1);
  }
  SECTION("A qualifying half step skips the alternative even before convergence")
  {
    max_corrections = 2;
    increment = -5.;
    callbacks.compute_direction = [&](const unsigned int index)
    {
      directions.push_back(index);
      if (!installed.empty())
        increment = -field;
      return true;
    };
    CHECK(iterate(max_corrections, {12, 2, false}, callbacks, backtracks) == 2);
    CHECK(directions == std::vector<unsigned int>({0, 0}));
    CHECK(installed == std::vector<double>({1.5, 0.}));
    CHECK(backtracks == 1);
  }
  SECTION("Exhausting the alternative preserves the qualifying quarter step")
  {
    max_corrections = 2;
    field = 8.;
    callbacks.compute_direction = [&](const unsigned int index)
    {
      directions.push_back(index);
      increment = installed.empty() ? (index == 0 ? -24. : -40.) : -field;
      return true;
    };
    CHECK(iterate(max_corrections, {2, 2, false}, callbacks, backtracks) == 2);
    CHECK(directions == std::vector<unsigned int>({0, 1, 0}));
    CHECK(trials == std::vector<double>({-16., -4., 2., -32., -12., -2., 0.}));
    CHECK(installed == std::vector<double>({2., 0.}));
    CHECK(backtracks == 4);
  }
  SECTION("Compare the first qualifying quarter step with a second direction")
  {
    double alternative = 0., expected = 0.;
    SECTION("A worse alternative leaves the saved quarter step intact")
    {
      alternative = -5.;
      expected = 2.;
    }
    SECTION("A better alternative replaces the saved quarter step")
    {
      alternative = -6.5;
      expected = 1.5;
    }

    max_corrections = 2;
    field = 8.;
    callbacks.compute_direction = [&](const unsigned int index)
    {
      directions.push_back(index);
      // The first direction overshoots the admissible interval twice.
      // The next correction must start from the selected field.
      if (installed.empty())
        increment = index == 0 ? -24. : alternative;
      else
        increment = -field;
      return true;
    };
    CHECK(iterate(max_corrections, {12, 2, false}, callbacks, backtracks) == 2);
    CHECK(directions == std::vector<unsigned int>({0, 1, 0}));
    CHECK(trials == std::vector<double>({-16., -4., 2., 8.+alternative, 0.}));
    CHECK(installed == std::vector<double>({expected, 0.}));
    CHECK(backtracks == 2);
  }
}

TEST_CASE("Mature midpoint Maxwell shear, slip sign and temporal order")
{
  using namespace aspect::MaterialModel::Rheology;
  // All times in seconds, stress in Pa. P=sym(e_x x e_y), so that a
  // positive engineering slip rate subtracts half its value from D_xy.
  constexpr double modulus = 6., viscosity = 12., initial_shear = 9.;
  dealii::SymmetricTensor<2,2> plane;
  plane[0][1] = .5;
  const auto advance = [&](const double parent, const double dt,
                           const double strain_rate_xy, const double slip_rate)
  {
    const MaxwellStageCoefficients weights
    {
      modulus,viscosity,.5*dt
    };
    const FaultMaxwellStress response
    {
      weights.stage_viscosity()
    };
    dealii::SymmetricTensor<2,2> reference, deformation;
    reference[0][1] = weights.parent_weight()*parent;
    deformation[0][1] = strain_rate_xy;
    const auto trial = response.trial_stress(reference,deformation);
    const double stage = response.stress_after_slip(trial,plane,slip_rate)[0][1];
    return std::make_pair(stage,weights.endpoint(parent,stage));
  };
  const double relaxation_time = viscosity/modulus;
  const auto decay = advance(initial_shear,relaxation_time,0.,0.);
  REQUIRE(decay.first == Approx(6.).epsilon(0.).margin(1.e-13));
  REQUIRE(decay.second == Approx(3.).epsilon(0.).margin(1.e-13));
  // D_xy=.125-.75/2=-.25 per second. The equilibrium shear for this
  // constant forcing is -6 Pa. Opposite slip sense gives +12 Pa instead.
  const auto driven = advance(initial_shear,relaxation_time,.125,.75);
  REQUIRE(driven.first == Approx(4.).epsilon(0.).margin(1.e-13));
  REQUIRE(driven.second == Approx(-1.).epsilon(0.).margin(1.e-13));
  const auto reversed = advance(initial_shear,relaxation_time,.125,-.75);
  REQUIRE(reversed.first == Approx(10.).epsilon(0.).margin(1.e-13));
  REQUIRE(reversed.second == Approx(11.).epsilon(0.).margin(1.e-13));
  const double final_time = 2.*relaxation_time;
  const double exact = -6.+(initial_shear+6.)*std::exp(-final_time/relaxation_time);
  double previous_error = 0.;
  for (const unsigned int steps :
  {
    4u, 8u, 16u, 32u
  })
  {
    double numerical = initial_shear;
    for (unsigned int step=0; step<steps; ++step)
      numerical = advance(numerical,final_time/steps,.125,.75).second;
    const double error = std::abs(numerical-exact);
    INFO("steps " << steps << ", shear (Pa) " << numerical << ", error (Pa) " << error);
    REQUIRE(error > 0.);
    if (previous_error > 0.)
      {
        const double order = std::log2(previous_error/error);
        REQUIRE(order > 1.98);
        REQUIRE(order < 2.06);
      }
    previous_error = error;
  }
}

TEST_CASE("Mature fault resistance and aging")
{
  const aspect::MaterialModel::Rheology::RateAndStateFriction law = {.6,.025,.015,.001,.008,1.};
  const double rate = .16359216623205447;
  const double age = 10.;
  const double pressure = 5.;
  const auto result = law.resistance(rate,age,pressure);
  REQUIRE(result.traction == Approx(3.85-.0325));
  const double h = 1.e-6;
  const double difference = (law.resistance(rate+h,age,pressure).traction-law.resistance(rate-h,age,pressure).traction)/(2.*h);
  REQUIRE(result.speed_derivative == Approx(difference).epsilon(1.e-8));
  REQUIRE(law.advance_age(rate,age,.0125) == Approx(7.7554483265394705));
  REQUIRE(law.advance_age(0.,age,.0125) == Approx(age+.0125));
  REQUIRE(law.advance_age(1.e-20,age,.0125) == Approx(age+.0125));
}

TEST_CASE("Mature and signed curve RSF use the same traction at the same age")
{
  using aspect::MaterialModel::Rheology::RateAndStateFriction;
  const RateAndStateFriction law = {.6,.015,.02,.001,.01,1000.};
  const double age = 10., pressure = 200., h = .01, speed = .025;
  // Re-evaluate the mature
  // law at the same stage age and differentiate with respect to trial speed
  // while the accepted age is fixed. Varying speed changes the stage age.
  const auto at_stage = [&](const double trial)
  {
    return law.resistance(trial, law.advance_age(trial, age, h), pressure);
  };
  const auto mature = at_stage(speed);
  const double delta = 1.e-6;
  const double slope = (at_stage(speed + delta).traction - at_stage(speed - delta).traction) / (2.*delta);
  REQUIRE(std::abs(slope - mature.speed_derivative) > 1.);
  for (const double sign : {-1., 1.})
    {
      const auto response = law.signed_response(sign * speed, age, h, pressure);
      REQUIRE(response.traction == Approx(sign * mature.traction));
      REQUIRE(response.speed_derivative == Approx(slope).epsilon(1.e-8));
    }
}

TEST_CASE("Fault RSF timestep inverts the constant-speed aging law")
{
  using namespace aspect::MaterialModel::Rheology;
  const RateAndStateFriction law = {.6,.025,.015,.001,.008,1.};
  const RateStateHistory history(law,10.);
  const double budget = .1;
  CHECK(std::isinf(history.state_time_limit(.001,8.,budget)));
  CHECK(history.characteristic_slip_distance()/.001 == Approx(8.));
  for (const double rate : {0., 1.e-20, .0001, -.01})
    {
      const double dt = history.state_time_limit(rate,10.,budget);
      const double age = law.advance_age(std::abs(rate),10.,dt);
      CHECK(std::log(age/10.) == Approx(rate < 0. ? -budget : budget));
      CHECK(history.predict_age(rate,10.,dt) == age);
    }
}

TEST_CASE("Stationary fault spans decimal box faces")
{
  using dealii::Point;
  const Point<2> origin(.1,.1), extent(.2,.2);
  std::vector<Point<2>> labels = {{.2,.1},{.2,.2},{.2,.3}};
  aspect::MaterialFaultTrace<2> fault;
  fault.initialize(origin,extent,labels,.001);
  CHECK(fault.labels().size() == 3);
  CHECK(fault.project(labels.back()).xi == Approx(1.));
  std::reverse(labels.begin(),labels.end());
  fault.initialize(origin,extent,labels,.001);
  CHECK(fault.project(labels.back()).xi == Approx(1.));
  labels.front()[1] = .299;
  REQUIRE_THROWS(fault.initialize(origin,extent,labels,.001));
}

TEST_CASE("Finite normal association on an inclined stationary trace")
{
  using dealii::Point;
  aspect::MaterialFaultTrace<2> fault;
  const double x = .5/std::sqrt(3.);
  fault.initialize(Point<2>(-.5,-.5),Point<2>(1.,1.), {{-x,-.5},{0.,0.},{x,.5}},1.,.2);
  const auto &edge = fault.segment(1);
  CHECK(edge.length+edge.station == Approx(2./std::sqrt(3.)));
  CHECK(edge.normal[0] == Approx(-std::sqrt(3.)/2.));
  CHECK(fault.project(Point<2>(.5*x,.25)).xi == Approx(.5));
  CHECK_FALSE(fault.project(Point<2>(.49,.49)).active);
  CHECK_FALSE(fault.project(Point<2>(-.4,.3)).active);
}

TEST_CASE("Prescribed curved fault uses material order and local segment normals")
{
  using dealii::Point;
  aspect::MaterialFaultTrace<2> fault;
  const std::vector<Point<2>> vertices = {{0.,.25}, {.625,.25}, {.375,.75}, {1.,.75}};
  fault.initialize(Point<2>(), Point<2>(1.,1.), vertices, .01, .1);
  for (unsigned int j=0; j<vertices.size(); ++j)
    CHECK(fault.labels()[j].position == vertices[j]);

  // The middle segment is perpendicular to the endpoint chord. Moving
  // away from it along its normal puts the probe exactly on that chord.
  const double root_five = std::sqrt(5.);
  const auto &middle = fault.segment(1);
  CHECK(middle.station == Approx(.625));
  CHECK(middle.length == Approx(root_five/4.));
  CHECK(middle.normal[0] == Approx(-2./root_five));
  CHECK(middle.normal[1] == Approx(-1./root_five));
  CHECK(fault.segment(2).station == Approx(.625+root_five/4.));
  const Point<2> on_chord(.5+2./(16.*root_five), .5+1./(16.*root_five));
  const auto foot = fault.project(on_chord);
  REQUIRE(foot.active);
  CHECK(foot.first_vertex == 1);
  CHECK(foot.xi == Approx(.5));
  CHECK((on_chord-vertices[1])*middle.normal == Approx(-1./16.));

  const auto contact_foot = fault.project(Point<2>(0.,.29));
  REQUIRE(contact_foot.active);
  CHECK(contact_foot.first_vertex == 0);
  CHECK(contact_foot.xi == 0.);
  CHECK(fault.project(vertices[1]).first_vertex == 0);
  // Inside overlapping normal supports the closest perpendicular wins.
  const auto overlap_foot = fault.project(Point<2>(.6,.27));
  REQUIRE(overlap_foot.active);
  CHECK(overlap_foot.first_vertex == 1);
  // On the outer side of this bend neither incident segment admits the
  // point. Proximity to the vertex alone does not give it a slip load.
  CHECK_FALSE(fault.project(Point<2>(.65,.24)).active);
}

TEST_CASE("Prescribed mature fault rejects invalid initial topology and coordinates")
{
  using dealii::Point;
  aspect::MaterialFaultTrace<2> fault;
  const Point<2> origin, extent(1.,1.);
  REQUIRE_THROWS(fault.initialize(origin, extent, {{0.,.2}, {.8,.8}, {.2,.8}, {1.,.2}}, .01));
  REQUIRE_THROWS(fault.initialize(origin, extent, {{0.,.2}, {.5,.5}, {.5,.5}, {1.,.8}}, .01));
  REQUIRE_THROWS(fault.initialize(origin, extent, {{0.,.2}, {.5,1.1}, {1.,.8}}, .01));
  REQUIRE_THROWS(fault.initialize(origin, extent, {{0.,.2}, {.5,std::numeric_limits<double>::quiet_NaN()}, {1.,.8}}, .01));
  // The first incident edge runs along the wall at a noncorner endpoint.
  REQUIRE_THROWS(fault.initialize(origin, extent, {{0.,.2}, {0.,.6}, {1.,.8}}, .01));
}

TEST_CASE("Fault projection band cuts a cell whose four corners name the same segment")
{
  using dealii::Point;
  aspect::MaterialFaultTrace<2> fault;
  fault.initialize(Point<2>(),Point<2>(1.,1.), {{.5,0.},{.5,1.}},1.,.1);
  const auto cut=fault.cut_quadrature(Point<2>(),Point<2>(1.,1.));
  double area=0., admitted=0.;
  for (unsigned int q=0; q<cut.size(); ++q)
    {
      area+=cut.weight(q);
      if (fault.project(cut.point(q)).active) admitted+=cut.weight(q);
    }
  CHECK(area == Approx(1.));
  CHECK(admitted == Approx(.2));
  CHECK(fault.cut_quadrature(Point<2>(.45,.2),Point<2>(.55,.3)).size() == 0);
}

TEST_CASE("Interior material connectivity through rigid rotation")
{
  using dealii::Point;
  aspect::MaterialFaultTrace<2> fault;
  const Point<2> center;
  fault.initialize(Point<2>(-2,-2),Point<2>(4,4), {{-.5,0.},{.5,0.}},1.,.2,true);
  auto labels=fault.labels();
  labels[1].slip=2.;
  const double angle=35.*dealii::numbers::PI/180.;
  for (unsigned int turn=1; turn<=3; ++turn)
    {
      for (auto &label:labels)
        {
          const auto prior=label.position;
          label.position=Point<2>(std::cos(angle)*prior[0]-std::sin(angle)*prior[1],
                                  std::sin(angle)*prior[0]+std::cos(angle)*prior[1]);
        }
      fault.replace_material_labels(labels);
      const auto &segment=fault.segment(0);
      CHECK(segment.length==Approx(1.));
      CHECK(segment.tangent[0]==Approx(std::cos(turn*angle)));
      CHECK(segment.normal[0]==Approx(-std::sin(turn*angle)));
      CHECK(fault.project(center).xi==Approx(.5));
      CHECK(fault.labels()[1].slip==2.);
    }
  labels[1].position=labels[0].position;
  REQUIRE_THROWS(fault.replace_material_labels(labels));
}

TEST_CASE("A material fault retains simple open connectivity")
{
  using dealii::Point;
  aspect::MaterialFaultTrace<2> fault;
  fault.initialize(Point<2>(-2,-2),Point<2>(4,4), {{-1.,0.},{-.5,0.},{.5,0.},{1.,0.}},1.,.2,true);
  auto vertices=fault.labels();
  vertices[1].position=Point<2>(1.,1.);
  vertices[2].position=Point<2>(-1.,1.);
  REQUIRE_THROWS(fault.replace_material_labels(vertices));
}

TEST_CASE("Fault normal stress selection preserves the historical route defaults")
{
  using Pressure = aspect::MaterialModel::Rheology::FrictionNormalStress;
  dealii::ParameterHandler prm;
  Pressure::declare_parameters(prm);
  for (auto legacy :
       {
         Pressure::Source::resolved_traction, Pressure::Source::prescribed_constant
       })
    CHECK_FALSE(Pressure::parse(prm,legacy).uses_adiabat());
  prm.enter_subsection("Material model");
  prm.enter_subsection("Phase field fault");
  prm.set("Friction normal stress","resolved normal traction");
  prm.leave_subsection();
  prm.leave_subsection();
  REQUIRE_THROWS(Pressure::parse(prm,Pressure::Source::prescribed_constant));
  aspect::AdiabaticConditions::declare_parameters<2>(prm);
  prm.enter_subsection("Material model");
  prm.enter_subsection("Phase field fault");
  prm.set("Friction normal stress","adiabatic pressure");
  prm.leave_subsection();
  prm.leave_subsection();
  for (auto legacy :
       {
         Pressure::Source::resolved_traction, Pressure::Source::prescribed_constant
       })
    CHECK(Pressure::parse(prm,legacy).uses_adiabat());
}

TEST_CASE("Signed stage-aged RSF has the analytic slope at and across zero")
{
  using namespace aspect::MaterialModel::Rheology;
  const RateAndStateFriction law
  {
    .30,.10,.05,.02,.002,3000.
  };
  const double parent=.13,h=.005,p=3000.;
  const auto response=[&](double v)
  {
    return law.signed_response(v,parent,h,p);
  };
  const double k=std::exp((.30+.05*std::log((parent+h)*.02/.002))/.10)/(.04);
  const double zero_slope=3000.+p*.10*k;
  CHECK(response(0.).traction==0.);
  CHECK(response(0.).speed_derivative==Approx(zero_slope));
  double previous=1.;
  for (const double v :
  {
    1.e-5,1.e-6,1.e-7,1.e-8
  })
  {
    const double error=std::abs(response(v).traction/v/zero_slope-1.);
    CHECK(error<previous);
    previous=error;
  }
  for (const double v :
  {
    .05,.023,1.e-9
  })
  {
    CHECK(response(v).traction==-response(-v).traction);
    CHECK(response(v).speed_derivative==response(-v).speed_derivative);
    CHECK(response(v).traction*v>=0.);
    for (const double scale : {.01,.001,.0001,.00001,.000001})
      {
        const double eps=v*scale;
        const double slope=(response(v+eps).traction-response(v-eps).traction)/(2.*eps);
        const double relative=std::abs(slope/response(v).speed_derivative-1.);
        INFO("speed (m/s) = " << v << ", perturbation = " << scale << ", relative error = " << relative);
        CHECK(relative < (scale==.01 ? 1.e-4 : 1.e-6));
      }
  }
}

TEST_CASE("Interior signed slip zeros gain the complete elapsed age")
{
  using namespace aspect::MaterialModel::Rheology;
  const RateAndStateFriction law{.30,.10,.05,.02,.002,3000.};
  const std::array<double,3> v={{-.0454840760943,.0929050704178,-.0350196297415}};
  const std::array<double,3> seed={{.08,.12,.20}};
  for (unsigned int j=0; j<2; ++j)
    {
      const double xi=v[j]/(v[j]-v[j+1]);
      const double speed=(1.-xi)*v[j]+xi*v[j+1];
      const double parent=(1.-xi)*seed[j]+xi*seed[j+1];
      CHECK(std::abs(speed)<1.e-16);
      for (const double duration : {.005,.01})
        CHECK(std::abs(law.advance_age(std::abs(speed),parent,duration)-(parent+duration))<1.e-15);
    }
}
