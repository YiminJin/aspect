/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <catch.hpp>
#include <aspect/simulator.h>
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/material_model/rheology/fault_maxwell.h>
#include <aspect/reconstructed_fault/nodal_cohesive_transfer.h>
#include <aspect/simulator/solver/fault_stokes_coupling.h>
#include <fstream>
#include <iomanip>

namespace
{
  using namespace aspect;
  using namespace aspect::GrowingFault;
  using namespace aspect::MaterialModel::Rheology;
  using Coupling = FaultStokesCoupling<2>;
  using Trace = MaterialFaultTrace<2>;

  struct Sample
  {
    unsigned int index;
    Point<2> x;
    double area, phase, shear;
    Stress stress, increment;
  };

  // Input order is in-plane x,z then the out-of-plane component. The solver
  // supplies the actual velocity gradient, not an effective shear rate.
  struct Replay
  {
    explicit Replay(const bool local)
    {
      std::ifstream input(local ? "L.txt" : "R0.txt");
      unsigned int count;
      double length;
      input >> elements >> length >> h >> scale >> integral >> count;
      REQUIRE(input.good());
      std::vector<Point<2>> vertices;
      for (unsigned int j=0; j<=elements; ++j)
        vertices.emplace_back(length*j/elements,0.);
      const double margin = local ? 1. : 0.;
      curve.initialize({-margin,-1.}, {length+2.*margin,2.},vertices,.1,1.,local);
      if (!local)
        {
          rates.resize(elements+1);
          for (unsigned int j=0; j<elements; ++j)
            input >> rates[j];
          rates.back() = rates.front();
          REQUIRE(*std::min_element(rates.begin(),rates.end())>1.e-20);
        }

      for (unsigned int i=0; i<count; ++i)
        {
          Sample p;
          p.index = i;
          double ux,wz,uz,wx;
          input >> p.x[0] >> p.x[1] >> p.area >> p.phase >> ux >> wz >> uz >> wx
                >> p.stress[0][0] >> p.stress[1][1] >> p.stress[2][2] >> p.stress[0][1] >> p.shear;
          const double third = (ux+wz)/3.;
          p.increment[0][0] = h*(ux-third);
          p.increment[1][1] = h*(wz-third);
          p.increment[2][2] = -h*third;
          p.increment[0][1] = h*(uz+wx)/2.;
          if (i%ranks==rank)
            owned.push_back(p);
        }
      REQUIRE(!input.fail());
    }

    const unsigned int rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
    const unsigned int ranks = dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
    unsigned int elements;
    double h, scale, integral;
    Trace curve;
    std::vector<Sample> owned;
    std::vector<double> rates;
  };

  void local_balance(const Replay &r, const double beta)
  {
    const CohesiveMaxwell law
    {
      10.,10.,r.scale
    };
    const auto plane = PrescribedCohesiveCurve::plane(r.curve);
    const auto parent = [&](const Sample &p) -> MaxwellState
    {
      return {p.stress,p.shear*plane};
    };
    NodalCohesiveTransfer transfer(r.curve);
    for (const auto &p : r.owned)
      {
        const auto free = law.response(parent(p),p.increment,p.phase,r.h,plane,0.);
        transfer.add(r.curve.project(p.x),p.area,free.rate,free.fraction/(law.G*law.relaxation(r.h)*r.h));
      }
    transfer.sum(MPI_COMM_WORLD);

    // Identify the periodic endpoints in test and trial spaces before the
    // production line solve. Only the fixture knows about the periodic seam.
    const unsigned int n = r.elements;
    FullMatrix<double> mass(n), mobility(n);
    dealii::Vector<double> load(n), rates(n), moments(n);
    for (unsigned int i=0; i<=n; ++i)
      {
        load[i%n] += transfer.load[i];
        for (unsigned int j=0; j<=n; ++j)
          {
            mass(i%n,j%n) += transfer.mass(i,j);
            mobility(i%n,j%n) += transfer.mobility(i,j);
          }
      }
    transfer.mass = mass;
    transfer.mobility = mobility;
    transfer.load = load;
    transfer.inverse_rate_operator(beta).vmult(rates,transfer.load);
    transfer.mass.vmult(moments,rates);
    if (r.rank==0)
      {
        std::ofstream rows("curve.txt");
        rows << std::setprecision(17);
        for (unsigned int i=0; i<n; ++i)
          {
            rows << load[i] << ' ' << rates[i] << ' ' << beta *rates[i]*moments[i];
            for (unsigned int j=0; j<n; ++j)
              rows << ' ' << mass(i,j) << ' ' << mobility(i,j);
            rows << '\n';
          }
      }
    std::vector<double> forces(n+1);
    for (unsigned int i=0; i<=n; ++i)
      forces[i] = beta*rates[i%n];
    std::ofstream bulk("local-"+std::to_string(r.rank)+".txt");
    bulk << std::setprecision(17);
    for (const auto &p : r.owned)
      {
        const auto foot = r.curve.project(p.x);
        const double f = foot.interpolate(forces);
        const auto mid = law.response(parent(p),p.increment,p.phase,r.h,plane,f);
        bulk << p.index << ' ' << foot.first_vertex << ' ' << foot.xi << ' ' << mid.rate
             << ' ' << 2.*(mid.cohesive_strain * plane) << ' ' << mid.stress[0][0]
             << ' ' << mid.stress[1][1] << ' ' << mid.stress[2][2] << ' ' << mid.stress[0][1]
             << ' ' << p.area *f *mid.rate << '\n';
      }
  }

  void mature_balance(const Replay &r, const FaultResistance &law)
  {
    const unsigned int n = r.elements;
    const MaxwellStageCoefficients stage
    {
      10.,10.,r.h
    };
    const auto plane = PrescribedCohesiveCurve::plane(r.curve);
    const FaultMaxwellStress maxwell
    {
      10.
    };
    FaultPhaseProfile<2> profile(r.curve);
    profile.restore_completed_integrals(r.scale,std::vector<double>(n+1,r.integral));
    std::vector<Coupling::BulkPoint> points;
    Coupling::SectionBalance balance(n+1);
    std::ofstream bulk("mature-"+std::to_string(r.rank)+".txt");
    bulk << std::setprecision(17);
    for (const auto &p : r.owned)
      {
        const auto sample = profile.sample(p.x,p.phase);
        const auto trial = stage.parent_weight()*maxwell.trial_stress(p.stress,p.increment);
        // Positive dummy compression is immaterial to the registered dashpot.
        points.push_back({sample,p.area,trial*plane,1.,stage.stage_viscosity()});
        balance.add_point(points.back(),r.rates,law,r.h);
        const auto v = sample.rate(r.rates);
        bulk << p.index << ' ' << sample.chi << ' ' << v << ' ' << points.back().mechanical_shear(v) << '\n';
      }
    balance.sum(MPI_COMM_WORLD,points);
    if (r.rank==0)
      {
        std::ofstream rows("balance.txt");
        rows << std::setprecision(17);
        for (unsigned int j=0; j<n; ++j)
          {
            std::vector<double> unit(n+1);
            unit[j] = 1.;
            unit[n] = unit[0];
            const auto column = balance.rate_tangent(unit);
            rows << balance.residual[j]+(j==0 ? balance.residual[n] : 0.);
            for (unsigned int i=0; i<n; ++i)
              rows << ' ' << column[i]+(i==0 ? column[n] : 0.);
            rows << '\n';
          }
      }
  }
}

TEST_CASE("Stationary sections at equilibrated gradients")
{
  dealii::ParameterHandler parameters;
  FaultResistance::declare_parameters(parameters);
  parameters.set("Resistance law","linear dashpot");
  parameters.set("Dashpot impedance","1");
  const auto local = FaultResistance::create(parameters,FaultResistance::Route::growing);
  const auto mature = FaultResistance::create(parameters,FaultResistance::Route::mature);
  local_balance(Replay(true),local->linear_impedance().value());
  mature_balance(Replay(false),*mature);
}
