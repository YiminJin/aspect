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

  constexpr double G = 10., eta = 10., h = .25, parent_shear = .30;
  constexpr std::array<double,2> phase = {{1./3.,.5}};
  const MaxwellStageCoefficients coefficients
  {
    G,eta,h
  };

  // The fixture supplies gradients, the two native parents and a straight
  // frame. No Stokes solve, phase equation, rotation or transport takes place.
  struct Load
  {
    std::string name;
    double magnitude;
    std::array<double,2> strain, gradient;
    double gradient_slope;
    std::vector<double> speeds = {0.,0.};
  };

  struct Sample
  {
    unsigned int layer;
    double s, area;
    Point<2> position;
    double direction() const
    {
      return 2.*s-1.;
    }
  };

  // Each rank owns either both layers or one complete layer. The two Q1
  // vertices and their consistent line mass remain replicated.
  std::vector<Sample> owned_samples()
  {
    const auto rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
    const auto ranks = dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
    const QGauss<1> line(2);
    std::vector<Sample> samples;
    for (unsigned int i=0; i<2; ++i)
      if (i%ranks == rank)
        for (unsigned int q=0; q<line.size(); ++q)
          {
            const double s = line.point(q)[0];
            samples.push_back({i,s,line.weight(q),Point<2>(s,i+.5)});
          }
    return samples;
  }

  void local_response(const Trace               &curve,
                      const std::vector<Sample> &samples,
                      const Load                &load,
                      const double               impedance,
                      std::ostream              &native,
                      std::ostream              &nodes)
  {
    const CohesiveMaxwell law
    {
      G,eta,load.magnitude
    };
    const auto plane = PrescribedCohesiveCurve::plane(curve);
    const double B = law.relaxation(h);
    const auto parent = [&](const Sample &p) -> MaxwellState
    {
      return {2.*parent_shear*plane,load.strain[p.layer] *plane};
    };
    const auto increment = [&](const Sample &p)
    {
      return h*(load.gradient[p.layer]+load.gradient_slope*p.direction())*plane;
    };

    // Follow gather_bulk_contributions at zero resistance. Differentiate
    // with respect to a common affine shear gradient at frozen phase.
    NodalCohesiveTransfer transfer(curve);
    dealii::Vector<double> load_direction(2);
    for (const auto &p : samples)
      {
        const auto foot = curve.project(p.position);
        const auto free = law.response(parent(p),increment(p),phase[p.layer],h,plane,0.);
        transfer.add(foot,p.area,free.rate,free.fraction/(G*B*h));
        const auto change = law.derivative(free,h*p.direction()*plane,0.,h,plane,0.);
        foot.add_to_vertex_moments(load_direction,change.rate,p.area);
      }
    transfer.sum(MPI_COMM_WORLD);
    const ArrayView<double> direction(load_direction.begin(),load_direction.size());
    dealii::Utilities::MPI::sum<double>(direction,MPI_COMM_WORLD,direction);

    // Use the same linear-impedance elimination as solve_curve_balance.
    const auto inverse = transfer.inverse_rate_operator(impedance);
    dealii::Vector<double> rates(2), moments(2), rate_direction(2);
    inverse.vmult(rates,transfer.load);
    inverse.vmult(rate_direction,load_direction);
    transfer.mass.vmult(moments,rates);
    auto forces = rates;
    forces *= impedance;
    if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD)==0)
      for (unsigned int i=0; i<2; ++i)
        nodes << load.name << ',' << i << ',' << transfer.mass(i,0) << ',' << transfer.mass(i,1)
              << ',' << transfer.mobility(i,0) << ',' << transfer.mobility(i,1) << ',' << transfer.load[i]
              << ',' << rates[i] << ',' << forces[i] << ',' << moments[i] << ',' << rate_direction[i]
              << ',' << 2.*h *forces[i]*moments[i] << '\n';

    for (const auto &p : samples)
      {
        const auto foot = curve.project(p.position);
        const double f = foot.interpolate(forces);
        const auto old = parent(p);
        const double d = phase[p.layer];
        const auto stage = law.response(old,increment(p),d,h,plane,f);
        const auto change = law.derivative(stage,h*p.direction()*plane,0.,h,plane,
                                           impedance*foot.interpolate(rate_direction));
        const auto stress_change = FaultMaxwellStress {G} .stress_variation(h*p.direction()*plane,B,
                                                                            plane,change.slip_strain);
        const auto stress = coefficients.endpoint(old.stress,stage.stress);
        const auto strain = coefficients.endpoint(old.cohesive_strain,stage.cohesive_strain);
        const auto reaction = 2.*law.degradation(d).locked_fraction()*stage.force*plane;
        native << load.name << ',' << p.layer << ',' << p.s << ',' << p.area << ',' << foot.xi
               << ',' << f << ',' << stage.rate << ',' << stage.stress *plane << ',' << 2.*(stage.cohesive_strain*plane)
               << ',' << stress *plane << ',' << 2.*(strain*plane) << ',' << (stress*stress)/(4.*G)
               << ',' << law.cohesive_energy(strain,d) << ',' << 2.*h*(stage.stress*stage.stress)/(2.*eta)
               << ',' << 2.*h *G/eta*(reaction*stage.cohesive_strain) << ',' << 2.*h *f *stage.rate
               << ',' << change.rate << ',' << stress_change *plane << '\n';
      }
  }

  void mature_response(const Trace               &curve,
                       const std::vector<Sample> &samples,
                       const Load                &load,
                       const FaultResistance     &law,
                       std::ostream              &bulk,
                       std::ostream              &nodes)
  {
    FaultPhaseProfile<2> profile(curve);
    // Supply the exact full-ray integral at both vertices. All feet are
    // strictly inside the segment. No FE ray integration or extension.
    profile.restore_completed_integrals(load.magnitude,std::vector<double>(2,4.*load.magnitude));
    const auto plane = profile.slip_plane(0);
    const double viscosity = coefficients.stage_viscosity();
    std::vector<Coupling::BulkPoint> points;
    Coupling::SectionBalance balance(2);
    for (const auto &p : samples)
      {
        const auto transfer = profile.sample(p.position,phase[p.layer]);
        const double drive = coefficients.parent_weight()*parent_shear+viscosity*load.gradient[p.layer];
        // The dashpot ignores this positive compression (Pa).
        points.push_back({transfer,p.area,drive,1.,viscosity});
        const auto resistance = balance.add_point(points.back(),load.speeds,law,h);
        const double v = transfer.rate(load.speeds);
        const auto stress = Coupling::projected_slip_stress(transfer,plane,viscosity,load.speeds);
        bulk << load.name << ',' << p.layer << ',' << p.s << ',' << p.area << ',' << transfer.foot.xi
             << ',' << transfer.chi << ',' << v << ',' << resistance.value().traction
             << ',' << profile.slip_gradient(transfer,v)[0][1] << ',' << points.back().mechanical_shear(v)
             << ',' << stress *plane << '\n';
      }
    balance.sum(MPI_COMM_WORLD,points);
    const auto left = balance.rate_tangent({1.,0.});
    const auto right = balance.rate_tangent({0.,1.});
    if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD)==0)
      for (unsigned int i=0; i<2; ++i)
        nodes << load.name << ',' << i << ',' << balance.residual[i] << ',' << left[i] << ',' << right[i] << '\n';
  }
}

TEST_CASE("Transverse mechanics on a unit fault element")
{
  const unsigned int rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  const auto samples = owned_samples();
  REQUIRE(!samples.empty());
  dealii::ParameterHandler parameters;
  FaultResistance::declare_parameters(parameters);
  parameters.set("Resistance law","linear dashpot");
  parameters.set("Dashpot impedance","1");
  const auto local = FaultResistance::create(parameters,FaultResistance::Route::growing);
  const auto mature = FaultResistance::create(parameters,FaultResistance::Route::mature);

  const std::vector<dealii::Point<2>> ends = {{0.,1.},{1.,1.}};
  Trace interior, spanning;
  interior.initialize({-1.,0.}, {3.,2.},ends,.1,1.,true);
  spanning.initialize({0.,0.}, {1.,2.},ends,.1,1.);
  std::ifstream input("loads.txt");
  std::ofstream native("local-"+std::to_string(rank)+".csv"), bulk("mature-"+std::to_string(rank)+".csv");
  native << std::setprecision(17) << "case,layer,s,area,xi,f,q,t,a,t_end,a_end,Eb,Ec,viscous,relaxation,friction,dq,dtau\n";
  bulk << std::setprecision(17) << "case,layer,s,area,xi,chi,V,f,q,t,slip_stress\n";
  std::ofstream local_rows, mature_rows;
  if (rank==0)
    {
      local_rows.open("curve.csv");
      mature_rows.open("balance.csv");
      local_rows << std::setprecision(17) << "case,node,M0,M1,K0,K1,b,V,f,MV,dV,work\n";
      mature_rows << std::setprecision(17) << "case,node,R,K0,K1\n";
    }

  Load load;
  char route;
  REQUIRE(input.good());
  while (input >> route >> load.name)
    {
      input >> load.magnitude >> load.strain[0] >> load.strain[1] >> load.gradient[0] >> load.gradient[1]
            >> load.gradient_slope >> load.speeds[0] >> load.speeds[1];
      REQUIRE(!input.fail());
      if (route=='L')
        local_response(interior,samples,load,local->linear_impedance().value(),native,local_rows);
      else
        {
          REQUIRE(route=='M');
          REQUIRE(std::min(load.speeds[0],load.speeds[1]) >= 1.e-20);
          mature_response(spanning,samples,load,*mature,bulk,mature_rows);
        }
    }
}
