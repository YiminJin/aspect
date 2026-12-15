/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/rheology/curve_rate_state.h>
#include <aspect/material_model/rheology/cohesive_maxwell.h>
#include <aspect/phase_field/fracture_rows.h>
#include <aspect/postprocess/interface.h>
#include <aspect/reconstructed_fault/nodal_cohesive_transfer.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/parameter_handler.h>
#include <fstream>
#include <iomanip>

namespace aspect::Postprocess
{
  namespace
  {
    using namespace GrowingFault;
    using namespace MaterialModel::Rheology;
    constexpr double offset=.125, pressure=70.e6, speed=1.e-6, strength=85.e6;
    constexpr double G=80.e9/3., Kf=6.e4;

    std::unique_ptr<FaultResistance> read_law(const bool weakening)
    {
      ParameterHandler prm;
      FaultResistance::declare_parameters(prm);
      prm.set("Resistance law","signed curve rate and state");
      prm.set("Reference friction coefficient","0.75");
      prm.set("Direct effect","0.0137");
      prm.set("Evolution effect",weakening ? "0.0156" : "0.0100");
      prm.set("Reference speed","1e-6");
      prm.set("Slip distance","1e-6");
      prm.set("Initial age","1");
      prm.set("Radiation damping","4203173.4");
      return FaultResistance::create(prm,FaultResistance::Route::growing);
    }

    struct Site
    {
      Point<2> point;
      double area;
      std::array<unsigned int,9> dof;
      std::array<double,9> basis;
    };

    // A straight interior trace with full normal support on the unit thickness.
    // The split control calls this routine twice with independent label sets.
    void measure(const SimulatorAccess<2> &sim,
                 const std::vector<Site> &sites,
                 const PhaseField::FractureRows &rows,
                 const Vector<double> &surface,
                 const Vector<double> &test,
                 const std::string &geometry,
                 const unsigned int refinement,
                 std::ostream &out)
    {
      const bool left=geometry=="left";
      const unsigned int start=(geometry=="full" || left ? 0 : 1);
      const unsigned int n=refinement*(geometry=="full" ? 2 : 1);
      std::vector<Point<2>> labels;
      for (unsigned int j=0; j<=n; ++j)
        labels.emplace_back(offset+start+double(j)/refinement,.5);
      MaterialFaultTrace<2> curve;
      curve.initialize({0.,0.}, {2.25,1.},labels,0.,.5,true);
      const auto comm=sim.get_mpi_communicator();
      Stress plane;
      plane[0][1]=.5;
      const CohesiveMaxwell law
      {
        G,std::numeric_limits<double>::infinity(),2.*G *Kf/(strength*strength)
      };
      const MaxwellState parent
      {
        2.*95.e6 *plane,Stress()
      };
      const std::array<std::string,4> fields = {{"ramp","jump","constant","reverse"}};
      for (const std::string &field : fields)
        {
          NodalCohesiveTransfer transfer(curve);
          double owned=0.;
          for (const auto &site : sites)
            {
              const auto foot=curve.project(site.point);
              const double q=field=="constant" ? speed :
                             (site.point[0]>offset+1. ? (field=="reverse" ? -speed : speed) : 0.);
              transfer.add(foot,site.area,q,0.);
              if (foot.active)
                owned+=site.area;
            }
          transfer.sum(comm);
          auto inverse=transfer.inverse_rate_operator(0.);
          Vector<double> rates(n+1);
          inverse.vmult(rates,transfer.load);
          if (field=="ramp")
            for (unsigned int i=0; i<=n; ++i)
              rates[i]=speed*std::max(0.,labels[i][0]-offset-1.);
          CurveRateState kernel({.75,.0137,.0156,speed,speed,4203173.4},1., {});
          auto admitted=read_law(false);
          kernel.initialize(n+1);
          admitted->initialize(n+1);
          for (unsigned int reader=0; reader<2; ++reader)
            {
              const FaultResistance &friction=reader ? *admitted : static_cast<FaultResistance &>(kernel);
              Vector<double> force(n+1),moments,variation(n+1),action(n+1);
              FullMatrix<double> tangent;
              NodalCohesiveTransfer::integrate_resistance(curve,friction,rates,0.,pressure,moments,tangent);
              inverse.vmult(force,moments);
              tangent.vmult(variation,rates);
              inverse.vmult(action,variation);
              const double load_work=transfer.load *force;
              double line_power=0.,bulk_power=0.,active=0.;
              for (unsigned int k=0; k<friction.curve_stations().size(); ++k)
                {
                  const auto &s=friction.curve_stations()[k];
                  const double V=s.interpolate(rates);
                  line_power+=s.weight*curve.segment(s.first_vertex).length*V*friction.at_signed_rate(k,V,0.,pressure).traction;
                }
              Vector<double> residual(surface),derivative(surface.size());
              for (const auto &site : sites)
                {
                  const auto foot=curve.project(site.point);
                  const double f=foot.active ? foot.interpolate(force) : 0.;
                  const double df=foot.active ? foot.interpolate(action) : 0.;
                  // The supplied bulk rate can be realized locally on a mobile
                  // strip at fixed f. Check compatible native tensors without
                  // advancing them or reconstructing either field through DG.
                  const double x=site.point[0]-offset;
                  if (foot.active && (x>1. || field=="constant"))
                    {
                      const double rate=field=="ramp" ? speed*(x-1.) :
                                        (field=="reverse" ? -speed : speed);
                      constexpr double d=.25;
                      const double H=law.m*d*(1.+d)/((1.-d)*(1.-d));
                      const MaxwellState mobile
                      {
                        parent.stress,(H/G)*(95.e6-f)*plane
                      };
                      const auto stationary=law.response(mobile, {},d,1.,plane,f);
                      const auto driven=law.response(mobile,(rate*(1.+H)/H)*plane,d,1.,plane,f);
                      AssertThrow(std::abs(stationary.rate)<1.e-15 &&
                                  std::abs(driven.rate-rate)<1.e-15,ExcInternalError());
                    }
                  // The intact test is separate from the manufactured forcing.
                  // At d=0 and zero incoming shear, the elastic drive is
                  // independent of this positive normalization duration.
                  const auto point=law.response(parent,Stress(),0.,1.,plane,f);
                  const auto change=law.derivative(point,Stress(),0.,1.,plane,df);
                  AssertThrow(point.fraction==0. && point.rate==0.,ExcInternalError());
                  for (unsigned int i=0; i<9; ++i)
                    {
                      const auto j=site.dof[i];
                      const double weight=site.area*site.basis[i];
                      residual[j]-=weight*point.driving/Kf;
                      derivative[j]-=weight*change.driving/Kf;
                      if (foot.active)
                        active+=test[j]*weight;
                    }
                  if (foot.active)
                    bulk_power+=site.area*foot.interpolate(rates)*f;
                }
              double mass=0.,raw=0.,slope=0.,frozen=0.,growth=0.;
              for (const auto &[i,weight] : rows.mass)
                if (test[i]>0.)
                  {
                    mass+=test[i]*weight;
                    raw+=test[i]*Kf*residual[i];
                    slope+=test[i]*Kf*derivative[i];
                    frozen+=test[i]*weight*PhaseField::projected_gradient(0.,residual[i],weight,0.,0.);
                    growth+=test[i]*weight*PhaseField::projected_gradient(0.,residual[i],weight,0.,.5);
                  }
              out << geometry << ' ' << refinement << ' ' << field << ' ' << reader
                  << ' ' << owned << ' ' << mass << ' ' << active << ' ' << raw << ' ' << slope
                  << ' ' << frozen << ' ' << growth << ' ' << bulk_power << ' ' << line_power
                  << ' ' << rates *moments << ' ' << rates[0] << ' ' << rates[1] << ' ' << rates[n]
                  << ' ' << force[0] << ' ' << force[1] << ' ' << force[n]
                  << ' ' << action[0] << ' ' << action[1] << ' ' << action[n] << ' '
                  << friction.at_signed_rate(0,0.,0.,pressure).speed_derivative << ' '
                  << load_work << ' '
                  << friction.at_signed_rate(0,2.*speed,.1,pressure).traction << '\n';
            }
        }
    }

    void run(const SimulatorAccess<2> &sim, std::ostream &out)
    {
      bool rejected=false;
      try
        {
          read_law(true);
        }
      catch (const std::exception &e)
        {
          rejected=std::string(e.what()).find("requires rate strengthening")!=std::string::npos;
        }
      AssertThrow(rejected,ExcInternalError());
      const auto field=sim.introspection().compositional_index_for_name("phase_field");
      const auto component=sim.introspection().component_indices.compositional_fields[field];
      const auto block=sim.introspection().block_indices.compositional_fields[field];
      const auto first=sim.get_solution().get_block_indices().block_start(block);
      const auto &fe=sim.get_fe();
      const auto size=sim.get_solution().block(block).size();
      Vector<double> test(size),surface(size),intact(size);
      const PhaseField::FractureRows rows(sim,field);
      rows.add_residual_and_tangent(intact,surface);
      std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
      std::vector<Site> sites;
      const QGauss<2> rule(8);
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(ids);
            const auto box=cell->bounding_box().get_boundary_points();
            const double dx=box.second[0]-box.first[0],dy=box.second[1]-box.first[1];
            for (unsigned int q=0; q<rule.size(); ++q)
              {
                const double x=rule.point(q)[0],y=rule.point(q)[1];
                const double bx[]= {(1.-x) *(1.-x),2.*x *(1.-x),x*x};
                const double by[]= {(1.-y) *(1.-y),2.*y *(1.-y),y*y};
                Site site {box.first+Point<2>(x*dx,y*dy),cell->measure() *rule.weight(q),{},{}};
                for (unsigned int i=0; i<9; ++i)
                  {
                    const auto j=ids[fe.component_to_system_index(component,i)]-first;
                    site.dof[i]=j;
                    site.basis[i]=bx[i%3]*by[i/3];
                    if (box.first[0]>=.75 && box.second[0]<=1.)
                      {
                        // Exact Bernstein restriction of the original middle test.
                        const double a=(box.first[0]-.75)/.25,b=a+dx/.25;
                        const double values[]= {2.*a *(1.-a),a+b-2.*a*b,2.*b *(1.-b)};
                        test[j]=values[i%3];
                      }
                  }
                sites.push_back(site);
              }
          }
      const std::array<std::string,4> geometries = {{"full","edge","left","right"}};
      for (const std::string &geometry : geometries)
        for (unsigned int n=1; n<=8; n*=2)
          measure(sim,sites,rows,surface,test,geometry,n,out);
    }
  }

  template <int dim>
  class EntryProbe : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim==2)
          {
            const auto rank=Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
            std::ofstream out(this->get_output_directory()+"entry-"+std::to_string(rank)+".txt");
            out << std::setprecision(17);
            run(*this,out);
            AssertThrow(out.good(),ExcInternalError());
          }
        return {"Entry","operator comparison"};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(EntryProbe,"entry probe","Stationary spatial comparison.")
}
