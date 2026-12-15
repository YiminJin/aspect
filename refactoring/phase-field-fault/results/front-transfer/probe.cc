/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/rheology/curve_rate_state.h>
#include <aspect/material_model/rheology/cohesive_maxwell.h>
#include <aspect/phase_field/fracture_rows.h>
#include <aspect/postprocess/interface.h>
#include <aspect/reconstructed_fault/material_fault_trace.h>
#include <deal.II/base/quadrature_lib.h>
#include <fstream>
#include <iomanip>

namespace aspect::Postprocess
{
  namespace
  {
    using namespace GrowingFault;
    using namespace MaterialModel::Rheology;
    constexpr double height=.8, offset=.25, pressure=70.e6, speed=1.e-6;
    constexpr double G=80.e9/3., Kf=6.e4, strength=85.e6;
    constexpr unsigned int order=8, depth=4*order;
    const RateAndStateFriction friction
    {
      .75,.0137,.0156,speed,speed,4203173.4
    };
    const CohesiveMaxwell material
    {
      G,std::numeric_limits<double>::infinity(),2.*G *Kf/(strength*strength)
    };

    struct Site
    {
      Point<2> position;
      unsigned int column, layer;
      double area;
      std::array<unsigned int,9> dof;
      std::array<double,9> basis;
    };

    struct Balance
    {
      double rate, force, derivative;
      unsigned int corrections;
    };

    // Scalar elimination at fixed geometry and age. Mobility is an integral
    // in m/(Pa s), load and rate in m/s. No inverse mobility is formed.
    Balance solve(const double load, const double mobility, const double age)
    {
      double lower=std::min(0.,load), upper=std::max(0.,load);
      double V=load;
      for (unsigned int k=0; k<100; ++k)
        {
          const auto law=friction.signed_response(V,age,0.,pressure);
          const double residual=V+mobility*law.traction-load;
          const double slope=1.+mobility*law.speed_derivative;
          if (std::abs(residual)<=1.e-14*std::abs(load))
            return {V,law.traction,law.speed_derivative/slope,k};
          if (residual>0.)
            upper=V;
          else
            lower=V;
          const double trial=V-residual/slope;
          V=trial>lower && trial<upper ? trial : .5*(lower+upper);
        }
      AssertThrow(false,ExcMessage("Local column balance did not converge."));
      return {};
    }

    // Linear interpolation on the immutable material grid. Extend the
    // first and last affine pieces to the ends for this affine age fixture.
    double age_at(const CurveRateState &parent, const double x)
    {
      const auto &sites=parent.curve_stations();
      const auto &age=parent.ages_in_seconds();
      unsigned int i=1;
      while (i+1<sites.size() && sites[i].xi<x)
        ++i;
      const double fraction=(x-sites[i-1].xi)/(sites[i].xi-sites[i-1].xi);
      return age[i-1]+fraction*(age[i]-age[i-1]);
    }

    double difference(const double load, const double mobility, const double age)
    {
      // Scale the perturbation by the velocity range at rest, never by
      // a cutoff used to classify the load.
      const double star=2.*speed*std::exp(-(.75+.0156*std::log(age))/.0137);
      const double step=.0005*std::max(star,std::abs(load));
      auto force=[&](const double h)
      {
        return solve(load+h,mobility,age).force;
      };
      return (8.*(force(step)-force(-step))-(force(2.*step)-force(-2.*step)))/(12.*step);
    }

    // A fixed x and y index per native rule point. Reduce disjoint entries
    // before pairing opposite layers so MPI order cannot spoil cancellation.
    double integral(const Vector<double> &values, const unsigned int column)
    {
      double sum=0.;
      const unsigned int begin=column*depth;
      for (unsigned int j=0; j<depth/2; ++j)
        sum+=values[begin+j]+values[begin+depth-1-j];
      return sum;
    }

    void measure(const std::string &field,
                 const unsigned int nx,
                 const std::vector<Site> &sites,
                 const PhaseField::FractureRows &rows,
                 const Vector<double> &surface,
                 const std::array<Vector<double>,2> &tests,
                 const MPI_Comm comm,
                 std::ostream &out)
    {
      const unsigned int first=nx*order/6;
      const unsigned int count=4*first;
      const unsigned int segments=nx/6+1;
      std::vector<Point<2>> labels;
      const double start=field=="edge" ? .75 : 0.;
      for (unsigned int k=0; k<=segments; ++k)
        labels.emplace_back(offset+start+(1.-start)*k/segments,height/2);
      MaterialFaultTrace<2> curve;
      curve.initialize({0.,0.}, {1.5,height},labels,0.,height/2,true);
      const bool coupled=field=="solve" || field=="back";
      const bool varying=coupled || field=="aged" || field=="arrest";
      Stress plane;
      plane[0][1]=.5;
      const QGauss<1> line(order);
      Vector<double> loads(count*depth),mobilities(count*depth),areas(count*depth);
      Vector<double> variation(count*depth);
      double owned=0.;
      auto strain = [&](const Site &site)
      {
        const double x=site.position[0]-offset;
        const double trial=(55.+3.*x+(site.layer<24 ? -6. : 6.))*1.e6;
        return (field=="back" ? -trial : trial)/G*plane;
      };
      for (const auto &site : sites)
        if (curve.project(site.position).active)
          {
            const unsigned int j=depth*site.column+site.layer;
            const double x=site.position[0]-offset;
            const double y=site.position[1]/height;
            const double weight=site.area/(line.weight(site.column%order)*1.5/nx);
            owned+=site.area;
            areas[j]=weight;
            variation[j]=weight*speed*std::cos(7.*x+5.*site.position[1]);
            if (coupled)
              {
                // Virgin bottom half, and two mobile layers with different
                // trial shears above it on the right. Compatible unloaded parent.
                const double d=x>.7389 && y>.5 ? .25 : 0.;
                const auto free=material.response({},strain(site),d,1.,plane,0.);
                loads[j]=weight*free.rate;
                mobilities[j]=weight*free.fraction/G;
              }
            else
              {
                double V=speed*std::max(0.,x-.7389);
                if (field=="constant")
                  V=speed;
                if (field=="tiny")
                  V=x>.7389 ? 1.e-38 : 0.;
                if (field=="cross")
                  V=speed*(x-.5);
                double q=V*(1.+.6*(y-.5))/height;
                if (field=="arrest")
                  q=(y<.5 ? speed : -speed)/height;
                if (field=="cancel" || field=="mirror")
                  {
                    const double z=2.*y-1.;
                    q=y>.5 ? speed*(z*z-1./3.)/.4 : 0.;
                    if (field=="mirror")
                      q=-q;
                  }
                loads[j]=weight*q;
              }
          }
      for (Vector<double> *v :
           {
             &loads,&mobilities,&areas,&variation
           })
        {
          const ArrayView<double> data(&(*v)(0),v->size());
          Utilities::MPI::sum<double>(data,comm,data);
        }

      CurveRateState parent(friction,1., {1.,2.});
      parent.initialize(2);
      const auto original=parent.ages_in_seconds();
      std::vector<double> ends(count),rates(count);
      Vector<double> force(count);
      double line_work=0.,line_virtual=0.,distance=0.;
      for (unsigned int i=0; i<count; ++i)
        {
          const double x=(i/order+line.point(i%order)[0])*1.5/nx;
          // The outer support ends on bulk cell faces in the edge control.
          const double length=integral(areas,i)>0. ? 1.5/nx*line.weight(i%order) : 0.;
          const double free=integral(loads,i);
          const double mobility=integral(mobilities,i);
          const double age=varying ? age_at(parent,x) : 1.;
          const auto solution=solve(free,mobility,age);
          // The companion Stage 10B run exercises the ordinary reader.
          // At unit age this control must agree even at tiny signed speed.
          if (!varying)
            {
              auto strengthening=friction;
              strengthening.evolution_effect=.0100;
              const auto control=strengthening.signed_response(solution.rate,age,0.,pressure);
              AssertThrow(control.traction==solution.force &&
                          control.speed_derivative==solution.derivative,ExcInternalError());
            }
          if ((field=="cancel" || field=="mirror") && Utilities::MPI::this_mpi_process(comm)==0)
            {
              // Compare a prescribed net rate with the same tiny remainder
              // treated as a free load in a section of positive mobility.
              const auto mobile=solve(free,.4*material.degradation(.25).fraction()/G,age);
              out << "Z " << field << ' ' << i << ' ' << mobile.rate << ' ' << mobile.force;
              for (unsigned int k=0; k<depth; ++k)
                out << ' ' << loads[depth*i+k];
              out << '\n';
            }
          force[i]=solution.force;
          const double direction=integral(variation,i);
          line_work+=length*solution.rate*force[i];
          line_virtual+=length*direction*force[i];
          distance+=length;
          // Form query intervals in the reference cell, with its exact
          // right boundary. Never move a material label by a cumulative sum.
          double end=1.;
          if (i%order!=order-1)
            {
              end=0.;
              for (unsigned int k=0; k<=i%order; ++k)
                end+=line.weight(k);
            }
          ends[i]=(i/order+end)*1.5/nx;
          rates[i]=solution.rate;
          // Independent of label ownership. No state is published.
          if (Utilities::MPI::this_mpi_process(comm)==0)
            out << "C " << field << ' ' << i << ' ' << x << ' ' << length << ' '
                << integral(areas,i) << ' ' << free << ' ' << mobility << ' '
                << solution.rate << ' ' << force[i] << ' ' << solution.derivative *direction
                << ' ' << difference(free,mobility,age)*direction << ' ' << solution.corrections << '\n';
        }
      AssertThrow(std::abs(distance-(1.-start))<1.e-13,ExcInternalError());

      if (varying && Utilities::MPI::this_mpi_process(comm)==0)
        {
          auto trial=parent;
          for (unsigned int k=0; k<parent.curve_stations().size(); ++k)
            {
              const double x=parent.curve_stations()[k].xi;
              const auto column=std::lower_bound(ends.begin(),ends.end(),x)-ends.begin();
              const double V=rates.at(column);
              trial.accept_rate(k,V,.25);
              out << "H " << field << ' ' << k << ' ' << x << ' ' << original[k]
                  << ' ' << V << ' ' << trial.ages_in_seconds()[k] << '\n';
            }
          AssertThrow(original==parent.ages_in_seconds(),ExcInternalError());
        }

      // The two intact tests are separated from the mobile cells by at
      // least one cell. Their volume and all face traces are the intact ones.
      Vector<double> residual(surface);
      double work=0.,virtual_work=0.,redistribution=0.;
      for (const auto &site : sites)
        {
          const bool active=curve.project(site.position).active;
          const double f=active ? force[site.column] : 0.;
          if (active)
            {
              const unsigned int j=depth*site.column+site.layer;
              double q=loads[j]/areas[j];
              if (coupled)
                {
                  const double d=mobilities[j]>0. ? .25 : 0.;
                  q=material.response({},strain(site),d,1.,plane,f).rate;
                  AssertThrow(std::abs(q*areas[j]-(loads[j]-mobilities[j]*f))<1.e-19,
                              ExcInternalError());
                }
              redistribution+=site.area*std::abs(q);
              work+=site.area*q*f;
              virtual_work+=site.area*variation[j]/areas[j]*f;
            }
          const auto virgin=material.response({2.*95.e6*plane,{}}, {},0.,1.,plane,f);
          for (unsigned int k=0; k<9; ++k)
            residual[site.dof[k]]-=site.area*site.basis[k]*virgin.driving/Kf;
        }
      out << "W " << field << ' ' << owned << ' ' << work << ' ' << line_work << ' '
          << virtual_work << ' ' << line_virtual << ' ' << redistribution << '\n';
      for (unsigned int k=0; k<tests.size(); ++k)
        {
          double mass=0.,raw=0.,growth=0.,fixed=0.;
          for (const auto &[j,m] : rows.mass)
            if (tests[k][j]>0.)
              {
                mass+=tests[k][j]*m;
                raw+=tests[k][j]*Kf*residual[j];
                growth+=tests[k][j]*m*PhaseField::projected_gradient(0.,residual[j],m,0.,.5);
                fixed+=tests[k][j]*m*PhaseField::projected_gradient(0.,residual[j],m,0.,0.);
              }
          out << "P " << field << ' ' << k << ' ' << mass << ' ' << raw << ' '
              << growth << ' ' << fixed << '\n';
        }
    }

    void run(const SimulatorAccess<2> &sim, std::ostream &out)
    {
      const auto phase=sim.introspection().compositional_index_for_name("phase_field");
      const auto component=sim.introspection().component_indices.compositional_fields[phase];
      const auto block=sim.introspection().block_indices.compositional_fields[phase];
      const auto first=sim.get_solution().get_block_indices().block_start(block);
      const auto &fe=sim.get_fe();
      const auto size=sim.get_solution().block(block).size();
      const unsigned int nx=sim.get_triangulation().n_global_active_cells()/4;
      const double dx=1.5/nx,dy=height/4;
      Vector<double> surface(size),intact(size);
      std::array<Vector<double>,2> tests= {{intact,intact}};
      const PhaseField::FractureRows rows(sim,phase);
      rows.add_residual_and_tangent(intact,surface);
      const QGauss<1> rule(order);
      std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
      std::vector<Site> sites;
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(ids);
            const auto corner=cell->vertex(0);
            const int ix=std::lround((corner[0]-offset)/dx);
            const unsigned int iy=std::lround(corner[1]/dy);
            AssertThrow(std::abs(cell->measure()-dx*dy)<1.e-15,ExcInternalError());
            for (unsigned int i=0; i<order; ++i)
              for (unsigned int j=0; j<order; ++j)
                {
                  const double x=rule.point(i)[0],y=rule.point(j)[0];
                  const double bx[]= { (1.-x) *(1.-x),2.*x *(1.-x),x*x };
                  const double by[]= { (1.-y) *(1.-y),2.*y *(1.-y),y*y };
                  Site site {corner+Point<2>(x*dx,y*dy),
                             ix<0 ? 0 : ix *order+i,iy *order+j,
                             dx *dy*rule.weight(i) *rule.weight(j),{},{}
                            };
                  for (unsigned int k=0; k<9; ++k)
                    {
                      const auto index=ids[fe.component_to_system_index(component,k)]-first;
                      site.dof[k]=index;
                      site.basis[k]=bx[k%3]*by[k/3];
                      for (unsigned int row=0; row<2; ++row)
                        {
                          const double a=(corner[0]-offset-(row==0 ? .25 : .875))/.125;
                          const double b=a+dx/.125;
                          if (a>=0. && b<=1. && (row==0 || iy==0))
                            {
                              const double values[]= {2.*a *(1.-a),a+b-2.*a*b,2.*b *(1.-b)};
                              tests[row][index]=values[k%3];
                            }
                        }
                    }
                  sites.push_back(site);
                }
          }
      const std::array<std::string,11> cases= {{"ramp","aged","tiny","cross","constant",
          "arrest","edge","solve","back","cancel","mirror"
        }
      };
      for (const auto &field : cases)
        measure(field,nx,sites,rows,surface,tests,sim.get_mpi_communicator(),out);
    }
  }

  template <int dim>
  class ColumnProbe : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim==2)
          {
            const auto rank=Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
            std::ofstream out(this->get_output_directory()+"column-"+std::to_string(rank)+".txt");
            out << std::setprecision(17);
            run(*this,out);
            AssertThrow(out.good(),ExcInternalError());
          }
        return {"Columns","operator comparison"};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(ColumnProbe,"column probe","Stationary transverse integrals.")
}
