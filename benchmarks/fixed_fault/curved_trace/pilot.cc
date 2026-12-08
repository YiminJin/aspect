/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include "cubic.h"
#include "pilot.h"
#include <aspect/material_model/rheology/fault_maxwell.h>
#include <aspect/reconstructed_fault/planar_fault_frame.h>
#include <aspect/simulator/solver/fault_stokes_coupling.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <numeric>

namespace aspect::CurvePilot
{
  namespace
  {
    using Trace=MaterialFaultTrace<2>;
    using Profile=FaultPhaseProfile<2>;
    using Stress=SymmetricTensor<2,2>;
    using Vec=Tensor<1,2>;
    const double angle_limit=numbers::PI/2., radius=.04;
    const Point<2> center(.6,1.5);
    const double normal_integral=16.*radius/15.;

    Point<2> circle(const double theta,const double r=0.)
    {
      return {center[0]+(1.-r) *std::sin(theta), center[1]-(1.-r) *std::cos(theta)};
    }

    Vec tangent(const double theta)
    {
      return Vec({std::cos(theta),std::sin(theta)});
    }

    std::array<Point<2>,4> arc_handles(const double a,const double b)
    {
      // Standard tangent-matched circle approximation, R=1 m.
      const double handle=4./3.*std::tan((b-a)/4.);
      return {{circle(a),circle(a)+handle*tangent(a),circle(b)-handle*tangent(b),circle(b)}};
    }

    Foot polygon_foot(const Trace &line,const Point<2> &x)
    {
      const auto p=line.project(x);
      const auto &s=line.segment(p.first_vertex);
      return {p,line.labels()[p.first_vertex].position+p.xi *s.length*s.tangent,s.tangent,s.station+p.xi*s.length,p.xi};
    }

    double inverse_compliance(const double h)
    {
      // Positive inverse of h=phi*(1+phi)/(1-phi)^2 for m=1.
      return 2.*h/(2.*h+1.+std::sqrt(8.*h+1.));
    }

    struct SampleSite
    {
      unsigned int id;
      double theta,r,area;
      Point<2> position;
    };

    // At fixed r, split the circle wherever the existing finite polyline
    // transfer can change support or its winning normal. Integrate both
    // representations on these identical physical samples.
    void split_line(std::vector<double> &cuts,const double r,const Point<2> &through,const Vec &normal)
    {
      const double amplitude=(1.-r)*normal.norm();
      if (amplitude<1.e-14)
        return;
      const double value=normal*(through-center)/amplitude;
      if (std::abs(value)>1.)
        return;
      const double phase=std::atan2(-normal[1],normal[0]);
      const double angle=std::asin(std::clamp(value,-1.,1.));
      for (double solution :
           {
             angle-phase,numbers::PI-angle-phase
           })
        {
          solution=std::fmod(solution+2.*numbers::PI,2.*numbers::PI);
          if (solution>0. && solution<angle_limit)
            cuts.push_back(solution);
        }
    }

    std::vector<SampleSite> integration_sites(const Trace &line,const std::vector<double> &angles,
                                              const unsigned int order)
    {
      const QGauss<1> normal(2*order), angular(order);
      std::vector<SampleSite> result;
      for (const int side :
      {
        -1,1
      })
      for (unsigned int q=0; q<normal.size(); ++q)
        {
          const double r=side*radius*normal.point(q)[0];
          std::vector<double> cuts=angles;
          for (unsigned int i=0; i+1<angles.size(); ++i)
            {
              const auto &s=line.segment(i);
              const auto a=line.labels()[i].position, b=line.labels()[i+1].position;
              split_line(cuts,r,a,s.tangent);
              split_line(cuts,r,b,s.tangent);
              for (const double sign :
              {
                -1.,1.
              })
              {
                split_line(cuts,r,a+sign*radius*s.normal,s.normal);
                if (i+2<angles.size())
                  split_line(cuts,r,b,s.normal+sign*line.segment(i+1).normal);
              }
            }
          std::sort(cuts.begin(),cuts.end());
          for (unsigned int j=1; j<cuts.size(); ++j)
            {
              const double width=cuts[j]-cuts[j-1];
              if (width<1.e-14)
                continue;
              for (unsigned int k=0; k<angular.size(); ++k)
                {
                  const double a=cuts[j-1]+width*angular.point(k)[0];
                  const double area=(1.-r)*radius*normal.weight(q)*width*angular.weight(k);
                  result.push_back({static_cast<unsigned int>(result.size()),a,r,area,circle(a,r)});
                }
            }
        }
      return result;
    }

    std::vector<SampleSite> common_sites()
    {
      std::vector<SampleSite> sites;
      for (unsigned int i=0; i<193; ++i)
        for (const double fraction :
        {
          -.81,-.36,.23,.68
        })
      {
        const double a=angle_limit*(i+.38196601125)/193.,r=radius*fraction;
        sites.push_back({static_cast<unsigned int>(sites.size()),a,r,0.,circle(a,r)});
      }
      return sites;
    }

    template <typename Project>
    void measure(const std::string &directory,const MPI_Comm comm,const std::string &kind,
                 const std::vector<std::pair<Point<2>,Point<2>>> &boxes,
                 const std::vector<double> &angles,const std::vector<double> &rates,
                 const Profile &profile,const Project &project,const std::vector<SampleSite> &points,
                 const std::vector<SampleSite> &quadrature,const unsigned int repeats,
                 std::ofstream &all_rows,std::ofstream &cost)
    {
      const unsigned int rank=dealii::Utilities::MPI::this_mpi_process(comm), n=angles.size()-1;
      std::ofstream samples(directory+"/samples-"+std::to_string(n)+"-"+kind+"-r"+std::to_string(rank)+".csv");
      samples<<std::setprecision(17)<<"set,id,theta,r,x,y,dA,active,span,xi,u,s,fx,fy,tx,ty,chi,V,shear,compression,virtual_shear,bulk_power\n";
      Stress stress;
      stress[0][0]=3.;
      stress[1][1]=-3.;
      stress[0][1]=2.;
      std::vector<double> rows(n+1),diagonal(n+1),upper(n),scale(n+1);
      struct Evaluation
      {
        Foot foot;
        Profile::Sample sample;
        double rate, shear, compression, virtual_shear, power;
      };
      const auto transfer=[&](const SampleSite &site,const double area)
      {
        const auto &x=site.position;
        const auto f=project(x);
        const auto &p=f.projection;
        const double phi=inverse_compliance(std::pow(1.-std::pow(site.r/radius,2),2));
        const auto sample=profile.sample(x,phi,p);
        const auto plane=PlanarFaultFrame<2>::shear_plane(f.tangent);
        const auto normal=PlanarFaultFrame<2>(f.tangent).normal;
        const double shear=MaterialModel::Rheology::FaultMaxwellStress::resolved_shear(stress,plane);
        const double compression=10.-normal*(stress*normal);
        const auto z=(1.+.2*x[0]+.3*x[1])*stress;
        const double virtual_shear=MaterialModel::Rheology::FaultMaxwellStress::resolved_shear(z,plane);
        const double rate=sample.rate(rates);
        // The mature forward caller returns -2*K*chi*V*P. Pair its
        // engineering slip with the prescribed tensor z instead of reading
        // the reverse rows to construct the forward work.
        constexpr double coefficient=1.3;
        const auto slip=FaultStokesCoupling<2>::projected_slip_stress(sample,plane,coefficient,rates);
        const double power=-area*(z*slip)/(2.*coefficient);
        // Virtual traction alone, with no friction or slip-stiffness load.
        const FaultStokesCoupling<2>::BulkPoint qp {sample,area,virtual_shear,compression,0.};
        qp.add_balance(rate, {0.,0.},rows,diagonal,upper,scale);
        return Evaluation {f,sample,rate,shear,compression,virtual_shear,power};
      };
      unsigned int owned_samples=0;
      const auto evaluate=[&](const SampleSite &site,const char *set)
      {
        const auto &x=site.position;
        if (std::none_of(boxes.begin(),boxes.end(),[&](const auto &box)
        {
          return x[0]>=box.first[0] && x[0]<box.second[0] && x[1]>=box.first[1] && x[1]<box.second[1];
          }))
        return;
        ++owned_samples;
        const auto [f,sample,rate,shear,compression,virtual_shear,power]=transfer(site,site.area);
        const auto &p=f.projection;
        samples<<set<<','<<site.id<<','<<site.theta<<','<<site.r<<','<<x[0]<<','<<x[1]<<','<<site.area
               <<','<<p.active<<','<<p.first_vertex<<','<<p.xi<<','<<f.parameter<<','<<f.station
               <<','<<f.position[0]<<','<<f.position[1]<<','<<f.tangent[0]<<','<<f.tangent[1]
               <<','<<sample.chi<<','<<rate<<','<<shear<<','<<compression<<','<<virtual_shear<<','<<power<<'\n';
      };
      for (const auto &p:points) evaluate(p,"probe");
      for (const auto &p:quadrature) evaluate(p,"quad");
      samples.close();
      AssertThrow(dealii::Utilities::MPI::sum(owned_samples,comm)==points.size()+quadrature.size(),ExcMessage("Area sample ownership did not partition the domain."));
      AssertThrow(!dealii::Utilities::MPI::max(static_cast<unsigned int>(samples.fail()),comm),ExcIO());
      dealii::Utilities::MPI::sum(rows,comm,rows);
      if (rank==0)
        {
          for (unsigned int j=0; j<=n; ++j)
            all_rows<<n<<','<<kind<<','<<j<<','<<angles[j]<<','<<rates[j]<<','<<rows[j]<<'\n';
          using Clock=std::chrono::steady_clock;
          // All representations visit the same fixed set on one rank. Skip
          // the first batch and exclude construction, output and reduction.
          for (unsigned int repetition=0; repetition<=repeats; ++repetition)
            {
              double checksum=0.;
              const auto before=Clock::now();
              for (unsigned int cycle=0; cycle<3; ++cycle)
                for (const auto &p:points)
                  {
                    const auto f=project(p.position);
                    checksum+=f.station+f.tangent[0]+f.projection.active;
                  }
              const double seconds=std::chrono::duration<double>(Clock::now()-before).count();
              // Use unit area for the timed probes so both forward work and
              // reverse loads contribute to the consumed checksum. The rows
              // written above came from the physical quadrature weights.
              for (auto *values :
                   {
                     &rows,&diagonal,&upper,&scale
                   })
                std::fill(values->begin(),values->end(),0.);
              double sample_checksum=0.;
              const auto sample_start=Clock::now();
              for (unsigned int cycle=0; cycle<3; ++cycle)
                for (const auto &p:points)
                  {
                    const auto result=transfer(p,1.);
                    sample_checksum+=result.foot.station+result.foot.tangent[0]+result.shear+
                                     result.compression+result.rate+result.power;
                  }
              const double sample_seconds=std::chrono::duration<double>(Clock::now()-sample_start).count();
              for (const auto *values :
              {
                &rows,&diagonal,&upper,&scale
              })
              sample_checksum=std::accumulate(values->begin(),values->end(),sample_checksum);
              if (repetition)
                cost<<n<<','<<kind<<','<<repetition<<','<<3*points.size()<<','<<seconds<<','<<checksum<<','
                    <<sample_seconds<<','<<sample_checksum<<'\n';
            }
        }
    }
    void controls(const std::string &directory)
    {
      std::ofstream out(directory+"/controls.csv");
      out<<std::setprecision(17)<<"check,kind,index,observed,reference,tolerance\n";
      const auto check=[&](const std::string &name,const std::string &kind,const unsigned int i,
                           const double value,const double expected,const double tolerance)
      {
        out<<name<<','<<kind<<','<<i<<','<<value<<','<<expected<<','<<tolerance<<'\n';
        AssertThrow(std::isfinite(value) && std::abs(value-expected)<=tolerance,ExcMessage("Failed curve check "+name+" ("+kind+")."));
      };
      for (unsigned int rotation=0; rotation<3; ++rotation)
        for (unsigned int translated=0; translated<2; ++translated)
          {
            const double a=rotation*numbers::PI/4.;
            const auto t=tangent(a), n=PlanarFaultFrame<2>(t).normal;
            const Point<2> start=translated ? Point<2>(.71,.34) : Point<2>(.21,.54);
            const std::vector<Point<2>> v {start,start+.39*t,start+1.*t};
            Trace line;
            line.initialize(Point<2>(0,0),Point<2>(3,3),v,0.,radius,true);
            CubicTrace curved(radius);
            for (unsigned int j=0; j<2; ++j)
              {
                const double length=v[j].distance(v[j+1]);
                curved.append({{v[j],v[j]+.21*length*t,v[j+1]-.29*length*t,v[j+1]}});
              }
            const auto stress=3.*symmetrize(outer_product(t,t))-3.*symmetrize(outer_product(n,n))+4.*symmetrize(outer_product(t,n));
            for (const bool cubic :
            {
              false,true
            })
            {
              const auto project=[&](const Point<2> &p)
              {
                return cubic ? curved.project(p) : polygon_foot(line,p);
              };
              const std::string kind=cubic ? "cubic" : "polyline";
              const unsigned int key=2*rotation+translated;
              const auto f=project(start+.22*t+.013*n);
              check("station_m",kind,key,f.station,.22,2.e-14);
              check("distance_m",kind,key,f.position.distance(start+.22*t+.013*n),.013,3.e-15);
              check("oriented_tangent",kind,key,f.tangent*t,1.,3.e-15);
              const Profile::Sample sample
              {
                f.projection,2.
              };
              const std::vector<double> rates {.4,.4+.13*.39,.53};
              check("rate_m_s",kind,key,sample.rate(rates),.4+.13*.22,4.e-15);
              for (const double sense :
              {
                -1.,1.
              })
              {
                const auto plane=sense*PlanarFaultFrame<2>::shear_plane(f.tangent);
                const double shear=MaterialModel::Rheology::FaultMaxwellStress::resolved_shear(stress,plane);
                const auto slip=FaultStokesCoupling<2>::projected_slip_stress(sample,plane,1.,rates);
                check("resolved_shear_Pa",kind,key,shear,2.*sense,7.e-15);
                check("forward_work_density",kind,key,-(slip*stress)/2.,2.*(.4+.13*.22)*2.*sense,1.e-14);
              }
              check("compression_Pa",kind,key,10.-n*(stress*n),13.,5.e-15);
              check("first_cap_inside",kind,key,project(start+.02*n).projection.active,1,0);
              check("first_cap_outside",kind,key,project(start-.002*t+.02*n).projection.active,0,0);
              check("last_cap_outside",kind,key,project(v.back()+.002*t+.02*n).projection.active,0,0);
              check("shared_vertex_owner",kind,key,project(v[1]).projection.first_vertex,0,0);
            }
          }

      // Pilot extension transaction. Labels carry physical slip/rate and a
      // separate state variable. Trial geometry and all arrays are copied;
      // only acceptance moves the appended span into the accepted trace.
      struct TipState
      {
        CubicTrace trace {radius};
        std::vector<Trace::Label> labels;
        std::vector<double> age;
        void append(const double a,const double b)
        {
          trace.append(arc_handles(a,b));
          labels.push_back({circle(b),.01+.03*b,.4+.13*b,radius});
          age.push_back(2.+.4*b);
        }
      };
      TipState accepted;
      accepted.labels.push_back({circle(0),.01,.4,radius});
      accepted.age.push_back(2.);
      const std::vector<double> knots {0.,.23,.55,.89,1.18,angle_limit};
      for (unsigned int j=0; j<4; ++j) accepted.append(knots[j],knots[j+1]);
      const auto old=accepted;
      const auto inspect=[&](const TipState &state,const unsigned int stage)
      {
        for (unsigned int i=0; i<old.labels.size(); ++i)
          {
            check("old_label_position_m","cubic",i,state.labels[i].position.distance(old.labels[i].position),0.,0.);
            check("old_slip_m","cubic",i,state.labels[i].slip,old.labels[i].slip,0.);
            check("old_speed_m_s","cubic",i,state.labels[i].rate,old.labels[i].rate,0.);
            check("old_age_s","cubic",i,state.age[i],old.age[i],0.);
            const auto f=state.trace.project(circle(knots[i]));
            check("old_station_m","cubic",i,f.station,old.trace.project(circle(knots[i])).station,2.e-14);
          }
        for (const double a :
        {
          .13,.38,.73
        })
        {
          const auto p=circle(a,-.017);
          const auto before=old.trace.project(p),after=state.trace.project(p);
          check("old_interior_foot_m","cubic",stage,after.position.distance(before.position),0.,0.);
          check("old_interior_xi","cubic",stage,after.projection.xi,before.projection.xi,0.);
          check("old_interior_tangent","cubic",stage,(after.tangent-before.tangent).norm(),0.,0.);
        }
      };
      {
        auto trial=accepted;
        trial.append(knots[4],knots[5]);
        inspect(trial,1);
      }
      check("discarded_length_m","cubic",0,accepted.trace.length(),old.trace.length(),0.);
      check("discarded_label_count","cubic",0,accepted.labels.size(),old.labels.size(),0.);
      inspect(accepted,2);
      auto trial=accepted;
      trial.append(knots[4],knots[5]);
      accepted=std::move(trial);
      inspect(accepted,3);
      check("accepted_label_count","cubic",0,accepted.labels.size(),old.labels.size()+1,0.);
      check("accepted_new_tip","cubic",0,accepted.trace.project(circle(1.45)).projection.first_vertex,4,0.);
      out.close();
      AssertThrow(out,ExcIO());
    }
  }

  void run(const std::string &directory,const MPI_Comm comm,
           const std::vector<std::pair<Point<2>,Point<2>>> &boxes,
           const std::vector<unsigned int> &spacings,const unsigned int order,const unsigned int repeats)
  {
    const unsigned int rank=dealii::Utilities::MPI::this_mpi_process(comm);
    std::ofstream rows,cost,negative,ownership;
    if (rank==0)
      {
        controls(directory);
        rows.open(directory+"/rows.csv");
        rows<<std::setprecision(17)<<"n,kind,id,theta,rate,row\n";
        cost.open(directory+"/cost.csv");
        cost<<std::setprecision(17)<<"n,kind,repeat,points,seconds,checksum,sample_seconds,sample_checksum\n";
        ownership.open(directory+"/ownership.csv");
        ownership<<std::setprecision(17)<<"sample,kind,theta,r,x,y,span,xi,active,chi,true_chi,nodal_rate,true_rate,left_load_per_area,right_load_per_area\n";
        negative.open(directory+"/negative.csv");
        negative<<std::setprecision(17)<<"n,span,theta,r,shear_chord,shear_cubic,rate_raw_u,rate_arc_fraction\n";
      }
    const auto probes=common_sites();
    for (const unsigned int n:spacings)
      {
        std::vector<double> angles,rates;
        std::vector<Point<2>> vertices;
        CubicTrace cubic(radius);
        for (unsigned int i=0; i<=n; ++i)
          {
            const double u=static_cast<double>(i)/n;
            const double a=angle_limit*(u+.18*std::sin(2.*numbers::PI*u)/(2.*numbers::PI));
            angles.push_back(a);
            rates.push_back(.4+.13*a);
            vertices.push_back(circle(a));
            if (i) cubic.append(arc_handles(angles[i-1],a));
          }
        Trace line;
        line.initialize(Point<2>(0,0),Point<2>(2,2),vertices,0.,radius,true);
        Profile profile(line);
        // This manufactured experiment supplies the independently known
        // positive normal integral through the checkpoint reader. The
        // supplied finite foot below bypasses that reader's completed-contact
        // extension. The separate DG fixture exercises native initialization.
        profile.restore_completed_integrals(1.,std::vector<double>(n+1,normal_integral));
        const auto q=integration_sites(line,angles,order);
        measure(directory,comm,"polyline",boxes,angles,rates,profile,[&](const Point<2> &x)
        {
          return polygon_foot(line,x);
        },probes,q,repeats,rows,cost);
        measure(directory,comm,"cubic",boxes,angles,rates,profile,[&](const Point<2> &x)
        {
          return cubic.project(x);
        },probes,q,repeats,rows,cost);
        if (rank==0)
          {
            if (n==8)
              {
                const QGauss<1> original_radial(16);
                for (unsigned int site=0; site<2; ++site)
                  {
                    const double a=site==0 ? angle_limit*.5/2000. : angles[4];
                    const double r=site==0 ? radius*(2.*original_radial.point(0)[0]-1.) : -.5*radius;
                    const auto x=circle(a,r);
                    const double h=std::pow(1.-std::pow(r/radius,2),2);
                    for (const bool curved :
                    {
                      false,true
                    })
                    {
                      const auto f=curved ? cubic.project(x) : polygon_foot(line,x);
                      const auto sample=profile.sample(x,inverse_compliance(h),f.projection);
                      Stress virtual_stress;
                      const double w=1.+.2*x[0]+.3*x[1];
                      virtual_stress[0][0]=3.*w;
                      virtual_stress[1][1]=-3.*w;
                      virtual_stress[0][1]=2.*w;
                      const double traction=virtual_stress*PlanarFaultFrame<2>::shear_plane(f.tangent);
                      std::vector<double> rhs(rates.size());
                      sample.add_load(traction,rhs);
                      ownership<<(site==0?"first_baseline_cap":"interior_vertex_fan")<<','<<(curved?"cubic":"polyline")
                               <<','<<a<<','<<r<<','<<x[0]<<','<<x[1]<<','<<f.projection.first_vertex<<','<<f.projection.xi
                               <<','<<f.projection.active<<','<<sample.chi<<','<<h/normal_integral<<','<<sample.rate(rates)
                               <<','<<.4+.13*a<<','<<rhs[f.projection.first_vertex]<<','<<rhs[f.projection.first_vertex+1]<<'\n';
                      AssertThrow(f.projection.active==curved && (curved ? sample.chi>0. : sample.chi==0.),
                                  ExcMessage("Lost the finite-support vertex-fan counterexample."));
                    }
                  }
              }
            const double a=.23*angles[1],r=.017;
            const auto foot=cubic.project(circle(a,r));
            Stress stress;
            stress[0][0]=3.;
            stress[1][1]=-3.;
            stress[0][1]=2.;
            const auto j=foot.projection.first_vertex;
            negative<<n<<','<<j<<','<<a<<','<<r<<','<<(stress*PlanarFaultFrame<2>::shear_plane(line.segment(j).tangent))
                    <<','<<(stress*PlanarFaultFrame<2>::shear_plane(foot.tangent))<<','
                    <<rates[j]+foot.parameter*(rates[j+1]-rates[j])<<','<<foot.projection.interpolate(rates[j],rates[j+1])<<'\n';
          }
      }
    if (rank==0)
      {
        rows.close();
        cost.close();
        negative.close();
        ownership.close();
        AssertThrow(rows && cost && negative && ownership,ExcIO());
      }
  }
}
