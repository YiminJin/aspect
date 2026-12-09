/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/postprocess/interface.h>
#include <aspect/reconstructed_fault/nodal_cohesive_transfer.h>
#include <fstream>

namespace aspect::Postprocess
{
  namespace
  {
    constexpr double length=.8, width=.105, speed=.02, impedance=30000.;
    const std::array<double,4> knots= {{0.,.25,.625,1.}};
    const std::array<double,4> velocities= {{0.,speed,-.5*speed,0.}};

    // The prescribed continuum fields do not use the transfer's projection.
    double manufactured_rate(const double s, const double n)
    {
      if (s<0. || s>length || std::abs(n)>width)
        return 0.;
      const unsigned int j=(s<knots[1]*length ? 0 : s<knots[2]*length ? 1 : 2);
      const double u=(s/length-knots[j])/(knots[j+1]-knots[j]);
      return (velocities[j]+u*(velocities[j+1]-velocities[j]))*15./(16.*width)*std::pow(1.-n*n/(width*width),2);
    }

    MaterialFaultTrace<2>::Projection transfer_foot(const MaterialFaultTrace<2> &trace,
                                                    const Point<2>              &point,
                                                    const bool                   vertical)
    {
      auto foot=trace.project(point);
      if (vertical && foot.active)
        {
          // Change just the interpolation coordinate, including its element.
          const auto &origin=trace.labels().front().position;
          const double s=(point[0]-origin[0])/trace.segment(0).tangent[0];
          const auto wrong=trace.project(origin+std::clamp(s,0.,length)*trace.segment(0).tangent);
          foot.first_vertex=wrong.first_vertex;
          foot.xi=wrong.xi;
        }
      return foot;
    }
  }

  template <int dim>
  class NodalOperatorTest : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim==2)
          {
            const auto comm=this->get_mpi_communicator();
            const auto rank=Utilities::MPI::this_mpi_process(comm);
            std::ofstream out;
            if (rank==0)
              {
                out.open(this->get_output_directory()+"operator.csv");
                out << std::setprecision(17) << "angle,along,across,split,subdiv,vertical,node,row,rate,bulk_power,nodal_power,area,active_owners,points,seconds,probe_minus,probe_plus,xi_minus,xi_plus\n";
              }
            for (const unsigned int angle :
            {
              0u,45u
            })
            {
              const double c=std::sqrt(.5);
              const Tensor<1,2> t=angle==0 ? Tensor<1,2>({1.,0.}) : Tensor<1,2>({c,c});
              const Tensor<1,2> m({-t[1],t[0]});
              for (const auto &shift :
              {
                std::pair {0.,0.},std::pair {.033,0.},std::pair {0.,.047}
              })
              {
                const Point<2> start=Point<2>(.613,.197)+shift.first*t+shift.second*m;
                std::vector<Point<2>> vertices;
                for (const double s : knots) vertices.push_back(start+s*length*t);
                MaterialFaultTrace<2> trace;
                trace.initialize(Point<2>(),Point<2>(2.,1.),vertices,0.,width,true);
                for (const bool vertical :
                {
                  false,true
                })
                for (const bool split :
                {
                  false,true
                })
                for (const unsigned int subdiv :
                {
                  1u,2u,4u
                })
                {
                  if (vertical && (!angle || !split)) continue;
                  GrowingFault::NodalCohesiveTransfer transfer(trace);
                  const QGauss<2> gauss(5);
                  const double clock=MPI_Wtime();
                  double area=0.,power=0.;
                  unsigned int points=0;
                  for (const auto &cell : this->get_dof_handler().active_cell_iterators())
                    if (cell->is_locally_owned())
                      {
                        const auto edge=(cell->vertex(3)-cell->vertex(0))/subdiv;
                        for (unsigned int i=0; i<subdiv; ++i)
                          for (unsigned int j=0; j<subdiv; ++j)
                            {
                              const Point<2> lo=cell->vertex(0)+Tensor<1,2>({i *edge[0],j *edge[1]});
                              const auto cut=split ? trace.cut_quadrature(lo,lo+edge) : Quadrature<2>();
                              const auto &rule=cut.size() ? cut : gauss;
                              points+=rule.size();
                              for (unsigned int q=0; q<rule.size(); ++q)
                                {
                                  const Point<2> x(lo[0]+edge[0]*rule.point(q)[0],lo[1]+edge[1]*rule.point(q)[1]);
                                  const double w=rule.weight(q)*edge[0]*edge[1];
                                  const auto p=transfer_foot(trace,x,vertical);
                                  if (!p.active) continue;
                                  const double r=manufactured_rate((x-start)*t,(x-start)*m);
                                  const auto k=p.first_vertex;
                                  const double f=impedance*p.interpolate(velocities[k],velocities[k+1]);
                                  area+=w;
                                  power+=w*f*r;
                                  transfer.add(p,w,r,0.);
                                }
                            }
                      }
                  const auto owners=Utilities::MPI::sum(static_cast<unsigned int>(area>0.),comm);
                  area=Utilities::MPI::sum(area,comm);
                  power=Utilities::MPI::sum(power,comm);
                  points=Utilities::MPI::sum(points,comm);
                  transfer.sum(comm);
                  Vector<double> rate(4);
                  transfer.inverse_rate_operator(0.).vmult(rate,transfer.load);
                  Vector<double> nodal_force(4),mass_rate(4);
                  for (unsigned int k=0; k<4; ++k) nodal_force[k]=impedance*velocities[k];
                  transfer.mass.vmult(mass_rate,rate);
                  const double nodal_power=nodal_force*mass_rate;
                  std::array<double,2> probes,xi;
                  for (unsigned int i=0; i<2; ++i)
                    {
                      const double d=std::min(width/2.,length/32.);
                      const auto p=transfer_foot(trace,start+7.*length/16.*t+(i==0?-d:d)*m,vertical);
                      AssertThrow(p.active && p.first_vertex==1,ExcInternalError());
                      probes[i]=impedance*p.interpolate(velocities[1],velocities[2]);
                      xi[i]=p.xi;
                    }
                  const double seconds=Utilities::MPI::max(MPI_Wtime()-clock,comm);
                  if (rank==0)
                    for (unsigned int k=0; k<4; ++k)
                      out << angle << ',' << shift.first << ',' << shift.second << ',' << split << ',' << subdiv << ',' << vertical
                          << ',' << k << ',' << transfer.load[k] << ',' << rate[k] << ',' << power << ',' << nodal_power << ',' << area
                          << ',' << owners << ',' << points << ',' << seconds << ',' << probes[0] << ',' << probes[1] << ',' << xi[0] << ',' << xi[1] << '\n';
                }
              }
            }
          }
        return {};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(NodalOperatorTest,"nodal cohesive operator test","Signed nodal transfer on an interior material band.")
}
