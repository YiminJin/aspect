/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/rheology/cohesive_maxwell.h>
#include <aspect/phase_field/fracture_rows.h>
#include <aspect/postprocess/interface.h>
#include <aspect/reconstructed_fault/nodal_cohesive_transfer.h>
#include <deal.II/base/quadrature_lib.h>
#include <fstream>
#include <iomanip>

namespace aspect::Postprocess
{
  namespace
  {
    using namespace GrowingFault;
    constexpr double kappa = 2.e5;
    const Stress plane = []()
    {
      Stress p;
      p[0][1] = .5;
      return p;
    }();

    struct Sample
    {
      double z, weight, phase, axial, normal, shear, pressure, traction, rate;
    };

    // One physical period. Use exact harmonic gradients, then separately
    // test the resistance interpolated by the actual Q1 projection.
    void harmonic(const std::vector<Sample> &points,
                  const double ell, const double force, const double sign,
                  const unsigned int count, const MPI_Comm comm, std::ostream &out)
    {
      const auto rank = Utilities::MPI::this_mpi_process(comm);
      const auto ranks = Utilities::MPI::n_mpi_processes(comm);
      const CohesiveMaxwell law
      {
        1.e6,1.e6,24./ell
      };
      const double dx = 2.*numbers::PI/count;
      std::vector<Point<2>> vertices;
      Vector<double> f(count+1),rate_moment(count+1);
      const double projection = 6.*(1.-std::cos(dx))/(dx*dx*(2.+std::cos(dx)));
      for (unsigned int j=0; j<=count; ++j)
        {
          vertices.emplace_back(j*dx,0.);
          f[j] = sign*force*projection*std::cos(j*dx);
        }
      MaterialFaultTrace<2> curve;
      curve.initialize({0.,-1.}, {2.*numbers::PI,2.},vertices,0.,1.);
      NodalCohesiveTransfer transfer(curve);
      QGauss<1> quad(6);
      double stress_error = 0., rate_error = 0., strain_error = 0., foot_error = 0.;
      double native = 0., contribution = 0., interpolation = 0., shape_error = 0.;
      for (unsigned int j=rank; j<count; j+=ranks)
        for (unsigned int i=0; i<quad.size(); ++i)
          {
            const double xi = (j+quad.point(i)[0])*dx;
            const double cosine = sign*std::cos(xi), sine = sign*std::sin(xi);
            for (const auto &sample : points)
              {
                const auto foot = curve.project({xi,sample.z});
                AssertThrow(foot.active && foot.first_vertex==j,ExcInternalError());
                foot_error = std::max(foot_error,std::abs(foot.xi-quad.point(i)[0]));
                const double area = quad.weight(i)*dx*sample.weight;
                const double third = (sample.axial+sample.normal)*sine/3.;
                Stress strain;
                strain[0][0] = sample.axial*sine-third;
                strain[1][1] = sample.normal*sine-third;
                strain[2][2] = -third;
                strain[0][1] = .5*sample.shear*cosine;
                const auto response = [&](const double resistance)
                {
                  return law.response({},.25*strain,sample.phase,.25,plane,resistance);
                };
                const auto exact = response(force*cosine);
                const double q = sample.rate*cosine;
                const double pressure = kappa*sample.pressure*sine;
                stress_error = std::max(stress_error,std::abs(exact.stress*plane-kappa*sample.traction*cosine));
                for (unsigned int axis=0; axis<3; ++axis)
                  stress_error = std::max(stress_error,std::abs((exact.stress[axis][axis]-pressure)
                                                                -(2.*kappa*strain[axis][axis]-pressure)));
                rate_error = std::max(rate_error,std::abs(exact.rate-q));
                strain_error = std::max(strain_error,std::abs(2.*(exact.cohesive_strain*plane)-.2*q));
                strain_error = std::max(strain_error,std::abs(4.*(exact.cohesive_strain*plane)-.4*q));
                const auto free = response(0.);
                transfer.add(foot,area,free.rate,free.fraction/kappa);
                const double resistance = foot.interpolate(f);
                const double discrete = response(resistance).rate;
                foot.add_to_vertex_moments(rate_moment,discrete,area);
                interpolation += area*std::pow(resistance-force*cosine,2);
                shape_error += area*std::pow(discrete-exact.rate,2);
                contribution += area*std::abs(discrete);
                native += area*resistance*discrete;
              }
          }
      transfer.sum(comm);
      out << "mode " << ell << ' ' << sign << ' ' << count << ' ' << stress_error << ' '
          << rate_error << ' ' << strain_error << ' ' << foot_error << ' ' << contribution << ' '
          << native << ' ' << interpolation << ' ' << shape_error << '\n';
      for (unsigned int i=0; i<=count; ++i)
        {
          out << "moment " << i << ' ' << f[i] << ' ' << rate_moment[i] << ' ' << transfer.load[i] << '\n';
          for (unsigned int j=0; j<=count; ++j)
            if (transfer.mass(i,j)!=0. || transfer.mobility(i,j)!=0.)
              out << "matrix " << i << ' ' << j << ' ' << transfer.mass(i,j) << ' ' << transfer.mobility(i,j) << '\n';
        }
    }

    struct Cell
    {
      Point<2> lo;
      double width;
      std::array<unsigned int,9> index;
    };

    // Owned Bernstein cells and row restriction as in Stage 7. The incoming
    // stress and cohesive strain may now vary at each transverse point.
    void slab(std::istream &in, std::ostream &out, const SimulatorAccess<2> &sim)
    {
      const auto comm = sim.get_mpi_communicator();
      const auto field = sim.introspection().compositional_index_for_name("phase_field");
      const auto component = sim.introspection().component_indices.compositional_fields[field];
      const auto block = sim.introspection().block_indices.compositional_fields[field];
      const auto offset = sim.get_solution().get_block_indices().block_start(block);
      const auto size = sim.get_solution().block(block).size();
      const auto n = std::lround(std::sqrt(size/18.));
      const auto &fe = sim.get_fe();
      std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
      std::vector<Cell> cells;
      std::vector<unsigned int> transverse(size);
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            const auto box = cell->bounding_box().get_boundary_points();
            Cell data {box.first,box.second[0]-box.first[0],{}};
            cell->get_dof_indices(indices);
            for (unsigned int j=0; j<9; ++j)
              {
                const auto i = indices[fe.component_to_system_index(component,j)]-offset;
                data.index[j] = i;
                transverse[i] = 3*std::lround(n*box.first[1])+j/3;
              }
            cells.push_back(data);
          }
      Utilities::MPI::sum(transverse,comm,transverse);
      const PhaseField::FractureRows rows(sim,field);
      MaterialFaultTrace<2> curve;
      curve.initialize({0.,0.}, {2.,1.}, {{0.,.5},{2.,.5}},0.,1.);
      std::string name;
      double ell,h;
      unsigned int order;
      while (in >> name >> ell >> h >> order)
        {
          const double Kf = 6./ell;
          const CohesiveMaxwell law
          {
            1.e6,1.e6,24./ell
          };
          Vector<double> old(3*n),mid(3*n),gradient(2*n),stress(n*order),strain(n*order);
          for (auto *data :
               {
                 &old,&mid,&gradient,&stress,&strain
               })
            for (auto &value : *data)
              in >> value;
          AssertThrow(in.good(),ExcMessage("Incomplete slab state."));
          Vector<double> incoming(size),stage(size),endpoint(size),surface(size),residual(size);
          for (unsigned int i=0; i<size; ++i)
            {
              incoming[i] = old[transverse[i]];
              stage[i] = mid[transverse[i]];
              endpoint[i] = 2.*stage[i]-incoming[i];
            }
          rows.add_residual_and_tangent(stage,surface);
          residual = surface;
          const QGauss<1> along(2),normal(order);
          NodalCohesiveTransfer transfer(curve);
          Vector<double> rates(2);
          double power = 0., work = 0., error = 0., foot_error = 0., area_sum = 0.;
          for (unsigned int pass=0; pass<2; ++pass)
            {
              if (pass==1)
                {
                  transfer.sum(comm);
                  transfer.inverse_rate_operator(1.e5).vmult(rates,transfer.load);
                }
              for (const auto &cell : cells)
                for (unsigned int q=0; q<order; ++q)
                  {
                    const double y = normal.point(q)[0];
                    const double by[] = {(1.-y) *(1.-y),2.*y *(1.-y),y*y};
                    const unsigned int k = std::lround(n*cell.lo[1]);
                    const double g = gradient[2*k]+(2.*y-1.)*gradient[2*k+1];
                    const unsigned int point = order*k+q;
                    const MaxwellState parent
                    {
                      2.*stress[point]*plane,strain[point]*plane
                    };
                    for (unsigned int p=0; p<along.size(); ++p)
                      {
                        const double x = along.point(p)[0];
                        const double bx[] = {(1.-x) *(1.-x),2.*x *(1.-x),x*x};
                        const auto position = cell.lo+cell.width*Point<2>(x,y);
                        const auto foot = curve.project(position);
                        AssertThrow(foot.active,ExcInternalError());
                        foot_error = std::max(foot_error,std::abs(foot.xi-position[0]/2.));
                        const double area = cell.width*cell.width*along.weight(p)*normal.weight(q);
                        double phase = 0.;
                        for (unsigned int j=0; j<9; ++j)
                          phase += by[j/3]*bx[j%3]*stage[cell.index[j]];
                        const double f = pass==0 ? 0. : 1.e5*foot.interpolate(rates);
                        const auto r = law.response(parent,h*g*plane,phase,h,plane,f);
                        if (pass==0)
                          transfer.add(foot,area,r.rate,r.fraction/(1.e6*h*law.relaxation(h)));
                        else
                          {
                            for (unsigned int j=0; j<9; ++j)
                              residual[cell.index[j]] -= area*by[j/3]*bx[j%3]*r.driving/Kf;
                            power += area*f*r.rate;
                            area_sum += area;
                          }
                      }
                  }
            }
          double energy = 0.,change = 0.;
          rows.add_energy_and_change(endpoint,incoming,Kf,energy,change);
          for (const auto &[i,mass] : rows.mass)
            {
              const double projected = PhaseField::projected_gradient(stage[i],residual[i],mass,
                                                                      incoming[i],.5*(1.+incoming[i]));
              error = std::max(error,std::abs(projected));
              work += Kf*residual[i]*(endpoint[i]-incoming[i]);
              out << "row " << transverse[i] << ' ' << mass << ' ' << surface[i] << ' '
                  << residual[i] << ' ' << projected << '\n';
            }
          out << "case " << name << ' ' << rates[0] << ' ' << rates[1] << ' ' << energy << ' '
              << change << ' ' << work << ' ' << power << ' ' << error << ' ' << foot_error << ' ' << area_sum << '\n';
        }
    }
  }

  template <int dim>
  class ThinFaultProbe : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim==2)
          {
            const auto comm = this->get_mpi_communicator();
            std::ofstream out(this->get_output_directory()+"thin-"+std::to_string(Utilities::MPI::this_mpi_process(comm))+".txt");
            out << std::setprecision(17);
            std::ifstream modes("harmonics.txt"),cases("slab.txt");
            AssertThrow(modes.good()!=cases.good(),ExcInternalError());
            if (cases)
              slab(cases,out,*this);
            else
              {
                double ell,force;
                unsigned int size;
                while (modes >> ell >> size >> force)
                  {
                    std::vector<Sample> samples(size);
                    for (auto &v : samples)
                      modes >> v.z >> v.weight >> v.phase >> v.axial >> v.normal >> v.shear
                            >> v.pressure >> v.traction >> v.rate;
                    AssertThrow(modes.good(),ExcInternalError());
                    for (const unsigned int count :
                    {
                      8,32,128
                    })
                    for (const double sign :
                    {
                      1.,-1.
                    })
                    harmonic(samples,ell,force,sign,count,comm,out);
                  }
              }
            AssertThrow(out.good(),ExcInternalError());
          }
        return {"Thin fault","fixed frame"};
      }
  };

  ASPECT_REGISTER_POSTPROCESSOR(ThinFaultProbe,"thin fault probe","Private operator verification at initialization.")
}
