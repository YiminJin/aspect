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
    using Rows = PhaseField::FractureRows;
    const CohesiveMaxwell law
    {
      1.e6,1.e6,12.
    };
    constexpr double beta = 1.e5, Kf = 3.;

    Stress shear_plane()
    {
      Stress plane;
      plane[0][1] = .5;
      return plane;
    }

    const Stress plane = shear_plane();

    void points(std::ostream &out)
    {
      const double phases[] = {0.,1.e-12,1.e-9,1.e-6,.001,.02};
      const double loads[] = {900.,-900.,125.,0.};
      for (const double predictor : loads)
        for (const double phase : phases)
          {
            const MaxwellState old
            {
              400.*plane, {}
            };
            const double h = .25;
            const double gradient = (predictor-160.)/2.e5;
            const auto response = law.response(old,h*gradient*plane,phase,h,plane,125.);
            const auto tangent = law.derivative(response,h*.001*plane,.17,h,plane,70.);
            out << "point " << predictor << ' ' << phase << ' ' << response.force << ' '
                << 2.*(response.cohesive_strain*plane) << ' ' << response.rate << ' '
                << response.stress *plane << ' ' << response.driving << ' '
                << law.cohesive_energy(response.cohesive_strain,phase) << ' '
                << tangent.slip_strain << ' ' << tangent.rate << ' ' << tangent.driving << '\n';
            if (phase>=.001)
              {
                const auto at = [&](const double step)
                {
                  return law.response(old,h*(gradient+.001*step)*plane,phase+.17*step,
                                      h,plane,125.+70.*step);
                };
                const double steps[] = {2.e-5,2.e-6,2.e-7};
                for (const double step : steps)
                  {
                    const auto left = at(-step), right = at(step);
                    out << "tangent " << predictor << ' ' << phase << ' ' << step << ' '
                        << (right.slip_strain-left.slip_strain)/(2.*step) << ' '
                        << (right.rate-left.rate)/(2.*step) << ' '
                        << (right.driving-left.driving)/(2.*step) << '\n';
                  }
              }
          }

      // Also check whether the exact-zero test survives norm underflow.
      const double invalid[] = {1.e-6,1.e-200};
      for (const double strain : invalid)
        {
          bool rejected = false;
          try
            {
              law.cohesive_energy(strain*plane,0.);
            }
          catch (const ExceptionBase &)
            {
              rejected = true;
            }
          out << "invalid " << strain << ' ' << rejected << '\n';
        }
    }

    struct State
    {
      double phase;
      MaxwellState history;
    };

    // On a uniform patch the only unknown is the constant stage phase.
    // Assemble all rows at every iterate and check the individual obstacles.
    State uniform_step(const State &parent, const double dt, const double gradient,
                       const Rows &rows, const unsigned int size, const MPI_Comm comm,
                       const std::string &label, std::ostream &out)
    {
      const double h = .5*dt;
      const double lower = parent.phase, upper = .5*(1.+lower);
      double phase = lower;
      Vector<double> stage(size), residual(size);
      for (unsigned int it=0; it<32; ++it)
        {
          const auto r = law.response(parent.history,h*gradient*plane,phase,h,plane,0.);
          std::fill(stage.begin(),stage.end(),phase);
          residual = 0.;
          rows.add_residual_and_tangent(stage,residual);
          double total = 0., error = 0.;
          for (const auto &[i,mass] : rows.mass)
            {
              residual[i] -= mass*r.driving/Kf;
              total += residual[i];
              error = std::max(error,std::abs(PhaseField::projected_gradient(phase,residual[i],mass,lower,upper)));
            }
          total = Utilities::MPI::sum(total,comm)/2.;
          error = Utilities::MPI::max(error,comm);
          if (error < 2.e-12)
            {
              const State endpoint
              {
                2.*phase-lower,
                {
                  2.*r.stress-parent.history.stress,
                  2.*r.cohesive_strain-parent.history.cohesive_strain
                }
              };
              AssertThrow(endpoint.phase >= lower && endpoint.phase<1.,ExcInternalError());
              const auto &end = endpoint.history;
              out << "uniform " << label << ' ' << dt << ' ' << gradient << ' ' << it << ' '
                  << phase << ' ' << r.stress *plane << ' ' << 2.*(r.cohesive_strain*plane) << ' '
                  << r.rate << ' ' << r.driving << ' ' << error << ' ' << total << ' '
                  << endpoint.phase << ' ' << end.stress *plane << ' ' << 2.*(end.cohesive_strain*plane)
                  << ' ' << law.cohesive_energy(end.cohesive_strain,endpoint.phase) << '\n';
              return endpoint;
            }
          const double slope = -law.derivative(r,Stress(),1.,h,plane,0.).driving/Kf;
          AssertThrow(slope>0.,ExcInternalError());
          phase = std::clamp(phase-total/slope,lower,upper);
        }
      AssertThrow(false,ExcMessage("Uniform iteration failed."));
      return parent;
    }

    void uniform(const Rows &rows, const unsigned int size, const MPI_Comm comm, std::ostream &out)
    {
      const State parent
      {
        0., {400.*plane,{}}
      };
      const double ratios[] = {0.,.8,.999999,1.,1.000001,1.6};
      unsigned int id = 0;
      for (const double ratio : ratios)
        {
          const double g = (std::sqrt(ratio*5.e5)-160.)/2.e5;
          uniform_step(parent,.5,g,rows,size,comm,"ratio"+std::to_string(id++),out);
        }
      const double g = (std::sqrt(8.e5)-160.)/2.e5;
      uniform_step({0.,{-400.*plane,{}}},.5,-g,rows,size,comm,"reverse",out);
      // Veto a solved trial. Only assignment to accepted publishes a state.
      State accepted = parent;
      uniform_step(accepted,.5,g,rows,size,comm,"veto",out);
      accepted = uniform_step(accepted,.25,g,rows,size,comm,"retry",out);
      uniform_step(accepted,.25,g,rows,size,comm,"finish",out);
      for (unsigned int n=1; n<=64; n*=2)
        {
          accepted = parent;
          for (unsigned int j=0; j<n; ++j)
            accepted = uniform_step(accepted,.5/n,g,rows,size,comm,std::to_string(n)+"_"+std::to_string(j),out);
        }
    }

    struct Cell
    {
      Point<2> lo;
      double width;
      std::array<unsigned int,9> index;
    };

    // Read only the phase and velocity gradient from the reduced solve.
    // Reproject the free mechanical response and solve for the line rate.
    void trial(std::istream &in, std::ostream &out, const std::string &name,
               const unsigned int n, const Rows &rows, const std::vector<Cell> &cells,
               const std::vector<unsigned int> &transverse, const MPI_Comm comm)
    {
      unsigned int order;
      double initial;
      in >> order >> initial;
      Vector<double> old(3*n), mid(3*n), gradient(2*n);
      for (auto *v :
           {
             &old,&mid,&gradient
           })
        for (auto &x : *v)
          in >> x;
      AssertThrow(in.good(),ExcMessage("Incomplete transverse data."));
      MaterialFaultTrace<2> curve;
      curve.initialize({0.,0.}, {2.,1.}, {{0.,.5},{2.,.5}},0.,1.);
      NodalCohesiveTransfer transfer(curve);
      const QGauss<1> along(2), normal(order);
      const MaxwellState parent
      {
        2.*initial *plane, {}
      };
      Vector<double> stage(transverse.size()), incoming(stage.size()), end(stage.size()), residual(stage.size());
      for (unsigned int i=0; i<stage.size(); ++i)
        {
          stage[i] = mid[transverse[i]];
          incoming[i] = old[transverse[i]];
          end[i] = 2.*stage[i]-incoming[i];
        }
      rows.add_residual_and_tangent(stage,residual);
      Vector<double> rates(2);
      unsigned int omitted = 0, active = 0;
      double foot_error = 0., power = 0., stored = 0., native_rate = 0.;
      for (unsigned int pass=0; pass<2; ++pass)
        {
          if (pass==1)
            {
              transfer.sum(comm);
              transfer.inverse_rate_operator(beta).vmult(rates,transfer.load);
            }
          for (const auto &cell : cells)
            for (unsigned int q=0; q<order; ++q)
              {
                const double y = normal.point(q)[0];
                const double by[] = {(1.-y) *(1.-y),2.*y *(1.-y),y*y};
                const unsigned int k = std::lround(n*cell.lo[1]);
                const double g = gradient[2*k]+(2.*y-1.)*gradient[2*k+1];
                for (unsigned int p=0; p<2; ++p)
                  {
                    const double x = along.point(p)[0];
                    const double bx[] = {(1.-x) *(1.-x),2.*x *(1.-x),x*x};
                    const Point<2> position = cell.lo+cell.width*Point<2>(x,y);
                    const auto foot = curve.project(position);
                    foot_error = std::max(foot_error,std::abs(foot.xi-position[0]/2.));
                    if (!foot.active)
                      ++omitted;
                    const double area = cell.width*cell.width*along.weight(p)*normal.weight(q);
                    double phase = 0., endpoint = 0.;
                    for (unsigned int j=0; j<9; ++j)
                      {
                        phase += by[j/3]*bx[j%3]*stage[cell.index[j]];
                        endpoint += by[j/3]*bx[j%3]*end[cell.index[j]];
                      }
                    const double f = pass==0 ? 0. : beta*foot.interpolate(rates);
                    const auto r = law.response(parent,.25*g*plane,phase,.25,plane,f);
                    if (pass==0)
                      transfer.add(foot,area,r.rate,r.fraction/2.e5);
                    else
                      {
                        active += (position[1]>.75 && phase>0.);
                        for (unsigned int j=0; j<9; ++j)
                          residual[cell.index[j]] -= area*by[j/3]*bx[j%3]*r.driving/Kf;
                        stored += area*law.cohesive_energy(2.*r.cohesive_strain,endpoint);
                        native_rate += area*r.rate;
                        power += area*f*r.rate;
                      }
                  }
              }
        }
      double energy = 0., change = 0., error = 0., work = 0.;
      rows.add_energy_and_change(end,incoming,Kf,energy,change);
      for (const auto &[i,mass] : rows.mass)
        {
          error = std::max(error,std::abs(PhaseField::projected_gradient(stage[i],residual[i],mass,
                                                                         incoming[i],.5*(1.+incoming[i]))));
          work += Kf*residual[i]*(end[i]-incoming[i]);
          out << "row " << name << ' ' << transverse[i] << ' ' << residual[i] << ' ' << mass << '\n';
        }
      out << "case " << name << ' ' << rates[0] << ' ' << rates[1] << ' ' << native_rate << ' '
          << power << ' ' << stored << ' ' << energy << ' ' << change << ' ' << error << ' ' << work << ' '
          << omitted << ' ' << foot_error << ' ' << active << '\n';
    }
  }

  template <int dim>
  class ActivationProbe : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim==2)
          {
            const auto comm = this->get_mpi_communicator();
            const auto rank = Utilities::MPI::this_mpi_process(comm);
            std::ofstream out(this->get_output_directory()+"stage7-"+std::to_string(rank)+".txt");
            out << std::setprecision(17);
            const auto field = this->introspection().compositional_index_for_name("phase_field");
            const auto component = this->introspection().component_indices.compositional_fields[field];
            const auto block = this->introspection().block_indices.compositional_fields[field];
            const auto offset = this->get_solution().get_block_indices().block_start(block);
            const auto size = this->get_solution().block(block).size();
            const auto n = std::lround(std::sqrt(size/18.));
            const auto &fe = this->get_fe();
            std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
            std::vector<Cell> cells;
            std::vector<unsigned int> transverse(size);
            for (const auto &cell : this->get_dof_handler().active_cell_iterators())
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
            const Rows rows(*this,field);
            std::ifstream in("trials.txt");
            if (!in)
              {
                if (n==8)
                  {
                    points(out);
                    uniform(rows,size,comm,out);
                  }
                // Restrict the true two-dimensional rows to x-constant fields.
                for (const auto &[i,mass] : rows.mass)
                  out << "mass " << transverse[i] << ' ' << mass << '\n';
                for (const auto &[ij,value] : rows.stiffness)
                  if (value!=0.)
                    out << "matrix " << transverse[ij.first] << ' ' << transverse[ij.second] << ' ' << value << '\n';
              }
            else
              {
                std::string name;
                while (in >> name)
                  trial(in,out,name,n,rows,cells,transverse,comm);
              }
            AssertThrow(out.good(),ExcMessage("Stage 7 output failed."));
          }
        return {"Stage 7","fixed frame"};
      }
  };

  ASPECT_REGISTER_POSTPROCESSOR(ActivationProbe, "first activation probe",
                                "Private prescribed-plane activation checks at initialization.")
}
