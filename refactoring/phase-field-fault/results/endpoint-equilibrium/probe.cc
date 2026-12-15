/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/rheology/fault_maxwell.h>
#include <aspect/material_model/rheology/curve_rate_state.h>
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
    const Stress plane = []()
    {
      Stress p;
      p[0][1] = .5;
      return p;
    }();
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
      constexpr unsigned int n = 128;
      constexpr double height = .25, width = .25, dz = height/n;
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
                transverse[i] = 3*std::lround(box.first[1]/dz)+j/3;
              }
            cells.push_back(data);
          }
      Utilities::MPI::sum(transverse,comm,transverse);
      const PhaseField::FractureRows rows(sim,field);
      MaterialFaultTrace<2> curve;
      curve.initialize({0.,0.}, {width,height}, {{0.,height/2},{width,height/2}},0.,height);
      using namespace MaterialModel::Rheology;
      constexpr double Kf=12., G=1.e6;
      const CohesiveMaxwell law
      {
        G,std::numeric_limits<double>::infinity(),24.
      };
      const QGauss<1> along(2),normal(8);
      std::string label;
      double dt,age,impedance,instantaneous;
      while (in >> label >> dt >> age >> impedance >> instantaneous)
        {
          const double h=dt/2;
          AssertThrow(law.relaxation(h)==1.,ExcInternalError());
          const unsigned int count=n*normal.size();
          Vector<double> old(3*n),current(3*n),stress(count),shear(count),strain(count),final_strain(count),final_phase(3*n);
          for (auto *data :
               {
                 &old,&current,&stress,&shear,&strain,&final_strain,&final_phase
               })
            for (auto &value : *data)
              in >> value;
          AssertThrow(in.good(),ExcMessage("Incomplete section."));
          Vector<double> lower(size),stage(size),endpoint(size),surface(size),residual(size);
          for (unsigned int i=0; i<size; ++i)
            {
              lower[i]=old[transverse[i]];
              stage[i]=current[transverse[i]];
              endpoint[i]=final_phase[transverse[i]];
            }
          rows.add_residual_and_tangent(endpoint,surface);
          residual=surface;
          Vector<double> rates(2),forces(2),end_forces(2);
          NodalCohesiveTransfer transfer(curve);
          CurveRateState friction({.06,.015,.01,.0001,.001,0.},age, {});
          friction.initialize(2);
          double travel=0.,age_change=0.;
          for (unsigned int pass=0; pass<2; ++pass)
            {
              if (pass==1)
                {
                  transfer.sum(comm);
                  if (impedance>=0.)
                    {
                      transfer.inverse_rate_operator(impedance).vmult(rates,transfer.load);
                      forces=rates;
                      forces*=impedance;
                      end_forces=instantaneous*impedance;
                    }
                  else
                    {
                      const auto integrate=[&](const Vector<double> &v,Vector<double> &moments,FullMatrix<double> &tangent)
                      {
                        NodalCohesiveTransfer::integrate_resistance(curve,friction,v,h,200.,moments,tangent);
                      };
                      FullMatrix<double> derivative;
                      AssertThrow(transfer.solve_signed_curve(integrate,rates,forces,derivative),ExcInternalError());
                      // A discarded longer attempt is confined to its own law copy.
                      auto discarded=friction;
                      discarded.accept_rate(0,rates[0],2.*dt);
                      AssertThrow(friction.ages_in_seconds()[0]==age,ExcInternalError());
                      const auto station=friction.curve_material_rates({rates[0],rates[1]});
                      for (unsigned int j=0; j<station.size(); ++j)
                        {
                          friction.accept_rate(j,station[j],dt);
                          travel+=dt*std::abs(station[j])*friction.curve_stations()[j].weight;
                        }
                      age_change=friction.ages_in_seconds()[0]-age;
                      // Project the independently supplied instantaneous endpoint speed
                      // with the updated age, without advancing a second time.
                      Vector<double> final_rates(2),moments(2);
                      final_rates=instantaneous;
                      NodalCohesiveTransfer::integrate_resistance(curve,friction,final_rates,0.,200.,moments,derivative);
                      transfer.inverse_rate_operator(0.).vmult(end_forces,moments);
                    }
                }
              for (const auto &cell : cells)
                for (unsigned int q=0; q<normal.size(); ++q)
                  {
                    const double y=normal.point(q)[0];
                    const double by[]= {(1.-y) *(1.-y),2.*y *(1.-y),y*y};
                    const unsigned int point=normal.size()*std::lround(cell.lo[1]/dz)+q;
                    const MaxwellState parent
                    {
                      2.*stress[point]*plane,shear[point]*plane
                    };
                    for (unsigned int p=0; p<along.size(); ++p)
                      {
                        const double x=along.point(p)[0];
                        const double bx[]= {(1.-x) *(1.-x),2.*x *(1.-x),x*x};
                        const auto foot=curve.project(cell.lo+Point<2>(cell.width*x,dz*y));
                        AssertThrow(foot.active,ExcInternalError());
                        const double area=cell.width*dz*along.weight(p)*normal.weight(q);
                        double phase=0.,incoming=0.,end_phase=0.;
                        for (unsigned int j=0; j<9; ++j)
                          {
                            phase+=by[j/3]*bx[j%3]*stage[cell.index[j]];
                            end_phase+=by[j/3]*bx[j%3]*endpoint[cell.index[j]];
                            incoming+=by[j/3]*bx[j%3]*lower[cell.index[j]];
                          }
                        AssertThrow(incoming>0. || shear[point]==0.,ExcInternalError());
                        const auto r=law.response(parent,strain[point]*plane,phase,h,plane,foot.interpolate(forces));
                        if (pass==0)
                          {
                            transfer.add(foot,area,r.rate,r.fraction/(G*h));
                            continue;
                          }
                        // In the elastic limit response with a full increment solves
                        // the endpoint algebraic constraint. Its rate is an average.
                        const auto end=law.response(parent,final_strain[point]*plane,end_phase,dt,plane,foot.interpolate(end_forces));
                        for (unsigned int j=0; j<9; ++j)
                          residual[cell.index[j]]-=area*by[j/3]*bx[j%3]*end.driving/Kf;
                        const double spring=law.cohesive_energy(end.cohesive_strain,end_phase);
                        out << "point " << point << ' ' << area << ' ' << r.stress *plane << ' ' << 2.*(r.cohesive_strain*plane)
                            << ' ' << end.stress *plane << ' ' << 2.*(end.cohesive_strain*plane)
                            << ' ' << end.driving << ' ' << end.rate *dt << ' ' << spring << ' ' << r.rate << '\n';
                      }
                  }
            }
          double energy=0.,change=0.;
          rows.add_energy_and_change(endpoint,lower,Kf,energy,change);
          for (const auto &[i,mass] : rows.mass)
            out << "row " << transverse[i] << ' ' << mass << ' ' << surface[i] << ' '
                << residual[i] << ' ' << PhaseField::projected_gradient(endpoint[i],residual[i],mass,stage[i],1.) << '\n';
          out << "case " << label << ' ' << energy << ' ' << change << ' ' << rates[0] << ' ' << rates[1]
              << ' ' << forces[0] << ' ' << forces[1] << ' ' << travel << ' ' << age_change << ' ' << end_forces[0] << ' ' << end_forces[1] << '\n';
        }
    }
  }
  template <int dim>
  class SectionProbe : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim==2)
          {
            const auto rank = Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
            std::ofstream out(this->get_output_directory()+"section-"+std::to_string(rank)+".txt");
            out << std::setprecision(17);
            std::ifstream input("states.txt");
            AssertThrow(input.good(),ExcInternalError());
            slab(input,out,*this);
            AssertThrow(out.good(),ExcInternalError());
          }
        return {"Elastic section","history replay"};
      }
  };

  ASPECT_REGISTER_POSTPROCESSOR(SectionProbe,"section probe","Private history replay.")
}
