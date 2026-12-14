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
      constexpr double Kf = 12., h = .25;
      const CohesiveMaxwell law
      {
        1.e6,std::numeric_limits<double>::infinity(),24.
      };
      AssertThrow(law.relaxation(h)==1.,ExcInternalError());
      const QGauss<1> along(2),normal(8);
      double slip,traction;
      while (in >> slip >> traction)
        {
          Vector<double> old(3*n),current(3*n),shear(n*normal.size()),drive(shear.size());
          for (auto *data :
               {
                 &old,&current,&shear,&drive
               })
            for (auto &value : *data)
              in >> value;
          AssertThrow(in.good(),ExcMessage("Incomplete section."));
          Vector<double> lower(size),stage(size),surface(size),residual(size);
          for (unsigned int i=0; i<size; ++i)
            {
              lower[i] = old[transverse[i]];
              stage[i] = current[transverse[i]];
            }
          rows.add_residual_and_tangent(stage,surface);
          residual = surface;
          double integrated = 0., spring = 0., coverage = 0., support = 0.;
          double rate_error = 0., stress_error = 0., shear_error = 0., drive_error = 0., foot_error = 0.;
          for (const auto &cell : cells)
            for (unsigned int q=0; q<normal.size(); ++q)
              {
                const double y = normal.point(q)[0];
                const double by[] = {(1.-y) *(1.-y),2.*y *(1.-y),y*y};
                const auto point = normal.size()*std::lround(cell.lo[1]/dz)+q;
                const MaxwellState parent
                {
                  2.*traction *plane,shear[point]*plane
                };
                for (unsigned int p=0; p<along.size(); ++p)
                  {
                    const double x = along.point(p)[0];
                    const double bx[] = {(1.-x) *(1.-x),2.*x *(1.-x),x*x};
                    const auto position = cell.lo+Point<2>(cell.width*x,dz*y);
                    const auto foot = curve.project(position);
                    AssertThrow(foot.active,ExcInternalError());
                    foot_error = std::max(foot_error,std::abs(foot.xi-position[0]/width));
                    const double area = cell.width*dz*along.weight(p)*normal.weight(q);
                    double phase = 0.;
                    for (unsigned int j=0; j<9; ++j)
                      phase += by[j/3]*bx[j%3]*stage[cell.index[j]];
                    AssertThrow((phase>0.)==(shear[point]>0.),ExcInternalError());
                    // Stationary parent. h supplies API units only, with B exactly one.
                    const auto r = law.response(parent,Stress(),phase,h,plane,0.);
                    const double a = 2.*(r.cohesive_strain*plane);
                    AssertThrow((a>0.)==(phase>0.),ExcInternalError());
                    rate_error = std::max(rate_error,std::abs(r.rate));
                    stress_error = std::max(stress_error,(r.stress-parent.stress).norm());
                    shear_error = std::max(shear_error,std::abs(a-shear[point]));
                    drive_error = std::max(drive_error,std::abs(r.driving-drive[point])/(1.+drive[point]));
                    for (unsigned int j=0; j<9; ++j)
                      residual[cell.index[j]] -= area*by[j/3]*bx[j%3]*r.driving/Kf;
                    integrated += area*a;
                    spring += area*law.cohesive_energy(r.cohesive_strain,phase);
                    coverage += area;
                    if (phase>0.)
                      support += area;
                  }
              }
          double energy = 0.,change = 0.;
          rows.add_energy_and_change(stage,lower,Kf,energy,change);
          for (const auto &[i,mass] : rows.mass)
            out << "row " << transverse[i] << ' ' << mass << ' ' << surface[i] << ' '
                << residual[i] << ' ' << PhaseField::projected_gradient(stage[i],residual[i],mass,lower[i],1.) << '\n';
          out << "case " << slip << ' ' << energy << ' ' << change << ' ' << integrated << ' '
              << spring << ' ' << coverage << ' ' << support << ' ' << rate_error << ' ' << stress_error
              << ' ' << shear_error << ' ' << drive_error << ' ' << foot_error << '\n';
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
        return {"Elastic section","stationary operator check"};
      }
  };

  ASPECT_REGISTER_POSTPROCESSOR(SectionProbe,"section probe","Private stationary elastic replay.")
}
