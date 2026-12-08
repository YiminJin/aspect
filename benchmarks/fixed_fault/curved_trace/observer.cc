/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include "pilot.h"
#include <aspect/reconstructed_fault/phase_profile.h>
#include <aspect/utilities.h>
#include <deal.II/fe/fe_values.h>
#include <fstream>
#include <iomanip>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator_access.h>

namespace aspect::Postprocess
{
  template <int dim>
  class CurveTransfer : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      static void declare_parameters(ParameterHandler &prm)
      {
        prm.enter_subsection("Postprocess");
        prm.enter_subsection("Prescribed curve experiment");
        prm.declare_entry("Spans","4,8,16,32,64",Patterns::List(Patterns::Integer(2)),
                          "Numbers of spans for the paired polyline and cubic tests.");
        prm.declare_entry("Quadrature order","8",Patterns::Integer(2),
                          "Gauss order on angular panels. Twice this order is used through the normal support.");
        prm.declare_entry("Cost repetitions","7",Patterns::Integer(1),
                          "Number of timed projection batches after warming each representation.");
        prm.leave_subsection();
        prm.leave_subsection();
      }

      void parse_parameters(ParameterHandler &prm) override
      {
        prm.enter_subsection("Postprocess");
        prm.enter_subsection("Prescribed curve experiment");
        spans=Utilities::string_to_unsigned_int(Utilities::split_string_list(prm.get("Spans")));
        order=prm.get_integer("Quadrature order");
        repeats=prm.get_integer("Cost repetitions");
        prm.leave_subsection();
        prm.leave_subsection();
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim==2)
          {
            AssertThrow(this->get_timestep_number()==0, ExcMessage("The prescribed-curve experiment runs at initialization."));
            std::vector<std::pair<Point<2>,Point<2>>> owned;
            for (const auto &cell : this->get_dof_handler().active_cell_iterators())
              if (cell->is_locally_owned())
                owned.emplace_back(cell->vertex(0),cell->vertex(3));
            CurvePilot::run(this->get_output_directory(),this->get_mpi_communicator(),owned,spans,order,repeats);
          }
        return {"Prescribed curve experiment","wrote paired projection, load and cost measurements"};
      }

    private:
      std::vector<unsigned int> spans;
      unsigned int order,repeats;
  };
  ASPECT_REGISTER_POSTPROCESSOR(CurveTransfer,"prescribed curve experiment",
                                "Compare prescribed curves through the oriented mature fault transfer.")
}

namespace aspect::Postprocess
{
  /** Exercise the ordinary initializer and finite-cap sample on a DG0 phase
   * band, independently of the pilot's supplied analytic normal integral. */
  template <int dim>
  class FiniteCurveProfile : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim==2)
          {
            const auto circle=[](const double a,const double r)
            {
              return Point<2>(.6+(1.-r)*std::sin(a),1.5-(1.-r)*std::cos(a));
            };
            std::vector<Point<2>> vertices;
            std::vector<double> rates;
            for (unsigned int j=0; j<=8; ++j)
              {
                const double u=j/8.;
                const double a=numbers::PI*.5*(u+.18*std::sin(2.*numbers::PI*u)/(2.*numbers::PI));
                vertices.push_back(circle(a,0.));
                rates.push_back(.4+.13*a);
              }
            MaterialFaultTrace<2> trace;
            trace.initialize(Point<2>(0,0),Point<2>(2,2),vertices,0.,.04,true);
            FaultPhaseProfile<2> profile(trace);
            const unsigned int field=this->introspection().compositional_index_for_name("phase");
            profile.initialize(*this,field,this->get_solution(),1.);
            const auto rank=dealii::Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
            std::ofstream file(this->get_output_directory()+"finite-profile-r"+std::to_string(rank)+".csv");
            file<<std::setprecision(17)<<"sample,theta,r,x,y,phase,span,xi,active,chi,supplied_chi,rate,row0,row1\n";
            const std::array<std::pair<double,double>,4> sites= {{{.00005,-.006},{numbers::PI/4.,-.006},{.34,.002},{1.19,-.002}}};
            unsigned int count=0;
            for (unsigned int i=0; i<sites.size(); ++i)
              {
                const auto [a,r]=sites[i];
                const auto x=circle(a,r);
                for (const auto &cell:this->get_dof_handler().active_cell_iterators())
                  if (cell->is_locally_owned() && cell->bounding_box().point_inside(x))
                    {
                      const auto unit=this->get_mapping().transform_real_to_unit_cell(cell,x);
                      if (!(unit[0]>=0. && unit[0]<1. && unit[1]>=0. && unit[1]<1.))
                        continue;
                      FEValues<2> fe(this->get_mapping(),this->get_fe(),Quadrature<2>(unit),update_values);
                      fe.reinit(cell);
                      std::vector<double> phi(1);
                      fe[this->introspection().extractors.compositional_fields[field]].get_function_values(this->get_solution(),phi);
                      const auto native=profile.sample(x,phi[0]);
                      const auto supplied=profile.sample(x,phi[0],trace.project(x));
                      std::vector<double> rows(rates.size());
                      native.add_load(1.,rows);
                      const auto &p=native.foot;
                      file<<i<<','<<a<<','<<r<<','<<x[0]<<','<<x[1]<<','<<phi[0]<<','<<p.first_vertex<<','<<p.xi<<','
                          <<p.active<<','<<native.chi<<','<<supplied.chi<<','<<native.rate(rates)<<','
                          <<rows[p.first_vertex]<<','<<rows[p.first_vertex+1]<<'\n';
                      AssertThrow(phi[0]>0. && p.active==(i>=2) && (native.chi>0.)==p.active &&
                                  native.chi==supplied.chi && p.first_vertex==supplied.foot.first_vertex && p.xi==supplied.foot.xi,
                                  ExcMessage("The initialized finite profile did not reproduce the supplied-foot transfer."));
                      ++count;
                    }
              }
            file.close();
            AssertThrow(dealii::Utilities::MPI::sum(count,this->get_mpi_communicator())==sites.size(),ExcMessage("Wrong finite-profile sample count."));
            AssertThrow(!dealii::Utilities::MPI::max(static_cast<unsigned int>(file.fail()),this->get_mpi_communicator()),ExcIO());
          }
        return {"Finite quarter-curve profile","checked actual native projection, phase, normalization and support"};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(FiniteCurveProfile,"finite quarter curve profile",
                                "Check ordinary finite-cap initialization and native sample on the eight-span polyline.")
}
