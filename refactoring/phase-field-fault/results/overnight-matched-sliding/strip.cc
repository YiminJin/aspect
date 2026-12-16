/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/cohesive_curve_history.h>
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/material_model/phase_field_fault/stationary_section.h>
#include <aspect/simulator_signals.h>
#include <aspect/time_stepping/interface.h>
#include <quadmath.h>
#include <fstream>
#include <iomanip>

namespace aspect
{
  namespace
  {
    using namespace GrowingFault;
    constexpr double D=1./1024;
    constexpr std::array<double,5> knots {{0,4*D,8*D,9*D,13*D}};

    double beta(const double time)
    {
      constexpr double amplitude[]={0,.9,1,1,0};
      for (unsigned int i=1; i<knots.size(); ++i)
        if (time<=knots[i])
          {
            const double x=(time-knots[i-1])/(knots[i]-knots[i-1]);
            return (1-x)*amplitude[i-1]+x*amplitude[i];
          }
      return 0;
    }

    // Private fixture only. Keep each Bernstein coefficient and point
    // history wide through the production equilibrium and identity checks.
    StationarySection read_section(const std::string &path)
    {
      std::ifstream in(path);
      in.exceptions(std::ios::failbit | std::ios::badbit);
      const auto read=[&]()
      {
        std::string token;
        in >> token;
        char *end;
        const auto x=strtoflt128(token.c_str(),&end);
        AssertThrow(*end=='\0' && finiteq(x),ExcMessage("Invalid section value."));
        return x;
      };
      StationarySection s;
      unsigned int count, order;
      in >> count >> order;
      AssertThrow(order==4 && count>0 && count<=512,ExcMessage("Expected a Q4 slab."));
      s.origin=read();
      s.width=read();
      s.modulus=read();
      s.magnitude=read();
      s.length_scale=read();
      s.density=read();
      s.penalty=read();
      s.slip=read();
      s.reaction=read();
      s.travel=read();
      s.age=read();
      AssertThrow(s.age==1 && s.origin==-.25 && s.width*count==.5,ExcMessage("Wrong strip length or clock."));
      for (unsigned int q=0; q<order; ++q)
        s.rule.push_back({read(),read()});
      s.cells.resize(count);
      for (unsigned int i=0; i<count; ++i)
        {
          auto &cell=s.cells[i];
          for (auto &v : cell.previous)
            v=read();
          for (auto &v : cell.phase)
            v=read();
          for (unsigned int q=0; q<order; ++q)
            {
              AssertThrow(read()==i && read()==q,ExcMessage("Section samples are missing or out of order."));
              const auto t=read(), shear=read();
              cell.samples.push_back({t,shear,shear,read()});
            }
        }
      in.exceptions(std::ios::badbit);
      std::string extra;
      AssertThrow(!(in>>extra),ExcMessage("Extra section data."));
      return s;
    }

    template <std::size_t size>
    void record(std::ostream &out, const std::array<double,size> &row)
    {
      out.write(reinterpret_cast<const char *>(row.data()),sizeof(row));
    }

    // Accepted data only. Samples are physical cut/normal indices.
    // Use tensor order for the Q2 displacement and Q1 pressure in each
    // physical cell so the independent check can apply the weak form.
    void observe(const SimulatorAccess<2>          &sim,
                 const CohesiveCurveHistory<2>     &material,
                 const LinearAlgebra::BlockVector &solution)
    {
      const auto &layout=*material.stationary_layout();
      const auto &history=material.history();
      const auto &state=*history.stationary;
      const auto comm=sim.get_mpi_communicator();
      const auto rank=Utilities::MPI::this_mpi_process(comm);
      const auto root=sim.get_output_directory();
      const auto suffix=std::to_string(rank)+".bin";
      std::ofstream fields(root+"fields-"+suffix,std::ios::app|std::ios::binary);
      std::ofstream samples(root+"points-"+suffix,std::ios::app|std::ios::binary);
      const auto &fe=sim.get_fe();
      const auto &intro=sim.introspection();
      const auto &velocity=fe.base_element(intro.base_elements.velocities);
      const auto &pressure=fe.base_element(intro.base_elements.pressure);
      const auto phase=intro.component_indices.compositional_fields.back();
      std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
      std::vector<StationaryMoments> moments(state.stations.size());
      const double G=material.maxwell().G;
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            const auto &element=state.cells.at(cell->id());
            const auto &points=layout.samples.at(cell->id());
            std::array<double,35> local{};
            local[0]=history.step;
            local[1]=cell->vertex(0)[0];
            local[2]=cell->vertex(0)[1];
            cell->get_dof_indices(ids);
            unsigned int field=0;
            for (unsigned int j=0; j<ids.size(); ++j)
              {
                const auto [c,k]=fe.system_to_component_index(j);
                if (c<2)
                  {
                    const auto &p=velocity.unit_support_point(k);
                    local[3+9*c+std::lround(2*p[0])+3*std::lround(2*p[1])]=element.fields.at(field++);
                  }
                else if (c==intro.component_indices.pressure)
                  {
                    const auto &p=pressure.unit_support_point(k);
                    local[21+std::lround(p[0])+2*std::lround(p[1])]=element.fields.at(field++);
                  }
                else if (c==phase)
                  local[25+k]=solution[ids[j]];
              }
            local[34]=element.mean_stress[0][1];
            record(fields,local);
            for (unsigned int q=0; q<points.size(); ++q)
              {
                const auto &point=points[q];
                const auto &native=element.samples[q];
                moments[point.cut].add(native,point.reference.fraction,G,point.dr,0);
                record<10>(samples,{{double(history.step),double(point.index),double(point.cut),point.dr,
                                     double(point.reference.phase),double(point.reference.fraction),
                                     double(native.stress),double(native.shear),
                                     double(native.signed_shear),double(native.absolute_shear)}});
              }
          }
      AssertThrow(fields.good() && samples.good(),ExcMessage("Cannot write strip records."));
      StationaryMoments::sum(moments,comm);
      if (rank==0)
        {
          std::ofstream cuts(root+"cuts.bin",std::ios::app|std::ios::binary);
          for (unsigned int k=0; k<state.stations.size(); ++k)
            {
              const auto &cut=layout.rule.cuts[k];
              const auto &a=state.stations[k];
              const auto &m=moments[k];
              AssertThrow(m.compliance>0,ExcMessage("Zero integrated cut compliance."));
              record<12>(cuts,{{double(history.step),cut.position[0],cut.ds,double(a.age),double(a.slip),
                                double(a.travel),double(a.rate),double(a.traction),double(a.midpoint_age),
                                double(m.compliance),double(m.inventory),double(m.inventory/m.compliance)}});
            }
          const auto b=history.step ? material.balance() : Balance();
          std::ofstream steps(root+"steps.txt",std::ios::app);
          steps << std::setprecision(17) << history.step << ' ' << history.time << ' ' << sim.get_timestep()
                << ' ' << b.iterations << ' ' << b.mechanical << ' ' << state.endpoint_residual
                << ' ' << state.local_error << ' ' << state.inventory_error << ' ' << state.rate_error
                << ' ' << state.energy << ' ' << state.body_work << ' ' << state.energy_error << ' ' << b.friction_work
                << ' ' << double(state.work) << ' ' << b.adjoint_defect << ' ' << b.bulk << ' ' << b.cohesive << '\n';
          AssertThrow(cuts.good() && steps.good(),ExcMessage("Cannot write cut records."));
        }
    }
  }

  namespace MaterialModel
  {
    template <int dim>
    class SectionStrip : public PhaseFieldFault<dim>, public GrowingFault::PrescribedCohesiveCurve
    {
      public:
        static void declare_parameters(ParameterHandler &prm)
        {
          prm.enter_subsection("Extruded section");
          prm.declare_entry("Section","section.in",Patterns::Anything(),
                            "Ordered native section fixture for this verification run.");
          prm.declare_entry("Hold","false",Patterns::Bool(),
                            "Keep the signed friction clock running at zero incremental loading.");
          prm.leave_subsection();
        }

        void parse_parameters(ParameterHandler &prm) override
        {
          AssertThrow(prm.get({"Material model","Phase field fault"},"Cohesive integration")=="stationary elastic cuts",
                      ExcMessage("The extruded section needs stationary cuts."));
          this->parse_fault_parameters(prm,true);
          hold=prm.get_bool({"Extruded section"},"Hold");
          section=std::make_shared<const StationarySection>(read_section(prm.get({"Extruded section"},"Section")));
        }

        MaterialFaultTrace<2> curve_at(const double) const override
        {
          MaterialFaultTrace<2> trace;
          trace.initialize(Point<2>(),Point<2>(1.,.5),{Point<2>(0.,.25),Point<2>(1.,.25)},0.,.25,false);
          return trace;
        }

        StationaryBand stationary_band() const override
        {
          const double scale=hold ? 0 : 2.46e10;
          const auto force=[scale](const Point<2> &x, const double time)
          {
            const double s=x[0]-.5, r=x[1]-.25;
            return Tensor<1,2>({scale*beta(time)*r*std::exp(-.5*(s*s/.0576+r*r/.0064)),0.});
          };
          return {.25,0.,0.,{},force,{D,scale,.24,.08},section};
        }

        void initialize() override
        {
          PhaseFieldFault<dim>::initialize();
          if constexpr (dim==2)
            this->get_signals().post_accept_timestep.connect([this](LinearAlgebra::BlockVector &fields)
          {
            observe(*this,this->cohesive_history(),fields);
          });
        }
      private:
        std::shared_ptr<const StationarySection> section;
        bool hold;
    };

    ASPECT_REGISTER_MATERIAL_MODEL(SectionStrip,"extruded section","Solved stationary AT1 section across a box.")
  }

  namespace TimeStepping
  {
    template <int dim>
    class StripClock : public Interface<dim>, public SimulatorAccess<dim>
    {
      public:
        static void declare_parameters(ParameterHandler &prm)
        {
          prm.enter_subsection("Extruded section");
          prm.declare_entry("Test retry","false",Patterns::Bool(),
                            "Veto the first full proposal ending at 6D in the D/4 run.");
          prm.declare_entry("Half steps","false",Patterns::Bool(),
                            "Split the same proposal in advance for a clean comparison.");
          prm.leave_subsection();
        }
        void parse_parameters(ParameterHandler &prm) override
        {
          retry=prm.get_bool({"Extruded section"},"Test retry");
          split=prm.get_bool({"Extruded section"},"Half steps");
        }
        double execute() override
        {
          const auto t=this->get_time();
          if (split && t==5.75*D)
            return .125*D;
          if ((split || retry) && t>=5.875*D && t<7*D)
            return (std::floor(t*8/D)+1)*D/8-t;
          for (const auto end : knots)
            if (end>t)
              return end-t;
          return D;
        }
        std::pair<Reaction,double> determine_reaction(const TimeStepInfo &info) override
        {
          if (retry && this->get_time()==6*D && this->get_timestep()==D/4)
            return {Reaction::repeat_step,D/8};
          return Interface<dim>::determine_reaction(info);
        }
      private:
        bool retry,split;
    };

    ASPECT_REGISTER_TIME_STEPPING_MODEL(StripClock,"strip clock","Align the verification load knots.")
  }
}
