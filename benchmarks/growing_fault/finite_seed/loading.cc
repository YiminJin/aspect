/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/cohesive_curve_history.h>
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/material_model/phase_field_fault/stationary_growth.h>
#include <aspect/simulator_signals.h>
#include <aspect/time_stepping/interface.h>
#include <chrono>
#include <ctime>
#include <fstream>

namespace aspect
{
  namespace
  {
    using namespace GrowingFault;

    // The native dump is for independent equation recovery. No reader
    // participates in advancement or restart.
    void write_pair(const std::string &name, const StationaryGrowth &pair)
    {
      std::ofstream out(name,std::ios::binary);
      const auto write=[&out](const auto &values)
      {
        out.write(reinterpret_cast<const char *>(values.data()),values.size()*sizeof(values[0]));
      };
      const auto number=[&out](long double value)
      {
        out.write(reinterpret_cast<const char *>(&value),sizeof(value));
      };
      number(pair.target);
      number(pair.retry_duration);
      number(pair.pending.size());
      for (const auto column : pair.pending)
        number(column);
      number(pair.ties.size());
      for (const auto row : pair.ties)
        number(row);
      for (const auto *stage :
      {
        &pair.midpoint,&pair.endpoint
      })
      {
        number(stage->time);
        number(stage->shear);
        number(stage->stations.size());
        write(stage->mixed);
        write(stage->phase);
        write(stage->reaction);
        for (const auto lower : stage->lower)
          number(lower);
        for (const auto &s : stage->stations)
          {
            number(s.cut);
            number(s.birth);
            number(s.age);
            number(s.rate);
            number(s.resistance);
            number(s.slip);
            number(s.travel);
            number(s.compliance);
          }
        write(stage->local);
        write(stage->variation);
      }
      AssertThrow(out,ExcMessage("Cannot write native growth fields."));
    }
  }

  namespace MaterialModel
  {
    template <int dim>
    class FiniteSeed : public PhaseFieldFault<dim>, public GrowingFault::PrescribedCohesiveCurve
    {
      public:
        static void declare_parameters(ParameterHandler &prm)
        {
          prm.enter_subsection("Finite seed");
          prm.declare_entry("Radius","0.078125",Patterns::Double(0.),
                            "Radius of the initial disk in metres.");
          prm.declare_entry("Peak phase","0.2",Patterns::Double(0.,1.),
                            "Central value of the initial phase obstacle.");
          prm.declare_entry("Initial section age","1",Patterns::Double(0.),
                            "Age at preparation and at each new clock origin, in seconds.");
          prm.declare_entry("Final shear load","82e6",Patterns::Double(0.),
                            "Shear stress in Pa in the absence of a fault.");
          prm.declare_entry("Ramp duration","8e-6",Patterns::Double(0.),
                            "Time in seconds to reach the final load.");
          prm.declare_entry("Hold duration","0",Patterns::Double(0.),
                            "Seconds at fixed displacement after the ramp, declared from the start.");
          prm.declare_entry("Schedule refinement","1",Patterns::Integer(1),
                            "Multiply the number of base intervals before splitting the low-load ramp.");
          prm.declare_entry("Strike panel breaks","",Patterns::List(Patterns::Double()),
                            "Increasing x coordinates in metres at which to split the strike quadrature.");
          prm.leave_subsection();
        }

        void parse_parameters(ParameterHandler &prm) override
        {
          AssertThrow(dim==2 && prm.get({"Material model","Phase field fault"},"Cohesive integration")=="stationary elastic cuts" &&
                      !prm.get_bool({"Material model","Phase field fault"},"Fix cohesive phase"),
                      ExcMessage("Finite seed needs two-dimensional evolving stationary elastic cuts."));
          prm.enter_subsection("Finite seed");
          const double radius=prm.get_double("Radius"), peak=prm.get_double("Peak phase");
          const double age=prm.get_double("Initial section age");
          const double load=prm.get_double("Final shear load"), duration=prm.get_double("Ramp duration");
          AssertThrow(radius>0 && age>0 && duration>0,ExcMessage("Radius, age and duration must be positive."));
          auto seed=std::make_shared<StationaryBand::Seed>();
          seed->panel_breaks=Utilities::string_to_double(Utilities::split_string_list(prm.get("Strike panel breaks")));
          seed->obstacle=[=](const Point<2> &point)
          {
            const auto radial=std::max(0.,1.-point.norm_square()/(radius*radius));
            return peak*radial*radial;
          };
          seed->loading_rate=load/duration;
          seed->ramp_end=duration;
          const unsigned int level=prm.get_integer("Schedule refinement");
          const unsigned int intervals=64*level;
          for (unsigned int j=0; j<intervals; ++j)
            {
              const unsigned int parts=load*j/intervals<7.e6 ? 8 : 1;
              for (unsigned int k=1; k<=parts; ++k)
                seed->targets.push_back((j+double(k)/parts)*duration/intervals);
            }
          seed->targets.back()=duration;
          const double hold=prm.get_double("Hold duration");
          if (hold>0)
            {
              // Index the hold clock in microseconds just as the ramp is
              // indexed in fractions of its duration. Never accumulate dt.
              const unsigned int per_microsecond=8*level;
              const double count=hold*1.e6*per_microsecond;
              for (unsigned int j=1; j<count; ++j)
                seed->targets.push_back((duration*1.e6+double(j)/per_microsecond)*1.e-6);
              seed->targets.push_back(duration+hold);
            }
          prm.leave_subsection();
          const auto force=[](const Point<2> &,double)
          {
            return Tensor<1,2>();
          };
          band= {.25,0,0,[age](const Point<2> &) { return age; },force,{radius,peak},nullptr,seed};
          this->parse_fault_parameters(prm,true);
        }

        StationaryBand stationary_band() const override
        {
          return band;
        }

        MaterialFaultTrace<2> curve_at(double) const override
        {
          MaterialFaultTrace<2> curve;
          curve.initialize(Point<2>(-.375,-.25),Point<2>(.75,.5),
          {Point<2>(-.375,0),Point<2>(.375,0)},0.,.25,false);
          return curve;
        }

        void initialize() override
        {
          PhaseFieldFault<dim>::initialize();
          this->get_signals().post_resume_load_user_data.connect([this](const auto &)
          {
            if (!Utilities::MPI::this_mpi_process(this->get_mpi_communicator()))
              write_pair(this->get_output_directory()+"restored.bin",*this->cohesive_history().history().stationary->growth);
          });
          this->get_signals().post_accept_timestep.connect([this](LinearAlgebra::BlockVector &)
          {
            const auto &layout=*this->cohesive_history().stationary_layout();
            if (this->get_timestep_number()==0)
              {
                const unsigned int rank=Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
                std::ofstream geometry(this->get_output_directory()+"geometry"+std::to_string(rank)+".txt");
                geometry << std::setprecision(17);
                for (const auto &[id,samples] : layout.samples)
                  for (const auto &q : samples)
                    {
                      const auto &cut=layout.rule.cuts[q.cut];
                      geometry << q.index << ' ' << q.cut << ' ' << q.segment << ' ' << cut.position[0] << ' '
                               << q.unit[0] << ' ' << q.unit[1] << ' ' << cut.ds << ' ' << q.dr << '\n';
                    }
              }
            if (Utilities::MPI::this_mpi_process(this->get_mpi_communicator()))
              return;
            const auto &history=this->cohesive_history().history();
            const auto &pair=*history.stationary->growth;
            const auto suffix=Utilities::int_to_string(history.step,4)+".bin";
            const auto path=this->get_output_directory();
            write_pair(path+"step"+suffix,pair);
            if (pair.high)
              write_pair(path+"high"+suffix,*pair.high);
            if (history.step)
              {
                const auto &b=this->cohesive_history().balance();
                std::ofstream work(path+"work.txt",std::ios::app);
                work << std::setprecision(21) << history.step << ' ' << pair.wall_work << ' ' << pair.friction
                     << ' ' << pair.radiation << ' ' << b.bulk << ' ' << b.cohesive << ' ' << b.fracture << '\n';
              }
            std::ofstream out(path+"sections.txt",std::ios::app);
            out << std::setprecision(17);
            for (const auto &s : pair.endpoint.stations)
              out << history.step << ' ' << history.time << ' ' << s.cut << ' '
                  << layout.rule.cuts[s.cut].position[0]
                  << ' ' << s.birth << ' ' << s.age << ' ' << s.slip << ' ' << s.rate << '\n';
          });
        }

      private:
        StationaryBand band {};
    };

    ASPECT_REGISTER_MATERIAL_MODEL(FiniteSeed,"finite seed","Straight horizontal guide and finite initial phase obstacle.")
  }

  namespace TimeStepping
  {
    template <int dim>
    class SeedLoading : public Interface<dim>, public SimulatorAccess<dim>
    {
      public:
        double execute() override
        {
          const auto &model=dynamic_cast<const MaterialModel::FiniteSeed<dim> &>(this->get_material_model());
          const auto &material=model.cohesive_history();
          const auto *trial=material.staged_endpoint();
          const auto &growth=*(trial ? trial->stationary : material.history().stationary)->growth;
          // Cost of attempted intervals, including proposals discarded
          // before post_accept_timestep. These clocks never select dt.
          if (!Utilities::MPI::this_mpi_process(this->get_mpi_communicator()))
            {
              std::ofstream cost(this->get_output_directory()+"attempts.txt",std::ios::app);
              cost << std::setprecision(17) << this->get_timestep_number() << ' ' << this->get_time() << ' '
                   << this->get_timestep() << ' ' << std::chrono::duration<double>(Clock::now()-start_clock).count()
                   << ' ' << double(std::clock())/CLOCKS_PER_SEC << '\n';
            }
          retry=growth.retry_duration;
          if (retry>0 && !Utilities::MPI::this_mpi_process(this->get_mpi_communicator()))
            write_pair(this->get_output_directory()+"rejected"+Utilities::int_to_string(trial->step,4)+".bin",growth);
          const auto &times=material.stationary_layout()->band.seed->targets;
          if (growth.target<times.size() && times[growth.target]>this->get_time())
            {
              const double target=times[growth.target];
              // A rounded difference target-start may exceed the cap by
              // an ulp of the absolute clock. A clipped trial must then
              // be repeated at the representable target, never followed
              // by an artificial tiny aging step. A physical entry has
              // its own request or permission and cannot enter this path.
              const double end=this->get_time();
              const double dt=this->get_timestep();
              const double ulp=std::nextafter(target,std::numeric_limits<double>::infinity())-target;
              if (trial && retry==0 && growth.pending.empty() && dt==this->get_parameters().maximum_time_step &&
                  material.history().stationary->growth->target==growth.target && target-end<=4*ulp)
                {
                  const double start=end-dt;
                  retry=target-start;
                  AssertThrow(retry>dt && start+retry==target,
                              ExcMessage("Cannot represent the requested stationary target after timestep capping."));
                  this->get_pcout() << "   Repeating capped interval to land on loading target " << growth.target
                                    << " (gap " << target-end << " s)." << std::endl;
                }
              return target-end;
            }
          return times.back();
        }

        std::pair<Reaction,double> determine_reaction(const TimeStepInfo &) override
        {
          if (retry>0)
            return {Reaction::repeat_step,retry};
          return {Reaction::advance,std::numeric_limits<double>::max()};
        }

      private:
        using Clock=std::chrono::steady_clock;
        const Clock::time_point start_clock=Clock::now();
        double retry=0;
    };

    ASPECT_REGISTER_TIME_STEPPING_MODEL(SeedLoading,"finite seed loading","Preserve loading targets across stationary entry retries.")
  }
}
