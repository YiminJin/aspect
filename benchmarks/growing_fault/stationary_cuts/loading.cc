/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/cohesive_curve_history.h>
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/simulator_signals.h>
#include <aspect/time_stepping/interface.h>
#include <fstream>

namespace aspect
{
  namespace
  {
    constexpr double duration=.5/512;
    constexpr double length=.75;
    const Point<2> center(.5,.5);
    const std::array<double,5> knots {{0,4*duration,8*duration,9*duration,13*duration}};

    double load(double time)
    {
      const double amplitudes[]= {0,.9,1,1,0};
      for (unsigned int j=1; j<knots.size(); ++j)
        if (time<=knots[j])
          {
            const double f=(time-knots[j-1])/(knots[j]-knots[j-1]);
            return 2.46e10*((1.-f)*amplitudes[j-1]+f*amplitudes[j]);
          }
      return 0.;
    }
  }

  namespace MaterialModel
  {
    template <int dim>
    class StationaryShearBand : public PhaseFieldFault<dim>, public GrowingFault::PrescribedCohesiveCurve
    {
      public:
        static void declare_parameters(ParameterHandler &prm)
        {
          prm.enter_subsection("Stationary shear band");
          prm.declare_entry("Angle","30",Patterns::Double(),
                            "Angle in degrees counterclockwise from the horizontal.");
          prm.declare_entry("Half width","0.0625",Patterns::Double(0.),
                            "Normal half width of the sharp band in metres.");
          prm.declare_entry("Band phase","0.25",Patterns::Double(0.,1.),
                            "Constant phase strictly between zero and one inside the band.");
          prm.declare_entry("Initial shear stress","95e6",Patterns::Double(),
                            "Balanced signed shear stress in Pa.");
          prm.leave_subsection();
        }

        void parse_parameters(ParameterHandler &prm) override
        {
          AssertThrow(prm.get({"Material model","Phase field fault"},"Cohesive integration")=="stationary elastic cuts",
                      ExcMessage("The shear band needs stationary elastic cuts."));
          this->parse_fault_parameters(prm,true);
          prm.enter_subsection("Stationary shear band");
          const double angle=prm.get_double("Angle")*numbers::PI/180.;
          tangent[0]=std::cos(angle);
          tangent[1]=std::sin(angle);
          width=prm.get_double("Half width");
          phase=prm.get_double("Band phase");
          shear=prm.get_double("Initial shear stress");
          prm.leave_subsection();
        }

        MaterialFaultTrace<2> curve_at(const double) const override
        {
          MaterialFaultTrace<2> curve;
          curve.initialize(Point<2>(),Point<2>(1.,1.),
          {center-.5*length*tangent,center+.5*length*tangent},0.,width,true);
          return curve;
        }

        GrowingFault::StationaryBand stationary_band() const override
        {
          const auto age=[this](const Point<2> &position)
          {
            const double s=(position-center)*tangent;
            return 1.+.4*std::sin(10*numbers::PI*(s+.5*length)/length);
          };
          const auto force=[this](const Point<2> &position,double time)
          {
            const auto offset=position-center;
            const double s=offset*tangent;
            const double r=offset[1]*tangent[0]-offset[0]*tangent[1];
            return load(time)*r*std::exp(-.5*(r*r/.0064+s*s/.0576))*tangent;
          };
          return {width,phase,shear,age,force,{duration,2.46e10,.08,.24}};
        }

        void initialize() override
        {
          PhaseFieldFault<dim>::initialize();
          this->get_signals().post_accept_timestep.connect([this](LinearAlgebra::BlockVector &)
          {
            if (this->get_timestep_number()==0 || Utilities::MPI::this_mpi_process(this->get_mpi_communicator()))
              return;
            const auto &material=this->cohesive_history();
            const auto &history=material.history();
            const auto &state=*history.stationary;
            const auto &ledger=material.balance();
            double slip=0.,travel=0.,speed=0.;
            for (const auto &station : state.stations)
              {
                slip=std::max(slip,std::abs(double(station.slip)));
                travel=std::max(travel,double(station.travel));
                speed=std::max(speed,std::abs(double(station.rate)));
              }
            std::ofstream out(this->get_output_directory()+"band.txt",std::ios::app);
            out << std::setprecision(17) << history.step << ' ' << history.time << ' ' << this->get_timestep()
                << ' ' << speed << ' ' << slip << ' ' << travel << ' ' << double(state.work)
                << ' ' << ledger.mechanical << ' ' << state.endpoint_residual << ' ' << ledger.iterations
                << ' ' << ledger.adjoint_defect << ' ' << state.energy_error << '\n';
          });
        }
      private:
        Tensor<1,2> tangent;
        double width,phase,shear;
    };

    ASPECT_REGISTER_MATERIAL_MODEL(StationaryShearBand,"stationary shear band",
                                   "Stationary cohesive band subject to whole-domain shear loading.")
  }

  namespace TimeStepping
  {
    template <int dim>
    class ShearBandLoading : public Interface<dim>, public SimulatorAccess<dim>
    {
      public:
        static void declare_parameters(ParameterHandler &prm)
        {
          prm.enter_subsection("Stationary shear band");
          prm.declare_entry("First hold duration","0",Patterns::Double(0.),
                            "Optional shorter step in seconds at the start of the hold, for retry comparison.");
          prm.declare_entry("Comparison endpoints","",Patterns::List(Patterns::Double(0.)),
                            "Optional times in seconds for reproducing a particular integration grid.");
          prm.leave_subsection();
        }

        void parse_parameters(ParameterHandler &prm) override
        {
          hold=prm.get_double({"Stationary shear band"},"First hold duration");
          times=Utilities::string_to_double(Utilities::split_string_list(prm.get({"Stationary shear band"},"Comparison endpoints")));
          times.insert(times.end(),knots.begin(),knots.end());
          std::sort(times.begin(),times.end());
        }

        double execute() override
        {
          const double t=this->get_time();
          if (t==knots[2] && hold>0.)
            return std::min(hold,duration);
          for (const double end : times)
            if (end>t+1.e-16)
              return end-t;
          return duration;
        }

      private:
        double hold=0.;
        std::vector<double> times;
    };

    ASPECT_REGISTER_TIME_STEPPING_MODEL(ShearBandLoading,"shear band loading","Align steps with the load knots.")
  }
}
