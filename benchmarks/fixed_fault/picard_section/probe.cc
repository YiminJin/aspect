/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/slip_speed_prescription.h>
#include <aspect/simulator_signals.h>

#include <fstream>
#include <iomanip>

namespace aspect::MaterialModel
{
  namespace
  {
    using BulkPoint = FaultStokesCoupling<2>::BulkPoint;

    std::ofstream output(const SimulatorAccess<2> &sim, const std::string &name)
    {
      const auto rank = Utilities::MPI::this_mpi_process(sim.get_mpi_communicator());
      std::ofstream file(sim.get_output_directory()+name+"-"+std::to_string(rank)+".csv");
      AssertThrow(file,ExcIO());
      file << std::setprecision(17);
      return file;
    }

    // The native resistance receives the interpolated speed before solve_rates
    // fixes any row. Capture a sweep in that same order on each owning rank.
    class ObservedBalance
    {
      public:
        ObservedBalance(const SimulatorAccess<2> &sim,
                        std::vector<BulkPoint>    samples,
                        const unsigned int       vertices)
          : points(std::move(samples)),
            force(vertices), scale(vertices), diagonal(vertices), upper(vertices-1),
            rates(output(sim,"rates")), residual(output(sim,"residual"))
        {
          AssertThrow(!points.empty(),ExcMessage("Each rank must own supported fault points."));
          auto geometry = output(sim,"points");
          geometry << "segment,xi,area,chi,stiffness,reference_speed,drive\n";
          for (const auto &p : points)
            geometry << p.transfer.foot.first_vertex << ',' << p.transfer.foot.xi << ',' << p.volume << ','
                     << p.transfer.chi << ',' << p.stiffness << ',' << p.transfer.reference_speed << ',' << p.driving_shear << '\n';
          rates << "sweep,point,segment,xi,speed\n";
          residual << "sweep,vertex,force,scale,diagonal,upper\n";
        }

        void record(const unsigned int            segment,
                    const double                  xi,
                    const double                  speed,
                    const double                  compression,
                    const Rheology::FaultTraction &resistance)
        {
          const auto &p = points[q];
          AssertThrow(segment==p.transfer.foot.first_vertex && xi==p.transfer.foot.xi && compression==p.compression,
                      ExcMessage("Resistance calls and owned bulk samples are out of order."));
          rates << sweep << ',' << q << ',' << segment << ',' << xi << ',' << speed << '\n';
          p.add_balance(speed,resistance,force,diagonal,upper,scale);
          if (++q==points.size())
            {
              for (unsigned int j=0; j<force.size(); ++j)
                residual << sweep << ',' << j << ',' << force[j] << ',' << scale[j] << ','
                         << diagonal[j] << ',' << (j<upper.size() ? upper[j] : 0.) << '\n';
              // The floor control throws immediately after this sweep. Retain
              // its observations even when MPI aborts the failed simulation.
              rates.flush();
              residual.flush();
              for (auto *v :
                   {
                     &force,&scale,&diagonal,&upper
                   })
                std::fill(v->begin(),v->end(),0.);
              ++sweep;
              q=0;
            }
        }

      private:
        const std::vector<BulkPoint> points;
        std::vector<double> force, scale, diagonal, upper;
        std::ofstream rates, residual;
        unsigned int q=0, sweep=0;
    };

    class LogResistance : public Rheology::FaultResistance
    {
      public:
        std::string name() const override
        {
          return "log section probe";
        }
        std::vector<double> parameters() const override
        {
          return {};
        }

        Rheology::FaultTraction at_speed(unsigned int i, double xi, double speed, double compression) const override
        {
          // 4 Pa + 1 Pa * log(V / (1 m/s)), with derivative in Pa s/m.
          AssertThrow(speed>0.,ExcMessage("Logarithmic resistance requires positive speed."));
          const Rheology::FaultTraction f
          {
            4.+std::log(speed),1./speed,0.
          };
          if (observer)
            observer->record(i,xi,speed,compression,f);
          return f;
        }

        Rheology::SectionRoot solve_strip(unsigned int, double, double, double, double) const override
        {
          AssertThrow(false,ExcNotImplemented());
          return {};
        }

        mutable std::unique_ptr<ObservedBalance> observer;
    };

    const bool registered = []()
    {
      Rheology::FaultResistance::register_law("log section probe",[](ParameterHandler &, Rheology::FaultResistance::Route) {},
      [](const ParameterHandler &, Rheology::FaultResistance::Route) -> std::unique_ptr<Rheology::FaultResistance>
      {
        return std::make_unique<LogResistance>();
      });
      SlipSpeedPrescription::register_rule("fixed first vertex",[](ParameterHandler &) {},
      [](const ParameterHandler &) -> SlipSpeedPrescription::Rule
      {
        return [](const double arclength) -> std::optional<double>
        {
          if (arclength==0.)
            return .45;
          return {};
        };
      });
      return true;
    }();
  }

  template <int dim>
  class PicardSectionProbe : public PhaseFieldFault<dim>
  {
    public:
      void initialize() override
      {
        if constexpr (dim==2)
          this->get_signals().prepare_stokes_picard_iteration.connect([this](const LinearAlgebra::BlockVector &iterate, bool &)
          {
            if (this->get_timestep_number()==0 && this->get_nonlinear_iteration()==0)
              {
                const auto &law = dynamic_cast<const LogResistance &>(this->timestep_rates().law);
                law.observer = std::make_unique<ObservedBalance>(*this,this->coupling->sample_bulk(iterate),this->labels().size());
              }
          });

        // The material registers its ordinary Picard callback between these
        // two slots. Sample only the first immutable bulk iterate.
        PhaseFieldFault<dim>::initialize();

        if constexpr (dim==2)
          {
            this->get_signals().prepare_stokes_picard_iteration.connect([this](const LinearAlgebra::BlockVector &, bool &)
            {
              if (this->get_timestep_number()==0 && this->get_nonlinear_iteration()==0)
                dynamic_cast<const LogResistance &>(this->timestep_rates().law).observer.reset();
            });
            this->get_signals().post_accept_timestep.connect([this](LinearAlgebra::BlockVector &)
            {
              if (!accepted.is_open())
                {
                  accepted = output(*this,"accepted");
                  accepted << "step,vertex,speed\n";
                }
              const auto &labels = this->labels();
              for (unsigned int j=0; j<labels.size(); ++j)
                accepted << this->get_timestep_number() << ',' << j << ',' << labels[j].rate << '\n';
              accepted.flush();
            });
          }
      }

    private:
      std::ofstream accepted;
  };

  ASPECT_REGISTER_MATERIAL_MODEL(PicardSectionProbe,"Picard section probe",
                                 "Observe Q1 speed iterates and the original section balance during mature Picard.")
}
