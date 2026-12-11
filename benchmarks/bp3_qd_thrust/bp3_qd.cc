/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/postprocess/interface.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/rheology/rate_and_state_friction.h>
#include <aspect/reconstructed_fault/fault_vertex_table.h>

namespace aspect::MaterialModel::Rheology
{
  namespace
  {
    // The mature section passes the material segment and its local Q1 coordinate.
    // Only a varies with distance down dip. RateStateHistory owns and restores age.
    class BP3Resistance : public RateStateHistory
    {
      public:
        BP3Resistance(const RateAndStateFriction &law,
                      const double                initial_age,
                      const std::vector<Point<2>> &vertices)
          : RateStateHistory(law, initial_age), shallow_law(law)
        {
          AssertThrow(vertices.size() >= 2, ExcMessage("BP3 requires ordered material vertices."));
          for (const auto &point : vertices)
            stations.push_back(point.distance(vertices.front()));
          for (unsigned int i=0; i<vertices.size(); ++i)
            {
              const double s = stations[i];
              const Point<2> expected(0.5*s, vertices.front()[1]-std::sqrt(0.75)*s);
              AssertThrow(vertices[i].distance(expected) < 1.e-6 && (i == 0 || s > stations[i-1]),
                          ExcMessage("BP3 expects the ordered 60-degree trace from surface to base."));
            }
          AssertThrow(std::abs(vertices.back()[1]) < 1.e-6 && stations.back()>0.,
                      ExcMessage("BP3 requires the base contact at y=0."));
        }

        std::string name() const override
        {
          return "BP3 depth dependent RSF";
        }

        std::vector<double> parameters() const override
        {
          auto signature = RateStateHistory::parameters();
          signature.insert(signature.end(), {15000., 3000., 0.025});
          return signature;
        }

        std::optional<SlipResolutionParameters> slip_resolution_parameters(const unsigned int id) const override
        {
          const auto law = law_at_station(stations.at(id));
          return SlipResolutionParameters{law.direct_effect, law.evolution_effect, law.slip_distance};
        }

      private:
        RateAndStateFriction coefficients_at(const FaultSegmentCoordinate &point) const override
        {
          const auto segment = point.first_vertex;
          const double s = point.interpolate_from_first(stations[segment],stations[segment+1]);
          return law_at_station(s);
        }

        double sample_age(const FaultSegmentCoordinate &point,
                          const std::array<double,2>   &vertex_ages,
                          std::array<double,2>         &derivatives) const override
        {
          // BP3 interpolates log age along dip. Each vertex itself ages in seconds.
          const double age = std::exp(point.interpolate(std::log(vertex_ages[0]),std::log(vertex_ages[1])));
          derivatives = point.shape_values();
          for (unsigned int k=0; k<2; ++k)
            derivatives[k] *= age/vertex_ages[k];
          return age;
        }

        RateAndStateFriction law_at_station(const double s) const
        {
          auto law = shallow_law;
          law.direct_effect += (0.025-law.direct_effect)*std::clamp((s-15000.)/3000.,0.,1.);
          return law;
        }

        const RateAndStateFriction shallow_law;
        std::vector<double> stations;
    };

    std::unique_ptr<FaultResistance> make_resistance(const ParameterHandler &prm,
                                                     const FaultResistance::Route route)
    {
      AssertThrow(route == FaultResistance::Route::mature && prm.get("Fault geometry") == "boundary spanning" &&
                  !prm.get_bool("Fit trace to phase") && !prm.get("Fault vertex file").empty(),
                  ExcMessage("BP3 resistance requires a prescribed boundary-spanning vertex table."));
      const auto [law, age] = read_rate_state_parameters(prm, route);
      // Resistance factories receive no simulation communicator. Read this small
      // static table once per process, including in standalone parameter validation.
      const auto table = FaultVertexTable<2>::read(prm.get("Fault vertex file"), MPI_COMM_SELF);
      AssertThrow(table.initial_ages.size() == table.positions.size(),
                  ExcMessage("BP3 requires an initial RSF age for every station."));
      return std::make_unique<BP3Resistance>(law, age, table.positions);
    }
    const bool registered = (FaultResistance::register_law("BP3 depth dependent RSF",
    [](ParameterHandler &) {}, make_resistance), true);
  }
}

namespace aspect::Postprocess
{
  // The mature model replicates its accepted material labels. Save compact
  // station observations in ASPECT's restartable statistics table.
  template <int dim>
  class BP3Stations : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &statistics) override
      {
        const auto &model = Plugins::get_plugin_as_type<const MaterialModel::PhaseFieldFault<dim>>(this->get_material_model());
        const auto &labels = model.labels();
        const auto &ages = model.label_ages();
        const auto column = [&](const std::string &name, const double value)
        {
          statistics.add_value(name,value);
          statistics.set_scientific(name,true);
          statistics.set_precision(name,17);
        };
        const auto fastest = std::max_element(labels.begin(), labels.end(),
                                              [](const auto &a, const auto &b)
        {
          return a.rate < b.rate;
        });
        column("BP3 clock (s)", this->get_time());
        column("BP3 interval (s)", this->get_timestep());
        column("BP3 peak speed (m/s)", fastest->rate);
        column("BP3 peak distance (m)", fastest->position.distance(labels.front().position));
        // Interpolate at fixed physical distances; always include the base contact.
        const double length=labels.back().position.distance(labels.front().position);
        unsigned int right=1;
        for (unsigned int k=0;; ++k)
          {
            const double s=std::min(2500.*k,length);
            const auto station=[&](const unsigned int i)
            {
              return labels[i].position.distance(labels.front().position);
            };
            while (right+1<labels.size() && station(right)<s-1.e-7)
              ++right;
            const double xi=std::clamp((s-station(right-1))/(station(right)-station(right-1)),0.,1.);
            std::ostringstream station_name;
            station_name << std::setprecision(17) << (std::abs(s-std::round(s))<1.e-7 ? std::round(s) : s);
            const std::string prefix="BP3 "+station_name.str()+" m ";
            const unsigned int node=std::abs(s-station(right))<1.e-7 ? right : right-1;
            const bool at_node=std::abs(s-station(node))<1.e-7;
            const auto interpolate=[&](double a,double b)
            {
              return a+xi*(b-a);
            };
            column(prefix+"slip (m)",at_node ? labels[node].slip : interpolate(labels[right-1].slip,labels[right].slip));
            column(prefix+"rate (m/s)",at_node ? labels[node].rate : interpolate(labels[right-1].rate,labels[right].rate));
            column(prefix+"age (s)",at_node ? ages[node] : std::exp(interpolate(std::log(ages.at(right-1)),std::log(ages.at(right)))));
            if (s>=length-1.e-7)
              break;
          }
        return {"Maximum fault speed", Utilities::to_string(fastest->rate)+" m/s"};
      }
  };

  ASPECT_REGISTER_POSTPROCESSOR(BP3Stations, "BP3 stations",
                                "Accepted maximum speed and down-dip position, slip, speed and age at fixed BP3 stations.")
}
