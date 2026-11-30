/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/postprocess/interface.h>
#include <deal.II/fe/fe_values.h>

#include <fstream>
#include <iomanip>

namespace aspect::Postprocess
{
  /** Reconstruct the deep-law section residual from accepted public outputs.
   * The published shear is a consistent Q1 projection on this same measure,
   * so its moments against each label shape equal the original shear moments.
   * The filtered compression already lies in Q1. */
  template <int dim>
  class JunctionBalance : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      // --output-plugin-graph constructs the actual material on the full input
      // without refining the server mesh or solving a Stokes system.
      void initialize() override
      {
        const auto &material = Plugins::get_plugin_as_type<const MaterialModel::PhaseFieldFault<dim>>(
                                 this->get_material_model());
        const auto &targets = material.prescribed_slip_speeds();
        const auto &labels = material.labels();
        AssertDimension(targets.size(),labels.size());
        const auto comm = this->get_mpi_communicator();
        bool ok = true;
        if (Utilities::MPI::this_mpi_process(comm)==0)
          {
            std::ofstream out(this->get_output_directory()+"station-targets.csv");
            out << "id,s_m,target_m_s\n" << std::setprecision(17);
            double arc = 0.;
            for (unsigned int i=0; i<labels.size(); ++i)
              {
                if (i>0)
                  arc += labels[i].position.distance(labels[i-1].position);
                out << i << ',' << arc << ',';
                if (targets[i])
                  out << *targets[i];
                out << '\n';
              }
            out.close();
            ok = out.good();
          }
        AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(ok),comm),ExcIO());
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        const auto &material = Plugins::get_plugin_as_type<const MaterialModel::PhaseFieldFault<dim>>(
                                 this->get_material_model());
        const auto &tractions = material.section_tractions();
        const auto &labels = material.labels();
        const auto &age = material.label_ages();
        const auto &parent_age = this->get_timestep_number() == 0 ? age : previous_age;
        AssertThrow(parent_age.size() == labels.size(), ExcMessage("Missing accepted age for this interval."));
        const auto &profile = material.phase_profile();
        std::vector<double> rates;
        for (const auto &label : labels)
          rates.push_back(label.rate);

        const unsigned int shared = labels.size()/2;
        unsigned int deep_points = 0;
        double deep_error = 0.;
        std::vector<double> residual(labels.size()), scale(labels.size());
        const QGauss<dim> quadrature(8);
        FEValues<dim> fe(this->get_mapping(), this->get_fe(), quadrature,
                         update_values | update_quadrature_points | update_JxW_values);
        const auto phase = this->introspection().extractors.compositional_fields[
                             this->introspection().compositional_index_for_name("phase_field")];
        std::vector<double> values(quadrature.size());
        for (const auto &cell : this->get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              fe.reinit(cell);
              fe[phase].get_function_values(this->get_solution(),values);
              for (unsigned int q=0; q<quadrature.size(); ++q)
                {
                  const auto sample = profile.sample(fe.quadrature_point(q),values[q]);
                  if (sample.chi == 0.)
                    continue;
                  const auto j = sample.foot.first_vertex;
                  const double xi = sample.foot.xi;
                  const double theta = std::exp((1.-xi)*std::log(parent_age[j]) + xi*std::log(parent_age[j+1]));
                  const double speed = sample.rate(rates);
                  const double compression = sample.rate(tractions[1]);
                  const double shear = sample.rate(tractions[2]);
                  const double strength = .025*compression*std::asinh(speed/(2.e-6)*
                                                                      std::exp((.6+.015*std::log(theta*1.e-6/.008))/.025))+4624440.*speed;
                  for (unsigned int k=0; k<2; ++k)
                    {
                      const double weight = fe.JxW(q)*sample.chi*(k==0 ? 1.-xi : xi);
                      residual[j+k] += weight*(shear-strength);
                      scale[j+k] += weight*std::max(std::abs(shear),std::abs(strength));
                    }
                  if (j >= shared && xi > 0. && xi < 1.)
                    {
                      ++deep_points;
                      deep_error = std::max(deep_error,std::abs(speed-1.e-9));
                    }
                }
            }
        const auto comm = this->get_mpi_communicator();
        Utilities::MPI::sum(residual,comm,residual);
        Utilities::MPI::sum(scale,comm,scale);
        const auto count = Utilities::MPI::sum(deep_points,comm);
        const auto max_error = Utilities::MPI::max(deep_error,comm);
        bool ok = true;
        if (Utilities::MPI::this_mpi_process(comm)==0)
          {
            std::ofstream out(this->get_output_directory()+"balance-"+std::to_string(this->get_timestep_number())+".csv");
            out << "id,row_Pa_m,scale_Pa_m,deep_Q8_count,deep_rate_error_m_s\n" << std::setprecision(17);
            for (unsigned int i=0; i<labels.size(); ++i)
              out << i << ',' << residual[i] << ',' << scale[i] << ',' << count << ',' << max_error << '\n';
            out.close();
            ok = out.good();
          }
        AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(ok),comm),ExcIO());
        previous_age = age;
        return {};
      }
    private:
      std::vector<double> previous_age;
  };
  ASPECT_REGISTER_POSTPROCESSOR(JunctionBalance,"junction balance","Independent Q8 balance for the deep RSF crop.")
}
