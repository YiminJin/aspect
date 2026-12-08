/*
  This file is part of ASPECT, distributed under the GNU General Public
  License version 2 or later. See the file LICENSE for details.
*/
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/simulator/assemblers/fault_stress.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator_access.h>
#include <aspect/simulator_signals.h>
#include <aspect/time_stepping/interface.h>
#include <deal.II/fe/fe_values.h>
#include <fstream>
#include <iomanip>

namespace aspect
{
  namespace Postprocess
  {
    /** Compare the whole native field with the homogeneous midpoint equations.
     * Export the same samples at full precision for clean-run and retry comparisons. */
    template <int dim>
    class FixedFaultProbe : public Interface<dim>, public SimulatorAccess<dim>
    {
      public:
        static void declare_parameters(ParameterHandler &prm)
        {
          prm.enter_subsection("Postprocess");
          prm.enter_subsection("Fixed fault probe");
          prm.declare_entry("Compare homogeneous reference", "true",
                            Patterns::Bool(),
                            "Check both equivalent labels and every bulk sample against the homogeneous midpoint solution.");
          prm.leave_subsection();
          prm.leave_subsection();
        }

        void parse_parameters(ParameterHandler &prm) override
        {
          prm.enter_subsection("Postprocess");
          prm.enter_subsection("Fixed fault probe");
          homogeneous = prm.get_bool("Compare homogeneous reference");
          prm.leave_subsection();
          prm.leave_subsection();
        }

        void initialize() override
        {
          this->get_signals().pre_nonlinear_solver.connect([this](const SimulatorAccess<dim> &)
          {
            if (this->get_timestep_number()!=0 || Utilities::MPI::this_mpi_process(this->get_mpi_communicator())!=0)
              return;
            const auto &material=Plugins::get_plugin_as_type<const MaterialModel::PhaseFieldFault<dim>>(this->get_material_model());
            std::ofstream rates(this->get_output_directory()+"initial-vertex-rates");
            for (const auto &label : material.labels())
              rates << std::setprecision(17) << label.rate << '\n';
          });
        }

        std::pair<std::string,std::string> execute(TableHandler &) override
        {
          const auto &model = Plugins::get_plugin_as_type<const MaterialModel::PhaseFieldFault<dim>>(this->get_material_model());
          const auto &labels=model.labels();
          const unsigned int step = this->get_timestep_number();
          if (homogeneous)
            {
              AssertThrow(labels.size() == 2,ExcMessage("The homogeneous regression requires its two original endpoints."));
              AssertThrow(step <= 2 && this->get_time() == step*.0125 && this->get_timestep() == (step == 0 ? 0. : .0125),
                          ExcMessage("Unexpected homogeneous donor clock at step "+std::to_string(step)
                                     +" (time "+std::to_string(this->get_time())+", dt "+std::to_string(this->get_timestep())+")."));
            }

          const auto comm = this->get_mpi_communicator();
          const unsigned int rank = Utilities::MPI::this_mpi_process(comm);
          const auto directory = this->get_output_directory();
          std::ofstream snapshot(directory+"fault-"+std::to_string(step)+"-"+std::to_string(rank)+".txt");
          snapshot << std::setprecision(17) << this->get_time() << ' ' << this->get_timestep();
          for (unsigned int i=0; i<labels.size(); ++i)
            {
              snapshot << ' ' << labels[i].position;
              if (!model.label_ages().empty())
                snapshot << ' ' << model.label_ages().at(i);
              snapshot << ' ' << labels[i].slip << ' ' << labels[i].rate;
            }
          snapshot << '\n';

          // In the unit-width vertical band, -tau_xy is resolved shear and
          // p=tau_yy. The right wall applies 0.02+t Pa at the stage time.
          double rate=0., age=10., slip=0., shear_gradient=0., stress_xy=0., stress_yy=0., pressure=0.;
          if (homogeneous)
            for (unsigned int n=0; n<=step; ++n)
              {
                const double dt=n ? .0125 : 0., h=n ? dt/2. : .05;
                const double B=1./(1.+h), kappa=10.*h*B; // eta=10 Pa s, G=10 Pa
                const double angle=dt*(shear_gradient+rate);
                const double parent_xy=std::cos(angle)*stress_xy-std::sin(angle)*stress_yy;
                const double parent_yy=std::sin(angle)*stress_xy+std::cos(angle)*stress_yy;
                const double stage_xy=.02+n*.0125-.5*dt;
                pressure=B*parent_yy;
                const double compression=5.+2.*pressure;
                const double scale=.002*std::exp(-(.6+.015*std::log(age*.001/.008))/.025);
                double lo=0., hi=1.;
                for (unsigned int k=0; k<64; ++k)
                  {
                    const double v=.5*(lo+hi);
                    if (compression*.025*std::asinh(v/scale)+v < 3.85-stage_xy)
                      lo=v;
                    else
                      hi=v;
                  }
                rate=.5*(lo+hi);
                shear_gradient=(stage_xy-B*parent_xy)/kappa-rate;
                if (n)
                  {
                    stress_xy=2.*stage_xy-parent_xy;
                    stress_yy=2.*pressure-parent_yy;
                    slip+=dt*rate;
                    age=age*std::exp(-dt*rate/.008)-.008/rate*std::expm1(-dt*rate/.008);
                  }
              }
          const auto check = [](const double actual, const double expected)
          {
            AssertThrow(std::abs(actual-expected) <= 1.e-10+1.e-8*std::abs(expected),
                        ExcMessage("Fixed-fault midpoint comparison failed: measured "+std::to_string(actual)
                                   +", expected "+std::to_string(expected)));
          };
          if (homogeneous)
            for (unsigned int i=0; i<labels.size(); ++i)
              {
                const auto &section=labels[i];
                check(section.rate,rate);
                check(model.label_ages().at(i),age);
                check(section.slip,slip);
              }

          // Use the same QGauss(3) sample locations as the archived one-rank solver.
          const QGauss<dim> rule(3);
          FEValues<dim> fe(this->get_mapping(),this->get_fe(),rule,update_values | update_quadrature_points);
          std::vector<Vector<double>> values(rule.size(),Vector<double>(this->get_fe().n_components()));
          unsigned int points = 0;
          const auto &intro = this->introspection().component_indices;
          const auto &fields = this->introspection();
          const auto xx = fields.compositional_index_for_name("stress_xx");
          const auto yy = fields.compositional_index_for_name("stress_yy");
          const auto xy = fields.compositional_index_for_name("stress_xy");
          const auto phase = fields.compositional_index_for_name(this->get_parameters().surface_energy_model.composition);
          if (step == 0)
            check_density_ignores_stress(xx);
          for (const auto &cell : this->get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                if (step == 0 && points == 0)
                  check_stress_load_work(cell);
                fe.reinit(cell);
                fe.get_function_values(this->get_solution(),values);
                for (unsigned int q=0; q<rule.size(); ++q)
                  {
                    ++points;
                    snapshot << cell->id() << ' ' << q << ' ' << fe.quadrature_point(q);
                    const auto &v = values[q];
                    // Snapshot columns follow the donor's physical field order.
                    const auto snapshot_components =
                    {
                      intro.velocities[0], intro.velocities[1], intro.pressure, intro.temperature,
                      intro.compositional_fields[xx], intro.compositional_fields[yy],
                      intro.compositional_fields[xy], intro.compositional_fields[phase]
                    };
                    for (const unsigned int component : snapshot_components)
                      snapshot << ' ' << v[component];
                    snapshot << '\n';
                    if (homogeneous)
                      {
                        check(v[intro.velocities[0]],0.);
                        check(v[intro.velocities[1]],shear_gradient*fe.quadrature_point(q)[0]);
                        check(v[intro.pressure],pressure);
                        check(v[intro.temperature],293.);
                        check(v[intro.compositional_fields[xx]],-stress_yy);
                        check(v[intro.compositional_fields[yy]],stress_yy);
                        check(v[intro.compositional_fields[xy]],stress_xy);
                        check(v[intro.compositional_fields[phase]],.35);
                      }
                  }
              }
          const auto total = Utilities::MPI::sum(points,comm);
          if (rank == 0)
            std::ofstream(directory+"fault-checks",step==0 ? std::ios::out : std::ios::app) << step << ' ' << total << '\n';
          return {"Fixed fault probe", "sampled accepted fields"};
        }

      private:
        // Use the production assembler on a nonconstant prescribed stress. A
        // Q2 velocity w=(x^2+y, xy+y^2) is represented exactly by its nodes.
        // Compare r.w against the analytic gradient, including shear and sign.
        void check_stress_load_work(const typename DoFHandler<dim>::active_cell_iterator &cell) const
        {
          const auto &intro = this->introspection();
          const auto &system = this->get_fe();
          const unsigned int n = intro.stokes_dof_info.size();
          const QGauss<dim> rule(4);
          Assemblers::FaultStressLoad<dim> assembler;
          assembler.initialize_simulator(this->get_simulator());
          const bool rebuild_matrix[] = {true, false};
          for (const bool rebuild : rebuild_matrix)
          {
            internal::Assembly::Scratch::StokesSystem<dim> scratch(system,this->get_mapping(),rule,QGauss<dim-1>(3),
                                                                   update_gradients | update_quadrature_points | update_JxW_values,update_default,
                                                                   intro.n_compositional_fields,n,false,false,rebuild,false,false);
            internal::Assembly::CopyData::StokesSystem<dim> data(n,false);
            scratch.reinit(cell);
            data.local_rhs = 0.;
            assembler.create_additional_material_model_outputs(scratch.material_model_outputs);
            auto offset = scratch.material_model_outputs.template get_additional_output_object<MaterialModel::FaultStressOffset<dim>>();
            const auto &fe = scratch.finite_element_values;
            double expected_work = 0.;
            for (unsigned int q=0; q<rule.size(); ++q)
              {
                const auto &point = fe.quadrature_point(q);
                const double x = point[0], y = point[1];
                auto &stress = offset->stress[q];
                stress[0][0] = 1.+x*y;
                stress[1][1] = 2.-y;
                stress[0][1] = .5+x*y*y;
                expected_work -= fe.JxW(q)*(stress[0][0]*2.*x + stress[1][1]*(x+2.*y) + stress[0][1]*(1.+y));
              }
            assembler.execute(scratch,data);
            double work = 0.;
            for (unsigned int i=0; i<n; ++i)
              {
                const auto index = intro.stokes_dof_info[i].local_dof_index;
                const auto component = system.system_to_component_index(index).first;
                if (component == intro.component_indices.pressure)
                  {
                    AssertThrow(data.local_rhs[i] == 0.,ExcMessage("Stress load reached a pressure test."));
                    continue;
                  }
                const auto p = this->get_mapping().transform_unit_to_real_cell(cell,system.unit_support_point(index));
                work += data.local_rhs[i]*(component == intro.component_indices.velocities[0] ?
                                           p[0]*p[0]+p[1] : p[0]*p[1]+p[1]*p[1]);
              }
            AssertThrow(std::abs(expected_work) > 1.e-6 && std::abs(work-expected_work) < 1.e-12,
                        ExcMessage("Incorrect stress-offset virtual work."));
          }
        }

        void check_density_ignores_stress(const unsigned int stress_field) const
        {
          const auto n = this->n_compositional_fields();
          MaterialModel::MaterialModelInputs<dim> in(2,n);
          MaterialModel::MaterialModelOutputs<dim> out(2,n);
          for (unsigned int q=0; q<2; ++q)
            {
              in.temperature[q] = 293.;
              in.pressure[q] = 0.;
              std::fill(in.composition[q].begin(),in.composition[q].end(),0.);
              in.composition[q][stress_field] = q == 0 ? 1. : 1.e6;
            }
          this->get_material_model().evaluate(in,out);
          AssertThrow(out.densities[0] == 3300. && out.densities[1] == out.densities[0],
                      ExcMessage("Positive fault stress changed the background density."));
        }

        bool homogeneous;
    };

    ASPECT_REGISTER_POSTPROCESSOR(FixedFaultProbe,"fixed fault probe","Read accepted fields for the fixed fault regression.")
  }
}


namespace aspect
{
  namespace TimeStepping
  {
    /** Discard one fully solved first interval and retry it at half length. */
    template <int dim>
    class RejectLongFirstStep : public Interface<dim>, public SimulatorAccess<dim>
    {
      public:
        double execute() override
        {
          return std::numeric_limits<double>::max();
        }

        std::pair<Reaction,double> determine_reaction(const TimeStepInfo &) override
        {
          if (!already_rejected && this->get_timestep_number() == 1 && this->get_timestep() > .02)
            {
              already_rejected = true;
              return {Reaction::repeat_step,.5*this->get_timestep()};
            }
          return {Reaction::advance,std::numeric_limits<double>::max()};
        }

      private:
        bool already_rejected = false;
    };

    ASPECT_REGISTER_TIME_STEPPING_MODEL(RejectLongFirstStep, "reject long first fault step",
                                        "Fixed fault regression fixture that requests a retry after Stokes convergence.")
  }
}
