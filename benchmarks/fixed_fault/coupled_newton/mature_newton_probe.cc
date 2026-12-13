/*
  This file is part of ASPECT, distributed under the GNU General Public
  License version 2 or later. See the file LICENSE for details.
*/

#include <aspect/simulator/solver/fault_stokes_coupling.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator/assemblers/fault_stress.h>
#include <aspect/simulator/assemblers/stokes.h>
#include <aspect/simulator_signals.h>
#include <deal.II/fe/fe_dgq.h>

#include <fstream>
#include <iomanip>

namespace aspect
{
  namespace
  {
    using BlockVector = LinearAlgebra::BlockVector;
    using Coupling = FaultStokesCoupling<2>;

    // Set a nonuniform Q2 velocity or Q1 pressure perturbation at owned nodes.
    // The velocity satisfies all the fixture's homogeneous essential conditions.
    BlockVector direction(const SimulatorAccess<2> &sim, const bool velocity, const bool pressure)
    {
      const auto &intro = sim.introspection();
      BlockVector owned(intro.index_sets.system_partitioning,sim.get_mpi_communicator());
      const auto &fe = sim.get_fe();
      std::vector<types::global_dof_index> dofs(fe.n_dofs_per_cell());
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(dofs);
            for (const auto &entry : intro.stokes_dof_info)
              {
                const unsigned int i = entry.local_dof_index;
                if (!sim.get_dof_handler().locally_owned_dofs().is_element(dofs[i]))
                  continue;
                const Point<2> x = sim.get_mapping().transform_unit_to_real_cell(cell,fe.unit_support_point(i));
                const unsigned int component = fe.system_to_component_index(i).first;
                if (velocity && component == intro.component_indices.velocities[0])
                  owned(dofs[i]) = 2*x[0]*(1-x[0])*x[1]*(1-x[1]);
                if (velocity && component == intro.component_indices.velocities[1])
                  owned(dofs[i]) = x[0]*(1-.7*x[0])*(1-x[1]);
                if (pressure && component == intro.component_indices.pressure)
                  owned(dofs[i]) = .3+x[0]*(1-2*x[1])+.5*x[1];
              }
          }
      owned.compress(VectorOperation::insert);
      return owned;
    }

    BlockVector ghosted(const SimulatorAccess<2> &sim, const BlockVector &owned)
    {
      const auto &index = sim.introspection().index_sets;
      BlockVector fields(index.system_partitioning,index.system_relevant_partitioning,sim.get_mpi_communicator());
      fields = owned;
      return fields;
    }

    // For residual differences assemble the Q3 plane-strain weak form at the
    // supplied physical field and use the actual FaultStressLoad for its RHS.
    // For the analytic bulk action multiply the two ordinary Stokes assemblers'
    // local matrix by (du,dp/pressure_scaling). Neither action assumes that
    // per-cell quadrature indices can be compared between MPI partitions.
    BlockVector bulk(const SimulatorAccess<2> &sim,
                     const BlockVector        &fields,
                     const BlockVector        *physical_direction)
    {
      const auto &intro = sim.introspection();
      const auto &extract = intro.extractors;
      const auto &fe = sim.get_fe();
      const auto &mapping = sim.get_mapping();
      const double scale = sim.get_pressure_scaling();
      const unsigned int n = intro.stokes_dof_info.size();
      const QGauss<2> rule(3);
      internal::Assembly::Scratch::StokesSystem<2> scratch(fe,mapping,rule,QGauss<1>(3),
                                                           update_values | update_gradients | update_JxW_values | update_quadrature_points,
                                                           update_default,intro.n_compositional_fields,n,false,false,true,false,false);
      Assemblers::FaultStressLoad<2> load;
      Assemblers::StokesIncompressibleTerms<2> stokes;
      Assemblers::StokesCompressibleStrainRateViscosityTerm<2> plane_strain;
      load.initialize_simulator(sim.get_simulator());
      stokes.initialize_simulator(sim.get_simulator());
      plane_strain.initialize_simulator(sim.get_simulator());
      load.create_additional_material_model_outputs(scratch.material_model_outputs);
      BlockVector result(intro.index_sets.stokes_partitioning,sim.get_mpi_communicator());
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            internal::Assembly::CopyData::StokesSystem<2> data(n,false);
            scratch.reinit(cell);
            cell->get_dof_indices(scratch.local_dof_indices);
            data.extract_stokes_dof_indices(scratch.local_dof_indices,intro);
            const auto &fv = scratch.finite_element_values;
            auto &in = scratch.material_model_inputs;
            in.reinit(fv,cell,intro,fields);
            sim.get_material_model().evaluate(in,scratch.material_model_outputs);
            Vector<double> local(n);
            if (physical_direction)
              {
                stokes.execute(scratch,data);
                plane_strain.execute(scratch,data);
                Vector<double> increment(n);
                for (unsigned int i=0; i<n; ++i)
                  {
                    const auto index = intro.stokes_dof_info[i].local_dof_index;
                    const bool is_pressure = fe.system_to_component_index(index).first == intro.component_indices.pressure;
                    increment[i] = (*physical_direction)(data.local_dof_indices[i]) / (is_pressure ? scale : 1.);
                  }
                data.local_matrix.vmult(local,increment);
              }
            else
              {
                load.execute(scratch,data);
                for (unsigned int q=0; q<rule.size(); ++q)
                  {
                    auto dev = in.strain_rate[q];
                    dev -= trace(dev)/3. * unit_symmetric_tensor<2>();
                    for (unsigned int i=0; i<n; ++i)
                      {
                        const auto index = intro.stokes_dof_info[i].local_dof_index;
                        local[i] += fv.JxW(q) *
                                    (2*scratch.material_model_outputs.viscosities[q]*dev*fv[extract.velocities].symmetric_gradient(index,q)
                                     - in.pressure[q]*fv[extract.velocities].divergence(index,q)
                                     - scale*trace(in.strain_rate[q])*fv[extract.pressure].value(index,q));
                      }
                  }
                local -= data.local_rhs;
              }
            sim.get_current_constraints().distribute_local_to_global(local,data.local_dof_indices,result);
          }
      result.compress(VectorOperation::add);
      return result;
    }

    struct Residual
    {
      std::vector<double> fault;
      BlockVector rock;
    };

    void check_action(const SimulatorAccess<2> &sim,
                      Coupling                 &coupling,
                      const bool                prescribed)
    {
      const auto &intro = sim.introspection();
      const auto comm = sim.get_mpi_communicator();
      std::ofstream log;
      if (Utilities::MPI::this_mpi_process(comm) == 0)
        {
          log.open(sim.get_output_directory()+"coupled-actions.csv");
          log << "direction,h,bulk_action,bulk_error,continuity_action,continuity_error,section_action,section_error\n"
              << std::setprecision(17);
        }

      BlockVector base(intro.index_sets.system_partitioning,comm);
      base = sim.get_old_solution();
      std::vector<double> rates(5), dr(5);
      for (unsigned int i=0; i<rates.size(); ++i)
        {
          rates[i] = .025+.006*i;
          dr[i] = (i%2 ? -1. : 1.)*(.012+.002*i);
        }
      const auto base_fields = ghosted(sim,base);
      const auto at_base = coupling.linearize_section_balance(base_fields,rates);
      double imbalance = 0.;
      for (const auto value : at_base.balance.residual)
        imbalance = std::max(imbalance,std::abs(value));
      AssertThrow(imbalance>1e-4, ExcMessage("The linearization must have a resolved nonzero fault residual."));
      const auto samples = coupling.sample_bulk(base_fields);
      AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(samples.size()),comm)>0,
                  ExcMessage("All ranks must contribute to the section integral."));
      double filter_signal=0.;
      for (const auto &p : samples)
        filter_signal = std::max(filter_signal,std::abs(p.compression-p.raw_compression));
      filter_signal = Utilities::MPI::max(filter_signal,comm);
      AssertThrow(prescribed || filter_signal>1e-6,ExcMessage("The test must exercise normal traction smoothing."));
      sim.get_pcout() << "Newton probe: section imbalance " << imbalance << ", maximum normal-filter change "
                      << filter_signal << " Pa, minimum active points per rank "
                      << Utilities::MPI::min(static_cast<unsigned int>(samples.size()),comm) << std::endl;

      const std::vector<std::string> directions = {"velocity", "pressure", "slip", "mixed", "recovered", "floor"};
      for (const auto &name : directions)
        {
          auto trial = base;
          auto trial_rates = rates;
          auto rate_direction = dr;
          if (name=="velocity" || name=="pressure")
            std::fill(rate_direction.begin(),rate_direction.end(),0.);
          if (name=="floor")
            {
              trial_rates[2] = coupling.minimum_speed();
              std::fill(rate_direction.begin(),rate_direction.end(),0.);
              rate_direction[2] = dr[2];
              // Put the raw residual on opposite sides of the complementarity
              // condition at exactly the same speed. A clamped row must release.
              if (!prescribed)
                {
                  trial.block(intro.block_indices.pressure).add(10.);
                  const auto locked = coupling.linearize_section_balance(ghosted(sim,trial),trial_rates);
                  const auto released = coupling.linearize_section_balance(base_fields,trial_rates);
                  AssertThrow(locked.active[2] && !released.active[2],ExcMessage("Expected floor activation and release."));
                }
            }
          const bool mixed = name=="mixed" || name=="recovered";
          const auto du = direction(sim,name=="velocity" || mixed,name=="pressure" || mixed);
          const auto dg = ghosted(sim,du);
          const auto trial_fields = ghosted(sim,trial);
          auto system = coupling.linearize_section_balance(trial_fields,trial_rates);
          auto rate_action = system.bulk_to_fault(dg);
          if (name=="recovered")
            {
              // The recovered correction must cancel the current row imbalance.
              // Dropping that term instead gives zero first variation at every row.
              auto rhs = rate_action;
              for (unsigned int i=0; i<rhs.size(); ++i)
                rhs[i] += system.balance.residual[i];
              rate_direction = system.solve_rates(rhs);
            }
          const auto stiffness = system.balance.rate_tangent(rate_direction);
          for (unsigned int i=0; i<rate_action.size(); ++i)
            {
              rate_action[i] -= stiffness[i];
              if (name=="recovered")
                AssertThrow(std::abs(rate_action[i]+system.balance.residual[i]) < 1.e-12*imbalance,
                            ExcMessage("Recovered rate correction failed to cancel the nonzero section residual."));
            }
          auto bulk_action = bulk(sim,trial_fields,&dg);
          BlockVector slip_load(intro.index_sets.stokes_partitioning,comm);
          system.add_slip_rhs(rate_direction,slip_load);
          bulk_action -= slip_load;

          const auto residual = [&](const double delta)
          {
            auto x = trial;
            x.add(delta,du);
            const auto fields = ghosted(sim,x);
            auto speed = trial_rates;
            for (unsigned int i=0; i<speed.size(); ++i)
              speed[i] += delta*rate_direction[i];
            coupling.set_trial_rates(fields,speed);
            return Residual {coupling.linearize_section_balance(fields,speed).balance.residual,bulk(sim,fields,nullptr)};
          };
          const std::array<double,2> step_sizes = {{1e-3, 1e-4}};
          for (const double h : step_sizes)
            {
              // Centered in the interior. The floor uses a second-order
              // forward difference, with both trial speeds admissible.
              auto minus = residual(name=="floor" ? 0. : -h);
              auto plus = residual(h);
              if (name=="floor")
                {
                  auto twice = residual(2*h);
                  plus.rock *= 4.;
                  plus.rock -= twice.rock;
                  minus.rock *= 3.;
                  for (unsigned int i=0; i<rates.size(); ++i)
                    {
                      plus.fault[i] = 4*plus.fault[i]-twice.fault[i];
                      minus.fault[i] *= 3.;
                    }
                }
              plus.rock -= minus.rock;
              plus.rock *= .5/h;
              plus.rock -= bulk_action;
              double section_scale = 0., section_error = 0.;
              for (unsigned int i=0; i<rates.size(); ++i)
                {
                  section_error = std::max(section_error,std::abs((plus.fault[i]-minus.fault[i])/(2*h)-rate_action[i]));
                  section_scale = std::max(section_scale,std::abs(rate_action[i]));
                }
              const double momentum_action = bulk_action.block(0).l2_norm();
              const double momentum_error = plus.rock.block(0).l2_norm();
              const double continuity_action = bulk_action.block(1).l2_norm();
              const double continuity_error = plus.rock.block(1).l2_norm();
              if (log.is_open())
                log << name << ',' << h << ',' << momentum_action << ',' << momentum_error
                    << ',' << continuity_action << ',' << continuity_error << ','
                    << section_scale << ',' << section_error << '\n';
            }
        }
      std::vector<double> accepted;
      for (const auto &label : Plugins::get_plugin_as_type<const MaterialModel::PhaseFieldFault<2>>(sim.get_material_model()).labels())
        accepted.push_back(label.rate);
      coupling.set_trial_rates(base_fields,accepted);
    }
  }

  namespace MaterialModel
  {
    template <int dim>
    class MatureNewtonProbe : public PhaseFieldFault<dim>
    {
      public:
        static void declare_parameters(ParameterHandler &) {}

        void initialize() override
        {
          PhaseFieldFault<dim>::initialize();
          this->get_signals().post_advection_solver.connect(
            [this](const SimulatorAccess<dim> &, const bool temperature, const unsigned int c, const SolverControl &)
          {
            if constexpr (dim == 2)
              if (this->get_timestep_number() == 2 && !temperature
                  && c == this->introspection().compositional_index_for_name("stress_xy"))
                {
                  // The ordinary field stage has installed the transported parent.
                  // Step two starts with nonzero, spatially varying accepted stress.
                  const bool prescribed = this->normal_compression(Point<dim>(),0.,0.) == this->normal_compression(Point<dim>(),1.,0.);
                  check_action(*this,*this->coupling,prescribed);
                }
          });
        }
    };
    ASPECT_REGISTER_MATERIAL_MODEL(MatureNewtonProbe,"mature Newton probe","Directional differences at fixed accepted mature-fault history.")
  }

  namespace Postprocess
  {
    template <int dim>
    class AcceptedSectionTractions : public Interface<dim>, public SimulatorAccess<dim>
    {
      public:
        void initialize() override
        {
          this->get_signals().set_assemblers.connect(
            [this](const SimulatorAccess<dim> &, Assemblers::Manager<dim> &manager)
          {
            // The ordinary open box uses these three volume operators.
            // A second Newton viscosity assembler changes the actual Jacobian.
            unsigned int bulk = 0, deviator = 0, projected_load = 0;
            for (const auto &assembler : manager.stokes_system)
              {
                bulk += dynamic_cast<Assemblers::StokesIncompressibleTerms<dim> *>(assembler.get()) != nullptr;
                deviator += dynamic_cast<Assemblers::StokesCompressibleStrainRateViscosityTerm<dim> *>(assembler.get()) != nullptr;
                projected_load += dynamic_cast<Assemblers::FaultStressLoad<dim> *>(assembler.get()) != nullptr;
              }
            AssertThrow(manager.stokes_system.size() == 3 && bulk == 1 && deviator == 1 && projected_load == 1,
                        ExcMessage("Unexpected mature fault Stokes operator list on the traction-anchored box."));
            AssertThrow(!manager.stokes_preconditioner.empty() &&
                        dynamic_cast<Assemblers::StokesPreconditioner<dim> *>(manager.stokes_preconditioner.front().get()),
                        ExcMessage("Expected the ordinary block Stokes preconditioner."));
            this->get_pcout() << "Mature probe assemblers: bulk, plane strain, projected load; ordinary preconditioner." << std::endl;
          });
          this->get_signals().post_advection_solver.connect(
            [this](const SimulatorAccess<dim> &, const bool temperature, const unsigned int c, const SolverControl &)
          {
            const auto &intro = this->introspection();
            if (!temperature && intro.get_composition_descriptions()[c].type == CompositionalFieldDescription::stress)
              {
                const auto &base = this->get_fe().base_element(intro.base_elements.compositional_fields[c]);
                AssertThrow(this->get_parameters().compositional_field_methods[c] ==
                            Parameters<dim>::AdvectionFieldMethod::explicit_dg_ssprk3 &&
                            base.degree == 2 && dynamic_cast<const FE_DGQ<dim> *>(&base),
                            ExcMessage("Expected explicit DG SSPRK3 on a nodal DGQ2 stress field."));
              }
            this->get_pcout() << "Mature probe field completion: "
                              << (temperature ? "temperature" : this->introspection().name_for_compositional_index(c))
                              << std::endl;
          });
          this->get_signals().post_nonlinear_solver.connect([this](const SolverControl &control)
          {
            this->get_pcout() << "Mature probe mechanics completion: " << control.last_step() << std::endl;
          });
        }

        std::pair<std::string,std::string> execute(TableHandler &) override
        {
          const auto &fault = Plugins::get_plugin_as_type<const MaterialModel::PhaseFieldFault<dim>>(this->get_material_model());
          if (Utilities::MPI::this_mpi_process(this->get_mpi_communicator())==0)
            {
              std::ofstream out(this->get_output_directory()+"tractions-"+std::to_string(this->get_timestep_number())+".csv");
              out << "id,raw_Pa,filtered_Pa,shear_Pa\n" << std::setprecision(17);
              const auto &tractions = fault.section_tractions();
              for (unsigned int i=0; i<fault.labels().size(); ++i)
                out << i << ',' << tractions[0].at(i) << ',' << tractions[1].at(i) << ',' << tractions[2].at(i) << '\n';
              out.close();
              AssertThrow(out,ExcIO());
            }
          return {"Accepted section tractions","raw, filtered and shear"};
        }
    };
    ASPECT_REGISTER_POSTPROCESSOR(AcceptedSectionTractions,"accepted section tractions","Export the accepted Q1 tractions for the coupled Newton regression.")
  }
}
