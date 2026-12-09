/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator/assemblers/fault_stress.h>
#include <aspect/simulator/assemblers/stokes.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/simulator_signals.h>

#include <fstream>

namespace aspect::Postprocess
{
  namespace
  {
    // Before elimination of the prescribed walls, pair G times the physical
    // midpoint momentum row with the affine virtual displacement (y,0) m.
    double growing_work(const SimulatorAccess<2>                    &sim,
                        const GrowingFault::StripMaterialHistory<2> &material,
                        const bool                                   record_band)
    {
      const auto &solution = sim.get_solution();
      GrowingFault::FaultStageSystem system(sim,material,solution);
      system.freeze_direction_neighborhood();
      // Keep the actual SSPRK3 parent of this assembly. Its stress and
      // recoverable shear moments identify the stage even at inflow cells.
      double incoming_shear_stress = 0.;
      double incoming_cohesive_shear = 0.;
      for (const auto &[id,cell] : system.cells)
        {
          const auto &parcel = material.transported_parent(id);
          for (unsigned int q=0; q<cell.points.size(); ++q)
            {
              incoming_shear_stress += cell.points[q].area * parcel[q].stress[0][1];
              incoming_cohesive_shear += cell.points[q].area * 2. * parcel[q].cohesive_strain[0][1];
            }
        }
      const auto name = sim.get_output_directory()+"incoming-"+Utilities::int_to_string(sim.get_timestep_number(),4)+".csv";
      std::ofstream incoming(name);
      incoming << "stress_xy_Pa_m2,cohesive_shear_m2,formed,eligible\n" << std::setprecision(17)
               << incoming_shear_stress << ',' << incoming_cohesive_shear << ','
               << std::count(system.formed.begin(), system.formed.end(), 1u) << ','
               << std::count(system.eligible.begin(), system.eligible.end(), 1u) << '\n';
      const auto &sections = *material.staged_sections();
      for (unsigned int k=0; k<sections.size(); ++k)
        system.angles[k] = sections[k].angle;
      auto stage = system.initial;
      for (const auto i : system.owned)
        if (i < system.nv)
          stage[i] = system.h * solution.block(0)[i];
        else if (i < system.phase_begin)
          stage[i] = solution.block(1)[i-system.nv] / system.G;
        else
          stage[i] = .5*(solution.block(system.phase_block)[i-system.phase_begin] + system.lower[i]);
      stage.update_ghost_values();
      const auto evaluation = system.assemble_stage(stage, record_band ? GrowingFault::FaultStageSystem::EvaluationMode::candidate_recovery : GrowingFault::FaultStageSystem::EvaluationMode::residual);
      // The accepted DG stress preserves cell moments. Recover the actual
      // midpoint shear before that projection for the traction-versus-slip
      // test across the horizontal band.
      if (record_band)
        {
          std::ofstream band(sim.get_output_directory()+"band-"+Utilities::int_to_string(sim.get_timestep_number(),4)+".csv");
          band << "cell,q,section,area,phase,traction_Pa,resistance_Pa,cohesive_shear,rate_per_s\n"
               << std::setprecision(17);
          for (const auto &[id,cell] : system.cells)
            for (unsigned int q=0; q<cell.points.size(); ++q)
              {
                const auto &point = cell.points[q];
                const auto &incoming = material.transported_parent(id)[q];
                const auto &endpoint = evaluation.candidate.cells.at(id)[q];
                const auto &accepted = material.history().cells.at(id)[q];
                double phase = 0.;
                for (unsigned int i=0; i<cell.indices.size(); ++i)
                  phase += point.shapes[i].phase * stage[cell.indices[i]];
                band << id << ',' << q << ',' << point.strip.value() << ',' << point.area << ',' << phase << ','
                     << .5*(incoming.stress[0][1]+endpoint.stress[0][1]) << ','
                     << evaluation.roots[point.strip.value()].resistance << ','
                     << incoming.cohesive_strain[0][1]+endpoint.cohesive_strain[0][1] << ','
                     << (endpoint.signed_shear-accepted.signed_shear)/(2.*system.h) << '\n';
              }
        }
      const auto &fe = sim.get_fe();
      const auto vx = sim.introspection().component_indices.velocities[0];
      const auto &element = fe.base_element(fe.component_to_base_index(vx).first);
      std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
      std::map<types::global_dof_index,double> test;
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(ids);
            for (unsigned int j=0; j<element.n_dofs_per_cell(); ++j)
              test[ids[fe.component_to_system_index(vx,j)]] =
                sim.get_mapping().transform_unit_to_real_cell(cell,element.unit_support_point(j))[1];
          }
      double work = 0.;
      for (const auto &[i,y] : test)
        work += system.G * evaluation.residual[i] * y;
      return work;
    }

    // Pair the ordinary unconstrained Stokes matrix action minus the material
    // load with the same (y,0) test. The local matrix uses scaled pressure.
    double mature_work(const SimulatorAccess<2> &sim)
    {
      const auto &fe = sim.get_fe();
      const auto &intro = sim.introspection();
      const unsigned int n = intro.stokes_dof_info.size();
      const auto &solution = sim.get_solution();
      internal::Assembly::Scratch::StokesSystem<2> scratch(fe,sim.get_mapping(),QGauss<2>(3),QGauss<1>(3),
                                                           update_values | update_gradients | update_JxW_values | update_quadrature_points,
                                                           update_default,intro.n_compositional_fields,n,false,false,true,false,false);
      Assemblers::StokesIncompressibleTerms<2> bulk;
      Assemblers::StokesCompressibleStrainRateViscosityTerm<2> deviator;
      Assemblers::FaultStressLoad<2> load;
      bulk.initialize_simulator(sim.get_simulator());
      deviator.initialize_simulator(sim.get_simulator());
      load.initialize_simulator(sim.get_simulator());
      load.create_additional_material_model_outputs(scratch.material_model_outputs);
      double work = 0.;
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            internal::Assembly::CopyData::StokesSystem<2> data(n,false);
            scratch.reinit(cell);
            cell->get_dof_indices(scratch.local_dof_indices);
            data.extract_stokes_dof_indices(scratch.local_dof_indices,intro);
            scratch.material_model_inputs.reinit(scratch.finite_element_values,cell,intro,solution);
            sim.get_material_model().evaluate(scratch.material_model_inputs,scratch.material_model_outputs);
            bulk.execute(scratch,data);
            deviator.execute(scratch,data);
            load.execute(scratch,data);
            Vector<double> state(n), test(n), local(n);
            for (unsigned int i=0; i<n; ++i)
              {
                const auto [c,j] = fe.system_to_component_index(intro.stokes_dof_info[i].local_dof_index);
                state(i) = solution[data.local_dof_indices[i]];
                if (c == intro.component_indices.pressure)
                  state(i) /= sim.get_pressure_scaling();
                if (c == intro.component_indices.velocities[0])
                  {
                    const auto &element = fe.base_element(fe.component_to_base_index(c).first);
                    test(i) = sim.get_mapping().transform_unit_to_real_cell(cell,element.unit_support_point(j))[1];
                  }
              }
            data.local_matrix.vmult(local,state);
            local -= data.local_rhs;
            work += test * local;
          }
      return work;
    }
  }

  template <int dim>
  class FormedReduction : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      static void declare_parameters(ParameterHandler &prm)
      {
        prm.enter_subsection("Postprocess");
        prm.enter_subsection("Formed reduction");
        prm.declare_entry("Record band traction", "false", Patterns::Bool(),
                          "Export midpoint shear before DG projection for the horizontal-band experiment.");
        prm.leave_subsection();
        prm.leave_subsection();
      }

      void parse_parameters(ParameterHandler &prm) override
      {
        prm.enter_subsection("Postprocess");
        prm.enter_subsection("Formed reduction");
        record_band = prm.get_bool("Record band traction");
        prm.leave_subsection();
        prm.leave_subsection();
      }

      void initialize() override
      {
        if constexpr (dim == 2)
          {
            AssertThrow(Utilities::MPI::n_mpi_processes(this->get_mpi_communicator())==1,
                        ExcMessage("The matched-state specimen reads a serial velocity parent."));
            this->get_signals().post_accept_timestep.connect([this](LinearAlgebra::BlockVector &solution)
            {
              if (this->get_timestep_number()!=0)
                return;
              // The mature route equilibrates velocity at clock zero; the
              // growing route seeds its material and takes no mechanical
              // step. Install precisely the former accepted velocity in the
              // second run before either route's first tensor transport.
              const auto name = this->get_output_directory()+"initial-velocity.txt";
              const auto &fault = dynamic_cast<const MaterialModel::PhaseFieldFault<dim> &>(this->get_material_model());
              if (fault.uses_coupled_phase_mechanics())
                {
                  std::ifstream in(name);
                  LinearAlgebra::Vector owned(this->introspection().index_sets.system_partitioning[0],
                                              this->get_mpi_communicator());
                  for (unsigned int i=0; i<owned.size(); ++i)
                    {
                      unsigned int id;
                      double value;
                      AssertThrow((in >> id >> value) && i==id && std::isfinite(value), ExcMessage("Invalid matched velocity file."));
                      owned[i] = value;
                    }
                  owned.compress(VectorOperation::insert);
                  solution.block(0) = owned;
                }
              else
                {
                  std::ofstream out(name);
                  out << std::setprecision(17);
                  for (unsigned int i=0; i<solution.block(0).size(); ++i)
                    out << i << ' ' << solution.block(0)[i] << '\n';
                }
            });
            this->get_signals().post_nonlinear_solver.connect([this](const SolverControl &)
            {
              if (this->get_timestep_number()==0)
                return;
              const auto &fault = dynamic_cast<const MaterialModel::PhaseFieldFault<dim> &>(this->get_material_model());
              const double work = fault.uses_coupled_phase_mechanics() ? growing_work(*this,fault.strip_history(),record_band) : mature_work(*this);
              std::ofstream out(this->get_output_directory()+"work-"+Utilities::int_to_string(this->get_timestep_number(),4)+".txt");
              out << std::setprecision(17) << work << '\n';
            });
          }
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim == 2)
          {
            const auto &intro = this->introspection();
            const auto &fault = dynamic_cast<const MaterialModel::PhaseFieldFault<dim> &>(this->get_material_model());
            if (!fault.uses_coupled_phase_mechanics() && !fault.section_tractions()[2].empty())
              {
                std::ofstream tractions(this->get_output_directory()+"section-shear-"+
                                        Utilities::int_to_string(this->get_timestep_number(),4)+".txt");
                tractions << std::setprecision(17);
                for (const double value : fault.section_tractions()[2])
                  tractions << value << '\n';
              }
            std::array<unsigned int,4> fields;
            const std::array<std::string,4> names {{"stress_xx","stress_yy","stress_xy","phase_field"}};
            for (unsigned int c=0; c<4; ++c)
              fields[c] = intro.compositional_index_for_name(names[c]);
            const QGauss<dim> rule(8);
            FEValues<dim> fe(this->get_mapping(),this->get_fe(),rule,
                             update_values | update_gradients | update_quadrature_points | update_JxW_values);
            std::array<std::vector<double>,4> vals;
            for (auto &v : vals) v.resize(rule.size());
            const auto path = this->get_output_directory()+"accepted-"+Utilities::int_to_string(this->get_timestep_number(),4)+".csv";
            std::ofstream out(path);
            out << "cell,q,x,y,area,xx,yy,xy,phase,ux,uy,exx,eyy,exy\n" << std::setprecision(17);
            for (const auto &cell : this->get_dof_handler().active_cell_iterators())
              if (cell->is_locally_owned())
                {
                  fe.reinit(cell);
                  for (unsigned int c=0; c<4; ++c)
                    fe[intro.extractors.compositional_fields[fields[c]]].get_function_values(this->get_solution(),vals[c]);
                  std::vector<Tensor<1,dim>> u(rule.size());
                  fe[intro.extractors.velocities].get_function_values(this->get_solution(),u);
                  std::vector<SymmetricTensor<2,dim>> strain(rule.size());
                  fe[intro.extractors.velocities].get_function_symmetric_gradients(this->get_solution(),strain);
                  for (unsigned int q=0; q<rule.size(); ++q)
                    {
                      const auto &p = fe.quadrature_point(q);
                      out << cell->id() << ',' << q << ',' << p[0] << ',' << p[1] << ',' << fe.JxW(q);
                      for (const auto &v : vals) out << ',' << v[q];
                      out << ',' << u[q][0] << ',' << u[q][1] << ',' << strain[q][0][0] << ',' << strain[q][1][1] << ',' << strain[q][0][1] << '\n';
                    }
                }
          }
        return {};
      }

    private:
      bool record_band = false;
  };

  ASPECT_REGISTER_POSTPROCESSOR(FormedReduction,
                                "formed reduction",
                                "Measure accepted planar stress and unconstrained shear work in both fault solvers.")
}
