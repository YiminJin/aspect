/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/postprocess/interface.h>
#if __has_include(<aspect/simulator/solver/fault_coupling_system.h>)
#include <aspect/simulator/solver/fault_coupling_system.h>
#else
#include <aspect/simulator/solver/midpoint_system.h>
#endif
#include <aspect/simulator_signals.h>
#include <fstream>
#include <type_traits>

namespace aspect::Postprocess
{
  template<int dim> class ComparePreturn : public Interface<dim>, public SimulatorAccess<dim>
  {
      // Replay the small mesh's midpoint iterations before its first physical solve.
      // This object cannot accept a timestep or publish a material candidate.
      void capture_first_turn(const SimulatorAccess<2> &sim)
      {
        const auto &mat=dynamic_cast<const MaterialModel::PhaseFieldFault<2>&>(sim.get_material_model()).strip_history();
        GrowingFault::MidpointSystem op(sim,mat,sim.get_solution());
        op.freeze_direction_neighborhood();
        const unsigned int rank=Utilities::MPI::this_mpi_process(op.comm);
        const std::string file=sim.get_output_directory()+"/r"+std::to_string(rank)+"-";
        const auto write_vector = [&](const std::string &name, const auto& values)
        {
          std::vector<double> collected;
#ifdef CURRENT_API
          // Only owned stage entries are authoritative on the Krylov route.
          if constexpr (std::is_same_v<std::decay_t<decltype(values)>,GrowingFault::MidpointSystem::StageVector>)
            if (op.distributed)
              {
                collected.resize(values.size());
                for (const auto i : op.owned) collected[i]=values[i];
                Utilities::MPI::sum(collected,op.comm,collected);
              }
#endif
          if (rank!=0) return;
          std::ofstream out(file+name+".csv");
          out.precision(17);
          for (unsigned int i=0; i<values.size(); ++i) out<<i<<','<<(collected.empty()?values[i]:collected[i])<<'\n';
        };
        const auto write_matrix = [&](const std::string &name, const auto& J)
        {
          std::ofstream out(file+name+".csv");
          out.precision(17);
          for (const auto &[ij,v]:J) out<<ij.first<<','<<ij.second<<','<<v<<'\n';
        };
        {
          std::ofstream out(file+"geometry.csv");
          out.precision(17);
          for (const auto &[id,cell]:op.cells)
            for (unsigned int q=0; q<cell.points.size(); ++q)
              {
                const auto &pt=cell.points[q];
                const auto &h=mat.history().cells.at(id)[q];
                out<<id.to_string()<<','<<q<<','<<pt.position[0]<<','<<pt.position[1]<<','<<pt.area<<','<<pt.strip<<','<<pt.old_phase<<','<<h.stress[0][1]<<','<<h.signed_shear<<'\n';
              }
        }
        write_vector("lower",op.lower);
        write_vector("upper",op.upper);
        write_vector("mass",op.mass);
        auto x=op.initial;
        write_vector("initial",x);
        op.restore_continuity(x);
        write_vector("continuous",x);
        double merit0=0.;
        bool positive=true;
        const double tol=sim.get_parameters().nonlinear_tolerance;
        for (unsigned int it=0; it<14; ++it)
          {
            const std::string s="s"+Utilities::int_to_string(it,2)+"-";
            write_vector(s+"x",x);
            write_vector(s+"before-angle",op.angles);
            auto eval=op.assemble_stage(x,true,false);
            // Separate the native FE quadrature contraction from the DG fracture
            // stiffness product. For each we can force two roundings or just one.
            if (it==0)
              {
                std::vector<double> fma_rows(op.n), separate_rows(op.n);
                const auto &mx=mat.maxwell();
                for (const auto &[id,cell]:op.cells)
                  for (unsigned int q=0; q<cell.points.size(); ++q)
                    {
                      const auto &p=cell.points[q];
                      GrowingFault::Stress increment;
                      double pressure=0., div=0., phase=0.;
                      for (unsigned int j=0; j<cell.indices.size(); ++j)
                        {
                          const auto value=x[cell.indices[j]];
                          increment+=value*p.shapes[j].strain;
                          pressure+=value*p.shapes[j].pressure;
                          div+=value*p.shapes[j].div;
                          phase+=value*p.shapes[j].phase;
                        }
                      const auto res=mx.response(mat.history().cells.at(id)[q],increment,phase,op.h,mat.sections().shear(op.angles[p.strip]),eval.roots[p.strip].resistance);
                      for (unsigned int j=0; j<cell.indices.size(); ++j)
                        {
                          const auto &v=p.shapes[j];
                          const auto i=cell.indices[j];
                          const double local=res.stress*v.strain/op.G-pressure*v.div-v.pressure*div-v.phase*res.driving/op.Kf;
                          volatile double rounded_product=p.area*local;
                          separate_rows[i]+=rounded_product;
                          fma_rows[i]=std::fma(p.area,local,fma_rows[i]);
                        }
                    }
                for (unsigned int mode=0; mode<4; ++mode)
                  {
                    auto rows=(mode&2)?fma_rows:separate_rows;
                    for (const auto &[j,v]:op.fracture.mass)
                      rows[op.phase_begin+j]+=v;
                    for (const auto &[ij,v]:op.fracture.stiffness)
                      {
                        const auto a=op.phase_begin+ij.first,b=op.phase_begin+ij.second;
                        if (mode&1) rows[a]=std::fma(v,x[b],rows[a]);
                        else
                          {
                            volatile double rounded_product=v*x[b];
                            rows[a]+=rounded_product;
                          }
                      }
                    Utilities::MPI::sum(rows,op.comm,rows);
                    write_vector("FMA-"+std::to_string(mode),rows);
                  }
              }
            write_vector(s+"resid",eval.residual);
            write_matrix(s+"J",eval.jacobian);
            std::vector<double> roots;
            for (const auto &r:eval.roots)
              {
                roots.push_back(r.rate);
                roots.push_back(r.resistance);
                roots.push_back(r.slope);
              }
            write_vector(s+"roots",roots);
            if (eval.ledger.mechanical<=tol && eval.ledger.kkt<=1.e-7)
              {
                const bool turn=op.select_prospective_planes(x);
                write_vector(s+"after-angle",op.angles);
                if (turn) continue;
                return;
              }
            const double merit=std::max(eval.ledger.mechanical/tol,eval.ledger.kkt/1.e-7);
            if (it==0) merit0=merit;
            if (merit<=std::max(10.,.1*merit0)) positive=false;
            if (positive) op.use_phase_search_metric(eval);
            const auto d=op.solve_linearized_obstacle(eval,x);
            write_vector(s+"d",d);
#ifdef CURRENT_API
            for (const auto j : op.owned)
#else
            for (unsigned int j=0; j<x.size(); ++j)
#endif
              {
                x[j]+=d[j];
                if (j>=op.phase_begin) x[j]=std::clamp(x[j],op.lower[j],op.upper[j]);
              }
#ifdef CURRENT_API
            x.update_ghost_values();
#endif
          }
      }
      void initialize() override
      {
        if constexpr(dim==2)
          this->get_signals().pre_nonlinear_solver.connect([this](const SimulatorAccess<2> &s)
          {
            if (s.get_timestep_number()==1) capture_first_turn(s);
          });
      }
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(ComparePreturn,"preturn comparison","Small-mesh midpoint iteration trace")
}
