/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault/cohesive_curve_history.h>
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <sstream>

namespace aspect::GrowingFault
{
  namespace
  {
    StationaryCuts::Grid grid_lines(const SimulatorAccess<2> &sim)
    {
      StationaryCuts::Grid local, lines;
      unsigned int invalid=0;
      for (const auto &cell : sim.get_triangulation().active_cell_iterators())
        if (cell->is_locally_owned())
          for (unsigned int d=0; d<2; ++d)
            {
              const double lo=cell->vertex(0)[d], hi=cell->vertex(3)[d];
              invalid |= !(hi>lo);
              for (const auto v : cell->vertex_indices())
                invalid |= cell->vertex(v)[d] != ((v>>d)&1 ? hi : lo);
              local[d].push_back(lo);
              local[d].push_back(hi);
            }
      const auto comm=sim.get_mpi_communicator();
      AssertThrow(!Utilities::MPI::max(invalid,comm),ExcMessage("Stationary cuts require affine Cartesian cells."));
      for (unsigned int d=0; d<2; ++d)
        {
          for (const auto &part : Utilities::MPI::all_gather(comm,local[d]))
            lines[d].insert(lines[d].end(),part.begin(),part.end());
          std::sort(lines[d].begin(),lines[d].end());
          lines[d].erase(std::unique(lines[d].begin(),lines[d].end()),lines[d].end());
        }
      AssertThrow((lines[0].size()-1)*(lines[1].size()-1)==sim.get_triangulation().n_global_active_cells(),
                  ExcMessage("Stationary cuts require a fixed Cartesian product mesh."));
      return lines;
    }

    // Validate the actual physical sampling rule before binding any
    // checkpoint data. No rank, DoF, or partition number enters this key.
    std::string layout_signature(const StationaryLayout &layout, const std::vector<double> &parameters)
    {
      std::ostringstream stream;
      aspect::oarchive archive(stream);
      const auto &band=layout.band;
      archive << parameters << layout.vertices << layout.lines[0] << layout.lines[1]
              << band.half_width << band.phase << band.initial_shear << band.loading_parameters;
      for (const auto &cut : layout.rule.cuts)
        archive << cut.position << cut.ds << band.initial_age(cut.position);
      for (const auto &[corner,samples] : layout.rule.samples)
        for (const auto &point : samples)
          archive << corner[0] << corner[1] << point.cut << point.segment << point.index << point.unit << point.dr;
      return stream.str();
    }
  }

  StationaryLayout::StationaryLayout(const SimulatorAccess<2>    &sim,
                                     const MaterialFaultTrace<2> &curve,
                                     const StationaryBand         &data,
                                     const CohesiveMaxwell        &law,
                                     StationaryState              &initial)
    : band(data),
      plane(PrescribedCohesiveCurve::plane(curve)),
      fraction(law.degradation(band.phase).fraction()),
      initial_strain(fraction *band.initial_shear/((1-fraction)*law.G)),
      lines(grid_lines(sim)),
      rule(curve.labels().front().position,curve.labels().back().position,band.half_width,lines)
  {
    AssertThrow(fraction>0 && fraction<1 && std::isfinite(law.G) && std::isfinite(double(initial_strain)) &&
                band.initial_age && band.body_force,
                ExcMessage("A stationary band needs finite positive stiffness, age and body force data."));
    for (const auto &label : curve.labels())
      vertices.push_back(label.position);
    check_geometry(curve,band);
    for (const auto &cut : rule.cuts)
      {
        const double age=band.initial_age(cut.position);
        AssertThrow(std::isfinite(age) && age>0,ExcMessage("A stationary cut requires positive initial age in seconds."));
        initial.stations.push_back({age});
      }
    unsigned int count=0;
    const auto &fe=sim.get_fe();
    const unsigned int n_fields=2*fe.base_element(sim.introspection().base_elements.velocities).n_dofs_per_cell()
                                +fe.base_element(sim.introspection().base_elements.pressure).n_dofs_per_cell();
    for (const auto &cell : sim.get_triangulation().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto id=cell->id();
          auto &state=initial.cells[id];
          state.fields.resize(n_fields);
          state.mean_stress=2*band.initial_shear*plane;
          auto &points=samples[id];
          const auto &corner=cell->vertex(0);
          const auto found=rule.samples.find({{corner[0],corner[1]}});
          if (found!=rule.samples.end())
            points=found->second;
          count+=points.size();
          double area=0;
          for (const auto &point : points)
            {
              area+=point.dr*rule.cuts[point.cut].ds;
              state.samples.push_back({band.initial_shear,initial_strain});
            }
          mean_phase[id]=band.phase*area/cell->measure();
        }
    AssertThrow(Utilities::MPI::sum(count,sim.get_mpi_communicator())==rule.n_samples,
                ExcMessage("Stationary sample ownership mismatch."));
    sim.get_pcout() << "   Stationary cohesive band: " << rule.cuts.size() << " cuts, "
                    << rule.n_samples << " native samples." << std::endl;
  }

  void StationaryLayout::check_geometry(const MaterialFaultTrace<2> &curve, const StationaryBand &current) const
  {
    AssertThrow(vertices.size()==curve.labels().size() && current.half_width==band.half_width &&
                current.phase==band.phase && current.initial_shear==band.initial_shear &&
                current.loading_parameters==band.loading_parameters,
                ExcMessage("Stationary band support and material data must stay fixed."));
    for (unsigned int j=0; j<vertices.size(); ++j)
      AssertThrow(vertices[j]==curve.labels()[j].position && curve.labels()[j].half_width==band.half_width,
                  ExcMessage("Stationary cuts require fixed material positions and the prescribed normal half width."));
  }

  std::vector<double> StationaryState::rates() const
  {
    std::vector<double> values;
    for (const auto &station : stations)
      values.push_back(double(station.rate));
    return values;
  }

  std::vector<double> StationaryState::ages() const
  {
    std::vector<double> values;
    for (const auto &station : stations)
      values.push_back(double(station.age));
    return values;
  }

  std::string StationaryLayout::save(const MPI_Comm comm, const std::vector<double> &parameters,
                                     const unsigned int step, const double time, const StationaryState &state,
                                     const Balance &balance) const
  {
    // All members of the two wide records are binary128. Preserve their
    // bytes across the same architecture, without a double archive cast.
    std::map<std::string,std::string> local, global;
    for (const auto &[id,cell] : state.cells)
      {
        std::ostringstream bytes;
        aspect::oarchive record(bytes);
        record << cell.fields << cell.mean_stress;
        if (!cell.samples.empty())
          record.save_binary(cell.samples.data(),cell.samples.size()*sizeof(StationaryState::Native));
        local.emplace(id.to_string(),bytes.str());
      }
    for (auto &part : Utilities::MPI::gather(comm,local))
      global.merge(part);
    if (Utilities::MPI::this_mpi_process(comm)!=0)
      return {};
    std::ostringstream bytes;
    aspect::oarchive archive(bytes);
    archive << layout_signature(*this,parameters) << step << time << balance << state.energy
            << state.endpoint_residual << state.local_error << state.inventory_error << state.rate_error
            << state.body_work << state.energy_error << global;
    archive.save_binary(&state.work,sizeof(state.work));
    archive.save_binary(state.stations.data(),state.stations.size()*sizeof(StationaryState::Station));
    return bytes.str();
  }

  void StationaryLayout::restore(const std::string &bytes, const std::vector<double> &parameters,
                                 unsigned int &step, double &time, StationaryState &state, Balance &balance) const
  {
    std::istringstream input(bytes);
    aspect::iarchive archive(input);
    std::string signature;
    archive >> signature;
    AssertThrow(signature==layout_signature(*this,parameters),
                ExcMessage("Stationary cut checkpoint layout, loading or physical parameters differ."));
    std::map<std::string,std::string> global;
    archive >> step >> time >> balance >> state.energy
            >> state.endpoint_residual >> state.local_error >> state.inventory_error >> state.rate_error
            >> state.body_work >> state.energy_error >> global;
    archive.load_binary(&state.work,sizeof(state.work));
    archive.load_binary(state.stations.data(),state.stations.size()*sizeof(StationaryState::Station));
    for (auto &[id,cell] : state.cells)
      {
        std::istringstream stream(global.at(id.to_string()));
        aspect::iarchive record(stream);
        const auto size=cell.fields.size();
        record >> cell.fields >> cell.mean_stress;
        AssertThrow(cell.fields.size()==size,ExcMessage("Stationary checkpoint has a different element."));
        if (!cell.samples.empty())
          record.load_binary(cell.samples.data(),cell.samples.size()*sizeof(StationaryState::Native));
      }
  }
}
