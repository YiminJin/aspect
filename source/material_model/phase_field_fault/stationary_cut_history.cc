/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault/cohesive_curve_history.h>
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/material_model/phase_field_fault/stationary_section.h>
#include <aspect/material_model/phase_field_fault/stationary_growth.h>
#include <deal.II/base/quadrature_lib.h>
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

    StationaryCuts section_cuts(const StationaryCuts::Grid &lines, const StationaryBand &band)
    {
      const auto &s=*band.section;
      const auto &y=lines[1];
      AssertThrow(s.cells.size()+1==y.size() && double(s.origin)==-band.half_width &&
                  2*band.half_width==y.back()-y.front(),
                  ExcMessage("The solved section must include the full normal interval."));
      for (unsigned int j=1; j<y.size(); ++j)
        AssertThrow(y[j]-y[j-1]==double(s.width),ExcMessage("Section and Cartesian normal cell edges differ."));

      std::vector<Point<1>> normal;
      std::vector<double> weights;
      for (const auto &point : s.rule)
        {
          normal.emplace_back(double((1+point.xi)/2));
          weights.push_back(double(point.dr/s.width));
        }
      return StationaryCuts(lines,Quadrature<1>(normal,weights));
    }
  }

  // Validate the actual physical sampling rule before binding any
  // checkpoint data. No rank, DoF, or partition number enters this key.
  std::string StationaryLayout::signature(const std::vector<double> &parameters) const
  {
    std::ostringstream stream;
    aspect::oarchive archive(stream);
    archive << parameters << vertices << lines[0] << lines[1]
            << band.half_width << band.phase << band.initial_shear << band.loading_parameters;
    if (band.seed)
      {
        // A ramp ending at the last target has exactly the original v1
        // meaning and archive. A hold also needs the corner location.
        const auto &seed=*band.seed;
        const bool hold=seed.ramp_end<seed.targets.back();
        archive << std::string(hold ? "stationary growth v2" : "stationary growth v1")
                << seed.panel_breaks << seed.targets << seed.loading_rate;
        if (hold)
          archive << seed.ramp_end;
      }
    if (band.section)
      archive << band.section->signature(parameters);
    for (const auto &cut : rule.cuts)
      archive << cut.position << cut.ds << (band.section ? double(band.section->age) : band.initial_age(cut.position));
    for (const auto &[corner,points] : rule.samples)
      for (const auto &point : points)
        archive << corner[0] << corner[1] << point.cut << point.segment << point.index << point.unit << point.dr;
    return stream.str();
  }

  StationaryLayout::StationaryLayout(const SimulatorAccess<2>                          &sim,
                                     const MaterialFaultTrace<2>                       &curve,
                                     const StationaryBand                               &data,
                                     const CohesiveMaxwell                              &law,
                                     const MaterialModel::Rheology::RateAndStateFriction &friction,
                                     const double                                        compression,
                                     StationaryState                                    &initial)
    : band(data),
      plane(PrescribedCohesiveCurve::plane(curve)),
      lines(grid_lines(sim)),
      rule(band.seed ? StationaryCuts(lines,QGauss<1>(4),band.seed->panel_breaks) :
           band.section ? section_cuts(lines,band) :
           StationaryCuts(curve.labels().front().position,curve.labels().back().position,band.half_width,lines))
  {
    for (const auto &label : curve.labels())
      vertices.push_back(label.position);
    check_geometry(curve,band);
    AssertThrow(band.body_force,ExcMessage("Stationary cuts require whole-domain body force data."));

    StationaryReference sharp{};
    StationaryState normal;
    if (band.seed)
      {
        // curve_at checks both guide contacts against the physical box.
        // A reconstructed grid endpoint can round differently.
        AssertThrow(2*band.half_width==lines[1].back()-lines[1].front(),
                    ExcMessage("Stationary growth requires full-depth sections."));
        AssertThrow(!band.section && band.phase==0 && band.initial_shear==0 && band.initial_age && band.seed->obstacle,
                    ExcMessage("Growth requires a seed obstacle, zero initial stress and section ages."));
        for (const auto &cut : rule.cuts)
          {
            const auto age=band.initial_age(cut.position);
            AssertThrow(age>0 && std::isfinite(age),ExcMessage("Section birth age must be finite and positive."));
          }
        initial.growth=std::make_shared<StationaryGrowth>();
        initial.growth->prepare(*this,sim.get_parameters().surface_energy_model,sim.get_parameters().phase_discontinuous_penalty,law);
      }
    else if (band.section)
      {
        const auto &s=*band.section;
        const auto &energy=sim.get_parameters().surface_energy_model;
        const double density=energy.fracture_energy/(energy.geometry.normalization()*energy.length_scale);
        AssertThrow(energy.geometry.name()=="AT1" && double(s.length_scale)==energy.length_scale &&
                    double(s.modulus)==law.G && std::abs(double(s.magnitude)/law.m-1)<1.e-14 &&
                    std::abs(double(s.density)/density-1)<1.e-14 &&
                    double(s.penalty)==9*sim.get_parameters().phase_discontinuous_penalty,
                    ExcMessage("The solved section and ASPECT phase calibration differ."));
        // The replicated one-dimensional obstacle and moment checks precede
        // binding any physical cells. Each cut inherits the same counters.
        normal=s.initialize(complete_index_set(s.cells.size()),friction,compression,1.e-10,5.e-10);
        initial.stations.assign(rule.cuts.size(),normal.stations.front());
      }
    else
      {
        const SectionNumber fraction=law.degradation(band.phase).fraction();
        const SectionNumber initial_strain=fraction*band.initial_shear/((1-fraction)*law.G);
        sharp={band.phase,fraction,band.initial_shear,initial_strain};
        AssertThrow(fraction>0 && fraction<1 && std::isfinite(law.G) && std::isfinite(double(initial_strain)) &&
                    band.initial_age,
                    ExcMessage("A stationary band needs finite positive stiffness, age and body force data."));
        if (friction.direct_effect<=friction.evolution_effect)
          {
            // Constant F on the complete sharp band. Its integrated upper
            // bound is c/(1-F), including trials outside the travel budget.
            const auto compliance=fraction*2.*band.half_width/law.G;
            AssertThrow(compliance*compression*friction.evolution_effect<(1.-fraction)*friction.slip_distance,
                        ExcMessage("Neutral or weakening stationary cuts require c * compression * b < (1-F) * Dc "
                                   "with c = F * full band width / shear modulus."));
          }
        for (const auto &cut : rule.cuts)
          {
            const double age=band.initial_age(cut.position);
            AssertThrow(std::isfinite(age) && age>0,ExcMessage("A stationary cut requires positive initial age in seconds."));
            initial.stations.push_back({age});
          }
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
          auto &points=samples[id];
          const auto &corner=cell->vertex(0);
          const auto found=rule.samples.find({{corner[0],corner[1]}});
          double area=0;
          SectionNumber phase_integral=0, stress_integral=0;
          if (found!=rule.samples.end())
            for (const auto &point : found->second)
              {
                const double weight=point.dr*rule.cuts[point.cut].ds;
                area+=weight;
                if (band.section)
                  {
                    const auto q=point.index%band.section->rule.size();
                    const auto reference=band.section->reference(point.segment,q);
                    points.push_back({point,reference});
                    state.samples.push_back(normal.cells.at(CellId(point.segment,{})).samples.at(q));
                    phase_integral+=weight*reference.phase;
                    stress_integral+=weight*reference.stress;
                  }
                else
                  {
                    points.push_back({point,sharp});
                    if (!band.seed)
                      state.samples.push_back({sharp.stress,sharp.shear});
                  }
              }
          count+=points.size();
          mean_phase[id]=band.section ? double(phase_integral/cell->measure()) : band.phase*area/cell->measure();
          const double shear=band.section ? double(stress_integral/cell->measure()) : band.initial_shear;
          state.mean_stress=2*shear*plane;
        }
    AssertThrow(Utilities::MPI::sum(count,sim.get_mpi_communicator())==rule.n_samples,
                ExcMessage("Stationary sample ownership mismatch."));
    sim.get_pcout() << "   Stationary cohesive band: " << rule.cuts.size() << " cuts, "
                    << rule.n_samples << " native samples." << std::endl;
  }

  unsigned int StationaryLayout::cell_number(const Point<2> &corner) const
  {
    const auto index=[&](unsigned int axis)
    {
      return std::lower_bound(lines[axis].begin(),lines[axis].end(),corner[axis])-lines[axis].begin();
    };
    return index(0)+(lines[0].size()-1)*index(1);
  }

  void StationaryLayout::check_geometry(const MaterialFaultTrace<2> &curve, const StationaryBand &current) const
  {
    AssertThrow(vertices.size()==curve.labels().size() && current.half_width==band.half_width &&
                current.phase==band.phase && current.initial_shear==band.initial_shear && current.section==band.section && current.seed==band.seed &&
                current.loading_parameters==band.loading_parameters,
                ExcMessage("Stationary band support and material data must stay fixed."));
    for (unsigned int j=0; j<vertices.size(); ++j)
      AssertThrow(vertices[j]==curve.labels()[j].position && curve.labels()[j].half_width==band.half_width,
                  ExcMessage("Stationary cuts require fixed material positions and the prescribed normal half width."));
  }

  SectionNumber StationaryReference::storage_change(const SectionNumber modulus, const SectionNumber current_shear) const
  {
    if (fraction==0)
      {
        AssertThrow(shear==0 && current_shear==0,ExcMessage("Intact rock cannot store recoverable slip."));
        return 0;
      }
    const auto inverse_H=(1-fraction)/fraction;
    return modulus*inverse_H*(current_shear-shear)*(current_shear+shear)/2;
  }

  SectionNumber StationaryReference::spring_increment(const SectionNumber modulus,
                                                     const SectionNumber effective_stress,
                                                     const SectionNumber old_shear) const
  {
    if (fraction==0)
      return 0;
    const auto inverse_H=(1-fraction)/fraction;
    return (effective_stress/modulus-inverse_H*old_shear)/inverse_H;
  }

  void StationaryMoments::add(const StationaryState::Native &old,
                              const SectionNumber            fraction,
                              const SectionNumber            modulus,
                              const SectionNumber            dr,
                              const SectionNumber            strain_increment)
  {
    compliance+=dr*fraction/modulus;
    inventory+=dr*old.inventory(fraction,modulus);
    strain+=dr*fraction*strain_increment;
  }

  StationaryState::Station
  StationaryState::Station::endpoint(const MaterialModel::Rheology::RateAndStateFriction &law,
                                     const MaterialModel::Rheology::CutResponse          &response,
                                     const SectionNumber                                 duration) const
  {
    const auto increment=duration*response.rate;
    return {cut_age(law,age,response.rate,duration),slip+increment,travel+(increment<0 ? -increment : increment),
            response.rate,response.traction,response.midpoint_age};
  }

  std::vector<double> StationaryState::rates() const
  {
    std::vector<double> values;
    if (growth)
      for (const auto &station : growth->midpoint.stations)
        values.push_back(double(station.rate));
    for (const auto &station : stations)
      values.push_back(double(station.rate));
    return values;
  }

  std::vector<double> StationaryState::ages() const
  {
    std::vector<double> values;
    if (growth)
      for (const auto &station : growth->endpoint.stations)
        values.push_back(double(station.age));
    for (const auto &station : stations)
      values.push_back(double(station.age));
    return values;
  }

  std::string StationaryState::save(const MPI_Comm     comm,
                                    const std::string &signature,
                                    const unsigned int step,
                                    const double       time,
                                    const Balance     &balance) const
  {
    if (growth)
      {
        std::ostringstream bytes;
        aspect::oarchive archive(bytes);
        archive << signature << step << time << balance << *growth;
        return bytes.str();
      }
    // All members of the two wide records are binary128. Preserve their
    // bytes across the same architecture, without a double archive cast.
    std::map<std::string,std::string> local, global;
    for (const auto &[id,cell] : cells)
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
    archive << signature << step << time << balance << energy
            << endpoint_residual << local_error << inventory_error << rate_error
            << body_work << energy_error << global;
    archive.save_binary(&work,sizeof(work));
    archive.save_binary(stations.data(),stations.size()*sizeof(StationaryState::Station));
    return bytes.str();
  }

  void StationaryState::restore(const std::string &bytes,
                                const std::string &expected_signature,
                                unsigned int      &step,
                                double            &time,
                                Balance           &balance)
  {
    std::istringstream input(bytes);
    aspect::iarchive archive(input);
    std::string signature;
    archive >> signature;
    AssertThrow(signature==expected_signature,
                ExcMessage("Stationary cut checkpoint layout, loading or physical parameters differ."));
    if (growth)
      {
        archive >> step >> time >> balance >> *growth;
        work=growth->friction+growth->radiation;
        return;
      }
    std::map<std::string,std::string> global;
    archive >> step >> time >> balance >> energy
            >> endpoint_residual >> local_error >> inventory_error >> rate_error
            >> body_work >> energy_error >> global;
    archive.load_binary(&work,sizeof(work));
    archive.load_binary(stations.data(),stations.size()*sizeof(StationaryState::Station));
    for (auto &[id,cell] : cells)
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
