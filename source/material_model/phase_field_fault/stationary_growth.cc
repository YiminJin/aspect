/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault/stationary_growth.h>
#include <aspect/phase_field/fracture_rows.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>

namespace aspect::GrowingFault
{
  namespace
  {
    using Values = SectionEquilibrium::Values;

    // Zero-load AT1 has no mechanical or section unknowns. Eliminate the
    // obstacle rows and refine the residual in the native precision.
    void relax_seed(const PhaseField::CartesianAT1 &surface, const Values &seed, SectionEquilibrium &state)
    {
      auto &d=state.phase;
      d=seed;
      for (unsigned int iteration=0; iteration<100; ++iteration)
        {
          state.reaction=surface.variation(d);
          std::vector<unsigned int> free;
          bool converged=true;
          for (unsigned int i=0; i<d.size(); ++i)
            {
              const auto r=state.reaction[i];
              if (surface.interior[i] && (d[i]>seed[i] || r < -surface.tolerance/4))
                {
                  free.push_back(i);
                  converged &= std::abs(r)<surface.tolerance/2;
                }
            }
          if (converged)
            return;

          for (;;)
            {
              Values fixed=seed;
              std::map<unsigned int,unsigned int> row;
              for (unsigned int i=0; i<free.size(); ++i)
                {
                  row[free[i]]=i;
                  fixed[free[i]]=d[free[i]];
                }
              const auto residual=surface.variation(fixed);
              DynamicSparsityPattern pattern(free.size());
              for (const auto &[i,a] : row)
                for (const auto &[j,k] : surface.stiffness[i])
                  if (row.count(j))
                    pattern.add(a,row.at(j));
              SparsityPattern sparsity;
              sparsity.copy_from(pattern);
              SparseMatrix<double> matrix(sparsity);
              dealii::Vector<double> change(free.size());
              for (const auto &[i,a] : row)
                {
                  change[a]=-residual[i];
                  for (const auto &[j,k] : surface.stiffness[i])
                    if (row.count(j))
                      matrix.set(a,row.at(j),k);
                }
              SparseDirectUMFPACK inverse;
              inverse.initialize(matrix);
              inverse.solve(change);
              for (const auto &[i,a] : row)
                fixed[i]+=change[a];
              const auto crossing=[&](unsigned int i)
              {
                return fixed[i]<seed[i];
              };
              const auto first=std::remove_if(free.begin(),free.end(),crossing);
              if (first==free.end())
                {
                  d=std::move(fixed);
                  break;
                }
              free.erase(first,free.end());
              AssertThrow(!free.empty(),ExcMessage("No feasible free seed rows."));
            }
        }
      AssertThrow(false,ExcMessage("The zero-load AT1 obstacle did not converge."));
    }
  }

  void StationaryGrowth::prepare(const StationaryLayout              &layout,
                                 const PhaseField::SurfaceEnergyModel &energy,
                                 const double                        penalty,
                                 const CohesiveMaxwell              &material)
  {
    const auto &data=*layout.band.seed;
    AssertThrow(data.loading_rate>0 && !data.targets.empty() && data.targets.front()>0 &&
                std::find(data.targets.begin(),data.targets.end(),data.ramp_end)!=data.targets.end() &&
                std::adjacent_find(data.targets.begin(),data.targets.end(),std::greater_equal<double>())==data.targets.end(),
                ExcMessage("Finite seed loading requires increasing targets in seconds."));
    PhaseField::CartesianAT1 surface(layout.lines,energy,penalty);
    const auto nx=surface.nx, ny=surface.ny;
    endpoint.mixed.resize(2*(2*nx+1)*(2*ny+1)+(nx+1)*(ny+1));
    SectionEquilibrium::Values obstacle(9*nx*ny);
    for (unsigned int i=0; i<obstacle.size(); ++i)
      {
        const auto coordinate=[&](unsigned int axis,unsigned int cell,unsigned int node)
        {
          const auto &x=layout.lines[axis];
          return x[cell]+.5*node*(x[cell+1]-x[cell]);
        };
        const Point<2> point(coordinate(0,i/9%nx,i%3),coordinate(1,i/9/nx,i/3%3));
        obstacle[i]=data.obstacle(point);
        AssertThrow(obstacle[i]>=0 && obstacle[i]<1 && (surface.interior[i] || obstacle[i]==0),
                    ExcMessage("The initial seed must be interior and strictly below unit damage."));
      }
    relax_seed(surface,obstacle,endpoint);
    std::vector<bool> live(nx,false);
    for (unsigned int i=0; i<obstacle.size(); ++i)
      {
        endpoint.lower.push_back(endpoint.phase[i]==obstacle[i]);
        if (endpoint.phase[i]>0)
          live[i/9%nx]=true;
      }
    for (unsigned int x=0; x<nx; ++x)
      if (live[x])
        for (const auto &point : layout.rule.samples.at(
        {
          {
            layout.lines[0][x],layout.lines[1][0]
            }
          }))
    if (point.index%4==0)
      {
        const double age=layout.band.initial_age(layout.rule.cuts[point.cut].position);
        AssertThrow(age>0,ExcMessage("Initial section age must be positive."));
        endpoint.stations.push_back({point.cut,0,age,0,0,0,0,0});
      }
    AssertThrow(!endpoint.stations.empty(),ExcMessage("Expected a nonempty finite seed."));
    endpoint.local.resize(4*ny*endpoint.stations.size());
    endpoint.variation=endpoint.local;
    std::vector<unsigned int> slot(layout.rule.cuts.size(),numbers::invalid_unsigned_int);
    for (unsigned int j=0; j<endpoint.stations.size(); ++j)
      slot[endpoint.stations[j].cut]=j;
    for (const auto &[corner,samples] : layout.rule.samples)
      {
        const unsigned int first=9*layout.cell_number(Point<2>(corner[0],corner[1]));
        for (const auto &q : samples)
          if (slot[q.cut]!=numbers::invalid_unsigned_int)
            {
              long double d=0;
              const auto basis=section_basis(q.unit);
              for (unsigned int i=0; i<9; ++i)
                d+=basis[i]*endpoint.phase[first+i];
              endpoint.stations[slot[q.cut]].compliance+=q.dr*CohesiveCompliance(d,material.m).F/material.G;
            }
      }
    midpoint=endpoint;
  }

  void StationaryGrowth::validate(const StationaryLayout &layout, const double time) const
  {
    const auto nx=layout.lines[0].size()-1, ny=layout.lines[1].size()-1;
    const auto &targets=layout.band.seed->targets;
    AssertThrow(endpoint.time==time && target<=targets.size() && (target==0 || targets[target-1]<=time) &&
                (target==targets.size() || targets[target]>time) && midpoint.stations.size()==endpoint.stations.size(),
                ExcMessage("Invalid stationary growth clock or station count."));
    AssertThrow(midpoint.time>=0 && midpoint.time<=time &&
                midpoint.shear==layout.band.seed->shear(midpoint.time) &&
                endpoint.shear==layout.band.seed->shear(time),
                ExcMessage("Invalid stationary growth stage time or shear load."));
    for (const auto *stage :
    {
      &midpoint,&endpoint
    })
    {
      AssertThrow(stage->mixed.size()==2*(2*nx+1)*(2*ny+1)+(nx+1)*(ny+1) && stage->phase.size()==9*nx*ny &&
                  stage->lower.size()==stage->phase.size() && stage->reaction.size()==stage->phase.size() &&
                  stage->local.size()==4*ny*stage->stations.size() && stage->variation.size()==stage->local.size(),
                  ExcMessage("Invalid stationary growth field dimensions."));
      // A split column still has a single permission. All its panel
      // points must be present together once damage has been accepted.
      std::vector<bool> formed(nx,false);
      for (unsigned int i=0; i<stage->phase.size(); ++i)
        {
          AssertThrow(stage->phase[i]>=0 && stage->phase[i]<1 && stage->lower[i]<=1,
                      ExcMessage("Invalid stationary phase or lower mask."));
          if (stage->phase[i]>0)
            formed[i/9%nx]=true;
        }
      unsigned int count=0;
      for (unsigned int x=0; x<nx; ++x)
        if (formed[x])
          for (const auto &q : layout.rule.samples.at(
          {
            {
              layout.lines[0][x],layout.lines[1][0]
              }
            }))
      if (q.index%4==0)
        {
          AssertThrow(count<stage->stations.size() && stage->stations[count].cut==q.cut,
                      ExcMessage("Missing stationary growth material station."));
          ++count;
        }
      AssertThrow(count==stage->stations.size(),ExcMessage("Unexpected intact material station."));
      for (unsigned int j=0; j<stage->stations.size(); ++j)
        {
          const auto &s=stage->stations[j];
          AssertThrow(s.cut<layout.rule.cuts.size() && s.cut==endpoint.stations[j].cut &&
                      s.birth==endpoint.stations[j].birth && s.birth>=0 && s.birth<=stage->time &&
                      s.age>0 && s.compliance>0,
                      ExcMessage("Invalid stationary growth material identity or age."));
        }
    }
    for (unsigned int i=0; i<endpoint.phase.size(); ++i)
      AssertThrow(midpoint.phase[i]<=endpoint.phase[i] &&
                  (time==0 || endpoint.lower[i]==(endpoint.phase[i]==midpoint.phase[i])),
                  ExcMessage("Invalid endpoint obstacle or mask."));
    std::set<unsigned int> columns;
    for (const auto i : ties)
      {
        AssertThrow(i<endpoint.phase.size() && endpoint.phase[i]==0,
                    ExcMessage("Invalid stationary entry row."));
        columns.insert(i/9%nx);
      }
    AssertThrow(std::equal(columns.begin(),columns.end(),pending.begin(),pending.end()),
                ExcMessage("Incomplete stationary entry permissions."));
  }
}
