/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include "entry.h"
#include "../aspect-curved-quadrature/normal_sections.cc"
#include "../aspect-curved-quadrature/specimen.h"
#include <fstream>

namespace aspect::Entry
{
  namespace
  {
    using namespace NormalSections;

    std::vector<Panel> edges(const Grid &grid, const Graph &guide, unsigned int strike, unsigned int normal)
    {
      auto result=panels(grid,guide,true,strike,normal);
      for (auto &panel : result)
        if (guide.at((panel.left+panel.right)/2).slope==0)
          panel.normal_order=4;
      return result;
    }

    unsigned int check_prefix_rule(const Grid &grid, const Probe::Rule &full, unsigned int strike, unsigned int normal)
    {
      const double join=Probe::joins[2];
      const auto guide=Probe::graph(.08);
      auto prefix=guide;
      prefix.at=[&](double x)
      {
        AssertThrow(x<=join,ExcMessage("Read past prefix."));
        return guide.at(x);
      };
      Probe::Rule partial;
      const auto panels=edges(grid,guide,strike,normal);
      for (const auto &panel : panels)
        if (panel.right<=join)
          append(partial,grid,prefix,panel);
      const unsigned int n=partial.size();
      for (const auto &panel : panels)
        if (panel.left>=join)
          append(partial,grid,guide,panel);
      AssertThrow(n && n<full.size() && partial.size()==full.size(),ExcInternalError());
      for (unsigned int i=0; i<full.size(); ++i)
        Probe::require_same(partial[i],full[i]);
      partial.clear();
      const auto alternate=Probe::graph(.08,true);
      for (const auto &panel : edges(grid,alternate,strike,normal))
        append(partial,grid,alternate,panel);
      AssertThrow(partial.back().foot!=full.back().foot,ExcInternalError());
      for (unsigned int i=0; i<n; ++i)
        Probe::require_same(partial.at(i),full[i]);
      return n;
    }
  }

  Geometry::Geometry(const Grid &lines, double slope, unsigned int along, unsigned int across, bool test_prefix)
    : rule(lines,QGauss<1>(4),Probe::joins), alpha(slope), strike(along), normal(across)
  {
    const unsigned int nx=lines[0].size()-1;
    support.resize(nx*(lines[1].size()-1));
    Probe::Rule sections;
    if (alpha==0)
      sections=Probe::horizontal_rule(lines);
    else
      {
        const auto guide=Probe::graph(alpha);
        for (const auto &panel : edges(lines,guide,strike,normal))
          append(sections,lines,guide,panel);
        if (test_prefix && alpha>0)
          prefix=check_prefix_rule(lines,sections,strike,normal);
      }

    rule.cuts.clear();
    rule.samples.clear();
    rule.n_samples=0;
    for (const auto &s : sections)
      {
        const unsigned int k=rule.cuts.size();
        rule.cuts.push_back({s.foot,s.ws});
        first.push_back(rule.n_samples);
        tangent.push_back(s.tangent);
        cosine.push_back(s.tangent[0]*s.tangent[0]-s.tangent[1]*s.tangent[1]);
        for (const auto &span : s.spans)
          support[span.cell].push_back(k);
        for (const auto &q : s.samples)
          {
            // Every DG2 Bernstein coefficient has this same cell support.
            const auto N=GrowingFault::section_basis(q.unit);
            AssertThrow(*std::min_element(N.begin(),N.end())>0,ExcMessage("Non-interior quadrature point."));
            const auto cell=s.spans[q.span].cell;
            auto &samples=rule.samples[ {{lines[0][cell%nx],lines[1][cell/nx]}}];
            samples.push_back({k,q.span,rule.n_samples++,q.unit,q.wz*q.J});
            R.push_back(q.resistance_factor());
          }
      }
    first.push_back(rule.n_samples);
  }

  Indices Geometry::offsets(const std::vector<Stage::Station> &stations) const
  {
    Indices result {0};
    for (const auto &station : stations)
      result.push_back(result.back()+length(station.cut));
    return result;
  }

  std::vector<bool> Geometry::formed(const Stage::Values &damage) const
  {
    std::vector<bool> live(rule.cuts.size());
    for (unsigned int i=0; i<damage.size(); ++i)
      if (damage[i]>0)
        for (const auto k : support[i/9])
          live[k]=true;
    return live;
  }

  Indices Geometry::missing(const Indices &rows, const Stage::Values &damage) const
  {
    const auto live=formed(damage);
    std::set<unsigned int> fresh;
    for (const auto i : rows)
      for (const auto k : support.at(i/9))
        if (!live[k])
          fresh.insert(k);
    return {fresh.begin(),fresh.end()};
  }

  const Geometry &geometry(const Grid &lines)
  {
    static const Geometry map=[&]()
    {
      std::ifstream input("entry.rule");
      double alpha;
      unsigned int strike,normal;
      AssertThrow(input>>alpha>>strike>>normal,ExcMessage("Expected slope, strike and normal order."));
      return Geometry(lines,alpha,strike,normal);
    }();
    return map;
  }
}
