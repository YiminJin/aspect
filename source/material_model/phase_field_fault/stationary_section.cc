/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault/stationary_section.h>
#include <sstream>

namespace aspect::GrowingFault
{
  namespace
  {
    std::array<SectionNumber,3> bernstein_values(const SectionNumber xi)
    {
      const auto x=(1+xi)/2;
      return {{(1-x)*(1-x),2*x*(1-x),x*x}};
    }

    SectionNumber absolute_value(const SectionNumber value)
    {
      return value<0 ? -value : value;
    }
  }

  StationaryReference StationarySection::reference(const unsigned int cell, const unsigned int q) const
  {
    const auto &data=cells.at(cell);
    const auto &native=data.samples.at(q);
    const auto basis=bernstein_values(rule.at(q).xi);
    SectionNumber phase=0;
    for (unsigned int j=0; j<3; ++j)
      phase+=basis[j]*data.phase[j];

    // Evaluate the cohesive excess compliance before any narrowing to
    // ASPECT's double diagnostic fields. Complete failure is excluded.
    const auto H=magnitude*phase*(1+phase)/((1-phase)*(1-phase));
    return {phase,H/(1+H),native.stress,native.shear};
  }

  std::vector<SectionNumber>
  StationarySection::phase_rows(const std::vector<SectionNumber> &effective_stress) const
  {
    AssertThrow(effective_stress.size()==cells.size()*rule.size(),ExcMessage("Incomplete section stress."));
    const auto gradient_scale=2*density*length_scale*length_scale/width;
    std::vector<SectionNumber> rows(3*cells.size());
    for (unsigned int i=0; i<cells.size(); ++i)
      {
        const auto &phase=cells[i].phase;
        const auto mean=(phase[0]+phase[1]+phase[2])/3;
        // Exact Bernstein gradient stiffness on this cell.
        for (unsigned int j=0; j<3; ++j)
          rows[3*i+j]=density*width/3+2*gradient_scale*(phase[j]-mean);

        for (unsigned int q=0; q<rule.size(); ++q)
          {
            const auto basis=bernstein_values(rule[q].xi);
            const auto phi=reference(i,q).phase;
            const auto stress=effective_stress[i*rule.size()+q];
            const auto slope=magnitude*(1+3*phi)/((1-phi)*(1-phi)*(1-phi));
            const auto drive=slope*stress*stress/(2*modulus);
            for (unsigned int j=0; j<3; ++j)
              rows[3*i+j]-=rule[q].dr*basis[j]*drive;
          }

        if (i>0)
          {
            // Left minus right jump. Both test-gradient terms contribute,
            // including at the center where the traces happen to agree.
            const auto &left=cells[i-1].phase;
            const auto jump=left[2]-phase[0];
            const auto flux=(left[2]-left[1])+(phase[1]-phase[0]);
            const auto common=gradient_scale*((penalty-1)*jump-flux);
            rows[3*i-1]+=common;
            rows[3*i]-=common;
            rows[3*i-2]+=gradient_scale*jump;
            rows[3*i+1]-=gradient_scale*jump;
          }
      }
    return rows;
  }

  StationaryState
  StationarySection::initialize(const IndexSet                                     &owned,
                                const MaterialModel::Rheology::RateAndStateFriction &law,
                                const SectionNumber                                 compression,
                                const SectionNumber                                 row_tolerance,
                                const SectionNumber                                 projected_tolerance) const
  {
#ifndef ASPECT_WITH_QUADMATH
    AssertThrow(false,ExcMessage("Stationary cuts require binary128 support."));
#endif
    AssertThrow(!cells.empty() && owned.size()==cells.size() && rule.size()>=2 &&
                width>0 && modulus>0 && magnitude>0 && length_scale>0 && density>0 && penalty>0 &&
                age>0 && compression>0 && travel>=absolute_value(slip) &&
                std::isfinite(double(origin)) && std::isfinite(double(age)) && std::isfinite(double(travel)),
                ExcMessage("Invalid stationary section geometry, material or history."));
    AssertThrow(cells.front().phase.front()==0 && cells.back().phase.back()==0,
                ExcMessage("The exterior section traces must be intact."));

    // The affine derivative projection assumes exact moments through
    // degree two. The supplied Gauss coordinates may themselves be double.
    SectionNumber mass=0, first=0, second=0;
    for (const auto &point : rule)
      {
        AssertThrow(absolute_value(point.xi)<1 && point.dr>0,ExcMessage("Invalid normal quadrature point."));
        mass+=point.dr;
        first+=point.dr*point.xi;
        second+=point.dr*point.xi*point.xi;
      }
    AssertThrow(absolute_value(mass/width-1)<1.e-13 && absolute_value(first/width)<1.e-13 &&
                absolute_value(3*second/width-1)<1.e-13,ExcMessage("Normal rule must integrate quadratic moments."));

    std::vector<SectionNumber> stresses;
    SectionNumber integrated_slip=0, upper_compliance=0;
    for (unsigned int i=0; i<cells.size(); ++i)
      {
        const auto &cell=cells[i];
        AssertThrow(cell.samples.size()==rule.size(),ExcMessage("Section sample count differs from the rule."));
        for (unsigned int j=0; j<3; ++j)
          AssertThrow(0<=cell.previous[j] && cell.previous[j]<=cell.phase[j] && cell.phase[j]<1,
                      ExcMessage("Section phase violates the incoming obstacle."));

        SectionNumber mean_stress=0, stress_moment=0, mean_strain=0, slope=0;
        for (unsigned int q=0; q<rule.size(); ++q)
          {
            const auto &native=cell.samples[q];
            const auto point=reference(i,q);
            const auto F=point.fraction;
            AssertThrow(F>=0 && F<1,ExcMessage("Invalid native stationary fraction."));
            const auto H=F/(1-F);
            const auto weight=rule[q].dr/width;
            const auto strain=native.stress/modulus+native.shear;
            AssertThrow((F!=0 || native.shear==0) && absolute_value(native.shear-H*native.stress/modulus)<1.e-15 &&
                        absolute_value(native.inventory(F,modulus))<1.e-15 &&
                        native.signed_shear==native.shear && native.absolute_shear>=0 &&
                        native.absolute_shear+1.e-15>=absolute_value(native.signed_shear) &&
                        std::isfinite(double(native.absolute_shear)),
                        ExcMessage("Inconsistent zero-resistance native section history."));
            stresses.push_back(native.stress);
            integrated_slip+=rule[q].dr*native.shear;
            upper_compliance+=rule[q].dr*H/modulus;
            mean_stress+=weight*native.stress;
            stress_moment+=weight*rule[q].xi*native.stress;
            mean_strain+=weight*strain;
            slope+=3*weight*rule[q].xi*strain;
          }
        AssertThrow(absolute_value(mean_stress-reaction)<1.e-5 && absolute_value(stress_moment)<1.e-5,
                    ExcMessage("The solved section violates Q2 momentum."));
        for (unsigned int q=0; q<rule.size(); ++q)
          {
            const auto &native=cell.samples[q];
            const auto strain=native.stress/modulus+native.shear;
            AssertThrow(absolute_value(strain-mean_strain-slope*rule[q].xi)<1.e-13,
                        ExcMessage("The absolute section strain is not affine in a Q2 cell."));
          }
      }
    AssertThrow(absolute_value(integrated_slip-slip)<1.e-16,ExcMessage("Inconsistent recoverable section slip."));
    AssertThrow(upper_compliance>0 && (law.direct_effect>law.evolution_effect ||
                                     upper_compliance*compression*law.evolution_effect<law.slip_distance),
                ExcMessage("The stationary section fails the integrated compliance bound."));

    // Test the unfrozen rows first. A free row also has to pass as a lower
    // row at the new phase. Raising the lower bound to the current phase
    // can only decrease the projected defect. The two wall rows are prescribed.
    const auto rows=phase_rows(stresses);
    for (unsigned int row=1; row+1<rows.size(); ++row)
      {
        const auto &cell=cells[row/3];
        const auto lower=cell.previous[row%3], phase=cell.phase[row%3];
        const auto projected=std::clamp(phase-3*rows[row]/(density*width),lower,SectionNumber(1));
        AssertThrow(rows[row]>-row_tolerance && (phase==lower || rows[row]<row_tolerance) &&
                    absolute_value(phase-projected)<projected_tolerance,
                    ExcMessage("Unbalanced stationary section phase row "+std::to_string(row)+"."));
      }

    StationaryState state;
    state.stations.push_back({age,slip,travel});
    for (const auto i : owned)
      {
        auto &cell=state.cells[CellId(i,{})];
        cell.fields.resize(3); // Q2 displacement increments relative to the incoming wall offset.
        cell.samples=cells[i].samples;
        cell.mean_stress[0][1]=double(reaction);
      }
    return state;
  }

  std::string StationarySection::signature(const std::vector<double> &parameters) const
  {
    std::ostringstream stream;
    aspect::oarchive archive(stream);
    archive << parameters << cells.size() << rule.size();
    // Store the immutable reference once in the identity. Avoid any
    // double conversion of either trace, the obstacle or the normal rule.
    const SectionNumber data[]={origin,width,modulus,magnitude,length_scale,density,penalty,slip,reaction,travel,age};
    archive.save_binary(data,sizeof(data));
    for (const auto &point : rule)
      {
        archive.save_binary(&point.xi,sizeof(point.xi));
        archive.save_binary(&point.dr,sizeof(point.dr));
      }
    for (const auto &cell : cells)
      {
        archive.save_binary(cell.previous.data(),3*sizeof(SectionNumber));
        archive.save_binary(cell.phase.data(),3*sizeof(SectionNumber));
        archive.save_binary(cell.samples.data(),cell.samples.size()*sizeof(StationaryState::Native));
      }
    return stream.str();
  }
}
