#pragma once
#include "equilibrium.h"

namespace aspect::Inclined
{
  // Reconstruct endpoint equilibrium using the positive line force column.
  // This check uses neither the midpoint native scatter nor its tangent.
  State Attempt::recover(bool corrupt,double &ratio) const
  {
    State next=parent;
    next.time=end;
    for (unsigned int i=0; i<size; ++i)
      next.endpoint[i]=i<velocities ? parent.endpoint[i]+2*z[i] : 2*z[i]-parent.endpoint[i];

    Vec endpoint_error(size);
    grid.local.vmult(endpoint_error,next.endpoint);
    endpoint_error.add(-beta(end),grid.load);
    Wide reaction(cuts);
    Real work=0,rounded_weights=0;
    ratio=0;
    unsigned int energetic=0;
    double peak=0;
    for (unsigned int k=0; k<cuts; ++k)
      {
        const Real v=current.rate[k],f=current.force[k];
        const double ds=grid.rule.ds[k];
        reaction[k]=2*f-inventory[k]/grid.compliance[k];
        for (const auto &[i,a]:grid.B[k])
          endpoint_error[i]+=double(a*ds*reaction[k]/G);
        const Real term=Real(dt)*ds*v*f;
        // Diagnostic only. A double product first loses precision on
        // non-dyadic retries, even when the accumulator is binary128.
        rounded_weights+=(dt*ds)*v*f;
        work+=term;
        if (double(term)>peak)
          {
            energetic=k;
            peak=double(term);
          }
        next.age[k]=inclined::advance(parent.age[k],v,dt).age;
        next.slip[k]+=dt*v;
        next.travel[k]+=dt*fabsq(v);
        AssertThrow(finiteq(next.age[k]) && next.age[k]>0 && finiteq(reaction[k]) &&
                    finiteq(next.slip[k]) && finiteq(next.travel[k]),ExcInternalError());
        ratio=std::max(ratio,dt*1.e6*std::abs(double(v)));
      }

    // Omit exactly one segment from the area sum in the negative control.
    unsigned int first=grid.rule.size;
    for (const auto &cell:grid.rule.cells)
      for (const auto &p:cell)
        if (p.ray==energetic)
          first=std::min(first,p.id);

    Wide sums(2),rate(cuts),d_end(cuts);
    double local_error=0;
    std::fill(next.native.begin(),next.native.end(),0);
    for (const auto &p:grid.points)
      {
        const auto *a=&parent.native[4*p.id];
        auto *b=&next.native[4*p.id];
        const unsigned int k=p.cut;
        const Real gamma=p.strain(z),f=current.force[k];
        const Real q=(F*((a[stress]-f)/G+a[shear]+gamma)-a[shear])/h;
        b[stress]=a[stress]+2*G*(gamma-h*q);
        b[shear]=a[shear]+dt*q;
        b[signed_travel]=a[signed_travel]+dt*q;
        b[absolute_travel]=a[absolute_travel]+dt*fabsq(q);
        const Real inverse_H=(1-F)/F;
        const Real check=((a[stress]+b[stress])/(2*G)-f/G-inverse_H*a[shear])/(h*inverse_H);
        AssertThrow(finiteq(check) && finiteq(q) && finiteq(b[absolute_travel]) &&
                    finiteq(b[signed_travel]) && finiteq(b[shear]),ExcMessage("Nonfinite native return."));
        local_error=std::max(local_error,double(fabsq(check-q)));
        rate[k]+=p.dr*q;
        d_end[k]+=p.dr*(F*(b[stress]/G+b[shear])-b[shear]);
        const Real area=Real(grid.rule.ds[k])*p.dr;
        if (!corrupt || p.id<first || p.id>=first+4)
          sums[0]+=area*dt*q*f;

        // Replace intact shear energy by the two native squares. Initial
        // prestress does zero global work on the homogeneous walls.
        const Real strain=p.strain(next.endpoint);
        const Real intact=initial_stress+G*strain;
        sums[1]+=area*((b[stress]-intact)*(b[stress]+intact)/(2*G)
                       +G*inverse_H*(b[shear]-shear0)*(b[shear]+shear0)/2);
      }
    grid.mpi.merge(next.native);
    grid.mpi.merge(sums);
    grid.mpi.merge(rate);
    grid.mpi.merge(d_end);
    grid.mpi.measure(sizeof(double),[&]()
    {
      AssertThrowMPI(MPI_Allreduce(MPI_IN_PLACE,&local_error,1,MPI_DOUBLE,MPI_MAX,grid.mpi.comm));
    });

    Real inventory_error=0,rate_error=0;
    for (unsigned int k=0; k<cuts; ++k)
      {
        const Real increment=2*(current.increment[k]-h*current.rate[k]);
        inventory_error=fmaxq(inventory_error,fabsq(d_end[k]-inventory[k]-increment));
        inventory_error=fmaxq(inventory_error,fabsq(d_end[k]-grid.compliance[k]*reaction[k]));
        rate_error=fmaxq(rate_error,fabsq(rate[k]-current.rate[k]));
      }
    next.work+=double(work);
    Vec displacement=next.endpoint;
    for (unsigned int i=velocities; i<size; ++i)
      displacement[i]=0.;
    next.energy=.5*G*grid.intact.matrix_scalar_product(displacement,displacement)+double(sums[1]);
    const double external=2*G*load*(grid.load*z);
    const double energy_error=external-(next.energy-parent.energy)-double(work);
    const double gate=1.e-11*std::max(1.e-12,std::abs(double(work)));
    if (!grid.mpi.rank)
      {
        std::ofstream out("balance.txt",std::ios::app);
        out << std::setprecision(17) << number << ' ' << parent.time << ' ' << end << ' ' << dt << ' '
            << load << ' ' << beta(end) << ' ' << ratio << ' ' << current.residual.l2_norm() << ' '
            << endpoint_error.l2_norm() << ' ' << corrections << ' ' << solves << ' ' << backtracks
            << ' ' << evaluations << ' ' << linear_error << ' ' << double(work) << ' ' << double(sums[0])
            << ' ' << double(sums[0]-work) << ' ' << gate << ' ' << external << ' ' << parent.energy
            << ' ' << next.energy << ' ' << next.work << ' ' << energy_error << ' ' << local_error
            << ' ' << double(rate_error) << ' ' << double(inventory_error) << ' ' << grid.mpi.calls
            << ' ' << grid.mpi.bytes << ' ' << grid.mpi.seconds << ' ' << double(sums[0]-rounded_weights) << '\n';
      }
    AssertThrow(std::isfinite(next.work) && finiteq(sums[0]) && work>=0 &&
                std::abs(double(sums[0])-double(work))<=gate,ExcMessage("Signed area and line work differ."));
    AssertThrow(local_error<1.e-14 && rate_error<1.e-14 && inventory_error<1.e-18,
                ExcMessage("Native shear or section inventory imbalance."));
    AssertThrow(endpoint_error.l2_norm()<2.e-12,ExcMessage("Endpoint equilibrium failed."));
    AssertThrow(std::isfinite(energy_error) && std::abs(energy_error)<1.e-5,ExcMessage("Energy imbalance."));
    if (!grid.mpi.rank)
      {
        const auto id=std::to_string(number);
        parent.write("parent-"+id);
        next.write("candidate-"+id);
        std::ofstream out("fields-"+id,std::ios::binary);
        for (const Vec *v:std::array<const Vec *,4> {{&z,&current.correction,&current.residual,&endpoint_error}})
        out.write(reinterpret_cast<const char *>(v->begin()),v->size()*sizeof(double));
        for (const Wide *v:std::array<const Wide *,9> {{
            &current.rate,&current.force,&current.mid_age,&inventory,
            &grid.compliance,&current.increment,&d_end,&reaction,&current.slope
          }
        })
        for (const Real a:*v)
          {
            const double value=double(a);
            out.write(reinterpret_cast<const char *>(&value),sizeof(value));
          }
        AssertThrow(out,ExcInternalError());
      }
    return next;
  }
}
