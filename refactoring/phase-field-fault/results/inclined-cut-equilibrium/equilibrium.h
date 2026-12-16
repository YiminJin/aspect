#pragma once
#include "grid.h"
#include <cstring>

namespace aspect::Inclined
{
  using inclined::initial_stress;
  using inclined::shear0;
  constexpr unsigned int stress=0,shear=1,signed_travel=2,absolute_travel=3;

  // Same-build checkpoint. Replicated arrays use invariant spatial indices.
  // Native quadruples contain Pa, engineering strain and two shear counters.
  struct State
  {
    double time=0,work=0,energy=0;
    Vec endpoint;
    Wide age,slip,travel,native;

    explicit State(const Grid &grid)
      : endpoint(size),age(grid.B.size()),slip(age.size()),travel(age.size()),native(4*grid.rule.size)
    {
      for (unsigned int k=0; k<age.size(); ++k)
        age[k]=1+.4*std::sin(10*numbers::PI*(grid.rule.s[k]+.375)/.75);
      for (unsigned int j=0; j<native.size(); j+=4)
        {
          native[j+stress]=initial_stress;
          native[j+shear]=shear0;
        }
    }

    std::string encode() const
    {
      std::string bytes;
      for (const double v:
      {
        time,work,energy
      })
      bytes.append(reinterpret_cast<const char *>(&v),sizeof(v));
      bytes.append(reinterpret_cast<const char *>(endpoint.begin()),size*sizeof(double));
      for (const auto *array:
      {
        &age,&slip,&travel,&native
      })
      bytes.append(reinterpret_cast<const char *>(array->data()),array->size()*sizeof(Real));
      return bytes;
    }

    void restore(const std::string &bytes)
    {
      AssertThrow(bytes.size()==encode().size(),ExcMessage("Incompatible inclined checkpoint."));
      const char *p=bytes.data();
      const auto read=[&](void *dest,std::size_t n)
      {
        std::memcpy(dest,p,n);
        p+=n;
      };
      for (auto *value:
           {
             &time,&work,&energy
           })
        read(value,sizeof(double));
      read(endpoint.begin(),size*sizeof(double));
      for (auto *array:
           {
             &age,&slip,&travel,&native
           })
        read(array->data(),array->size()*sizeof(Real));
      AssertThrow(encode()==bytes,ExcInternalError());
    }

    void write(const std::string &name) const
    {
      std::ofstream stream(name,std::ios::binary);
      stream << encode();
      AssertThrow(stream,ExcInternalError());
    }
  };

  struct Evaluation
  {
    Vec residual,correction;
    Wide increment,rate,force,mid_age,slope,frozen;

    explicit Evaluation(unsigned int cuts)
      : residual(size),correction(size),increment(cuts),rate(cuts),force(cuts),
        mid_age(cuts),slope(cuts),frozen(cuts)
    {}
  };

  struct Attempt
  {
    const Grid &grid;
    const State &parent;
    const double dt,h,end,load;
    const unsigned int number;
    Wide inventory;
    const unsigned int cuts;
    Vec z;
    Evaluation current;
    unsigned int corrections=0,backtracks=0,solves=0,evaluations=0;
    double linear_error=0;

    Attempt(const Grid &g,const State &p,double duration,double time,unsigned int attempt)
      : grid(g),parent(p),dt(duration),h(dt/2),end(time),load(beta(end-h)),number(attempt),
        inventory(g.B.size()),cuts(inventory.size()),z(size),current(cuts)
    {
      AssertThrow(dt>0 && std::abs(end-dt-parent.time)<1.e-16,ExcMessage("Wrong physical parent."));
      for (const auto &point:grid.points)
        {
          const Real *a=&parent.native[4*point.id];
          inventory[point.cut]+=point.dr*(F*(a[stress]/G+a[shear])-a[shear]);
        }
      grid.mpi.merge(inventory);
      for (unsigned int i=velocities; i<size; ++i)
        z[i]=parent.endpoint[i];
    }

    // Free momentum uses cumulative displacement and the single native
    // correction. Continuity tests z alone. The homogeneous wall and
    // balanced prestress contribute zero to all free rows.
    Evaluation evaluate(const Vec &field)
    {
      ++evaluations;
      Evaluation result(cuts);
      for (const auto &p:grid.points)
        result.increment[p.cut]+=p.dr*F*p.strain(field);
      grid.mpi.merge(result.increment);
      for (unsigned int k=0; k<cuts; ++k)
        {
          const Real c=grid.compliance[k];
          const auto a=inclined::station(inventory[k]+result.increment[k],c,h,parent.age[k],1);
          result.rate[k]=a.v;
          result.force[k]=a.f;
          result.mid_age[k]=a.age;
          // Unit increment variation supplies rho/(h+c rho).
          result.slope[k]=a.df;
          const Real partial=inclined::partials(a.v,a.age).speed;
          result.frozen[k]=partial/(h+c*partial);
          AssertThrow(finiteq(a.v) && finiteq(a.f) && finiteq(a.df) && a.age>0,ExcInternalError());
        }
      for (const auto &p:grid.points)
        {
          const auto *a=&parent.native[4*p.id];
          const Real slip=F*((a[stress]-result.force[p.cut])/G+a[shear]+p.strain(field))-a[shear];
          const Real scale=-Real(grid.rule.ds[p.cut])*p.dr*(a[shear]-shear0+slip);
          for (unsigned int j=0; j<18; ++j)
            result.correction[p.rows[j]]+=double(scale*p.gamma[j]);
        }
      grid.mpi.sum(result.correction);
      Vec total=field;
      for (unsigned int i=0; i<velocities; ++i)
        total[i]+=parent.endpoint[i];
      grid.intact.vmult(result.residual,total);
      result.residual.add(-load,grid.load);
      result.residual+=result.correction;
      Vec continuity(size);
      grid.intact.vmult(continuity,field);
      for (unsigned int i=velocities; i<size; ++i)
        result.residual[i]=continuity[i];
      AssertThrow(std::isfinite(result.residual.l2_norm()),ExcInternalError());
      return result;
    }

    unsigned int solve(double tolerance,unsigned int maximum)
    {
      Matrix J(grid.pattern);
      Vec direction(size),test(size);
      Evaluation trial(cuts);
      const auto error=[&](const Evaluation &e)
      {
        return FaultNewton::ConvergenceTest {{e.residual.l2_norm(),tolerance},{0.,1.e-7}};
      };
      FaultNewton::Callbacks callbacks;
      callbacks.evaluate_initial=[&](bool)
      {
        current=evaluate(z);
        return error(current);
      };
      callbacks.compute_direction=[&](unsigned int)
      {
        grid.jacobian(J,current.slope);
        if (!grid.mpi.rank)
          {
            SparseDirectUMFPACK direct;
            direct.initialize(J);
            direct.vmult(direction,current.residual);
            direction*=-1.;
          }
        grid.mpi.broadcast(direction);
        Vec defect(size);
        J.vmult(defect,direction);
        defect+=current.residual;
        ++solves;
        AssertThrow(defect.l2_norm()<=8.e-13,ExcMessage("Direct correction defect."));
        linear_error=std::max(linear_error,defect.l2_norm());
        if (!grid.mpi.rank)
          std::ofstream("newton.txt",std::ios::app) << std::setprecision(17)
                                                    << number << ' ' << solves << ' ' << current.residual.l2_norm() << ' '
                                                    << direction.l2_norm() << ' ' << defect.l2_norm() << '\n';
        return true;
      };
      callbacks.evaluate_trial=[&](double fraction)
      {
        test=z;
        test.add(fraction,direction);
        trial=evaluate(test);
        return error(trial);
      };
      callbacks.install_next_iterate=[&]()
      {
        z=test;
        current=trial;
      };
      // Only the mechanical direction exists for frozen phase.
      corrections=FaultNewton::iterate(maximum, {12,1,false},callbacks,backtracks);
      current=evaluate(z);
      AssertThrow(error(current).converged(),ExcInternalError());
      return corrections;
    }

    void audit_derivative();
    State recover(bool corrupt,double &ratio) const;
  };
}
