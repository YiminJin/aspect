// Prescribed increments only. No solve for equilibrium or step acceptance.
#pragma once
namespace inclined
{
  void differences(const Mesh &mesh, const BandOperator &op, double previous, double stage,
                   const Trial &base, unsigned int step, std::ostream &out, const bool upper_only)
  {
    const auto elastic=mesh.action(previous,stage,0,true);
    for (const double delta :
    {
      1.e-4,1.e-5,1.e-6,1.e-7
    })
    {
      const auto plus=op.evaluate(stage,delta), minus=op.evaluate(stage,-delta);
      const auto a=mesh.action(previous,stage,delta,false);
      const auto b=mesh.action(previous,stage,-delta,false);
      for (unsigned int group=0; group<(upper_only ? 4u : 3u); ++group)
        {
          double scale=0, error=0, frozen=0, missing=0;
          const unsigned int size=group==0 ? base.cuts.size() : elastic.size();
          for (unsigned int i=0; i<size; ++i)
            {
              // Group 3 cannot receive any local elastic contribution.
              if (group==3 && !mesh.lower_velocity[i])
                continue;
              double fd,action,dropped,zero;
              if (group==0)
                {
                  fd=(plus.cuts[i].f-minus.cuts[i].f)/(2*delta);
                  action=base.cuts[i].df;
                  dropped=base.cuts[i].frozen;
                  zero=0;
                }
              else
                {
                  const bool total=group==2;
                  fd=(plus.correction[i]-minus.correction[i]+(total ? a[i]-b[i] : 0))/(2*delta);
                  zero=total ? elastic[i] : 0.;
                  action=zero+base.tangent[i];
                  dropped=zero+base.omitted[i];
                }
              scale=std::max(scale,std::abs(fd));
              error=std::max(error,std::abs(action-fd));
              frozen=std::max(frozen,std::abs(dropped-fd));
              missing=std::max(missing,std::abs(zero-fd));
            }
          if (root())
            out << step << ' ' << group << ' ' << delta << ' ' << scale << ' ' << error << ' '
                << frozen << ' ' << missing << '\n';
        }
    }
  }

  unsigned int physical(const Case &test, const Mesh &mesh, const Rays &cuts,
                        const std::vector<Sample> &samples)
  {
    const bool imported=test.field=="import";
    BandOperator op(test,mesh,cuts,samples,imported ? Real(.125) : Real(.0025)/test.subdivisions);
    auto log=output(test,"steps"), forces=output(test,"cuts"), labels=output(test,"labels");
    auto rows=output(test,"rows"), fd=output(test,"fd");
    const Values path= imported ? Values {0,2} :
                       Values {0,.00145,.00199,.00212,.00222,.00226,.00221,.0011,-.0002,
                               -.0017,-.00212,-.00221,-.00216
                              };
    const auto tangent=mesh.action(0,0,0,true);
    unsigned int step=0;
    for (unsigned int block=1; block<path.size(); ++block)
      {
        const double stage=(path[block]-path[block-1])/(2*test.subdivisions);
        for (unsigned int j=0; j<test.subdivisions; ++j)
          {
            ++step;
            const double previous=path[block-1]+2*j*stage;
            op.gather_parent();
            const auto trial=op.evaluate(stage);
            const auto elastic=mesh.action(previous,stage,0,false);
            const bool save=j+1==test.subdivisions;
            if (save && test.differences && (block==4 || block==11))
              differences(mesh,op,previous,stage,trial,step,fd,test.differences==2);
            if (save && root())
              {
                mesh.write(rows,elastic);
                mesh.write(rows,trial.correction);
                mesh.write(rows,tangent);
                mesh.write(rows,trial.tangent);
              }
            op.publish(trial,stage,step,log,forces,labels,save);
          }
      }
    return op.extra_points;
  }
}
