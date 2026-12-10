"""Replace all incoming midpoint histories together, retaining the actual receiver and line measures."""
from pathlib import Path
import argparse
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[3]/'benchmarks/growing_fault/nodal_friction'))
from check import shards, records, write
from check_finite_slip import frame, reference, rigid_trial, knot_test, mesh_dimensions
from finite_slip import moments
from signed_reference import integrate
from run import H, G, B, M


def diagnose(case,dest):
    t=shards(case/'output','trial-*.csv',['cell','q'])
    x,y,w=t['x'],t['y'],t['area']
    _,_,N=frame(x,y,.03)
    _,v=moments(12)
    f,_=integrate(v)
    phi,r,parent,a=reference(x,y,.03,f)
    actual=.5*(t['parent_tau']+t['returned_tau'])
    replaced=rigid_trial(phi,parent,a,w,N,True)
    restored=B*parent-G*B*H*replaced
    order=np.lexsort((y,x))
    bad=order[np.abs(actual[order]-2500)>600.]
    k=records(case/'output/knot-momentum.csv')[0]
    ix,grad=knot_test(k,t,.03,mesh_dimensions(case))
    vrat=np.linalg.solve(M,N.T@(w*replaced))
    fr,work=integrate(vrat,8,4)
    native=2*H*(w@((N@fr)*replaced))
    assert abs(native-work[0])<1e-10
    rows=[]
    locations = [('first over 600 Pa in spatial order',bad[0])] if bad.size else []
    locations.append(('largest midpoint error',np.argmax(abs(actual-2500))))
    for label,i in locations:
        rows.append(dict(location=label,cell=t['cell'][i],q=t['q'][i],x_m=x[i],y_m=y[i],
                         arriving_phase=t['phi'][i],exact_phase=phi[i],arriving_tau_Pa=t['parent_tau'][i],exact_tau_Pa=parent[i],
                         arriving_strain=t['parent_a'][i],exact_strain=a[i],stage_Pa=actual[i],stage_with_exact_inputs_Pa=restored[i]))
    write(dest/(case.name+'-receivers.csv'),rows)
    summary=dict(replaced_max_stress_error_Pa=max(abs(restored-2500)),native_work_J_m=native,
                 line_work_J_m=work[0],max_node_speed_error_m_s=max(abs(vrat-v)),
                 max_projected_force_error_Pa=max(abs(fr-f)),knot_slip_Pa_m=G*B*H*(grad@replaced[ix]),
                 knot_maxwell_Pa_m=-B*(grad@parent[ix]))
    summary.update(knot_cell=k['cell'],row=k['row'],knot_total_Pa_m=summary['knot_slip_Pa_m']+summary['knot_maxwell_Pa_m'])
    write(dest/(case.name+'-substitution.csv'),[summary])
    print(case.name,rows[0],summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',type=Path)
    p.add_argument('dest',type=Path)
    args=p.parse_args()
    diagnose(args.case,args.dest)
