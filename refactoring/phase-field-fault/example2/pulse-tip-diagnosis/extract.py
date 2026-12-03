"""Recover the accepted right-branch pulse and qualify the private returned-stage terms."""
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from replay import HERE, ROOT, WORK, PROD, STAGE, BASE
sys.path.insert(0,str(ROOT/'benchmarks/granite_fault_growth/amr'))
from granite_history import compact, Case
from trajectory import bernstein

OUT=PROD/'output'
OBS=HERE.parent/'warm-release/completion/observations-complete.csv'
G=26666666667.
m=.4429065744
WIDTH=.03125
q,w=np.polynomial.legendre.leggauss(6)
q,w=(q+1)/2,w/2

def read(path):
    with path.open() as f: return list(csv.DictReader(f))

def save(name,rows):
    with (HERE/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def shards(folder,name,step,ranks):
    return [r for rank in range(ranks) for r in read(folder/f'{name}-{step}-r{rank}.csv')]

def patches(cells):
    return {tuple(lo)+tuple(size):p for lo,size,p in cells}

def width_weight(cells,k):
    a,b=WIDTH*k,WIDTH*(k+1)
    total=0.
    for lo,size,patch in cells:
        x=max(a,lo[0]); span=min(b,lo[0]+size[0])-x
        if span<=0: continue
        phi=bernstein(q)@patch@bernstein((x+span*q-lo[0])/size[0]).T
        phi=np.clip(phi,0,1)
        numerator=m*phi*(1+phi)
        total+=w@(numerator/(numerator+(1-phi)**2))@w*span*size[1]/WIDTH
    return total

def archive(step):
    if step<=12: return BASE/'output',2
    return OUT,2 if step==2583 else 4

def frame(step):
    folder,ranks=archive(step)
    return compact(folder,step,ranks)

def compare(folder,step):
    t,s,c=frame(step)
    tr,sr,cr=compact(folder,step,4)
    assert abs(t-tr)<=1e-15,(step,tr-t)
    for key in ('section','formed','xi'):
        np.testing.assert_array_equal(s[key],sr[key])
    err={}
    for key in ('V','slip','age_s','beta'):
        np.testing.assert_allclose(sr[key],s[key],atol=1e-11 if key!='beta' else 1e-7,rtol=1e-7)
        err[key]=np.max(np.abs(sr[key]-s[key]))
    ca,cb=patches(c),patches(cr)
    phase_err=0.
    for key in ca.keys()|cb.keys():
        a,b=ca.get(key,0.),cb.get(key,0.)
        diff=np.abs(a-b)
        assert np.all(diff<=1e-9+1e-7*np.abs(a)),step
        phase_err=max(phase_err,np.max(diff))
    return dict(step=step,clock_s=abs(t-tr),phase=phase_err,**err)

def tip_record(folder,s):
    allrows=shards(folder,'tip-full',s,4)
    eligible=[r for r in allrows if int(r['eligible']) and float(r['upper'])>float(r['lower'])]
    assert len(eligible)==len({(r['cell'],r['local']) for r in eligible})==198
    assert all(float(r['lower'])==float(r['phase'])==0 and int(r['formed'])==0 for r in eligible)
    for r in eligible:
        defect=float(r['net'])-(float(r['AT1'])+float(r['gradient_faces'])-float(r['drive']))
        assert abs(defect)<1e-11
    best=min(eligible,key=lambda r:float(r['net']))
    fixed,=[r for r in eligible if r['cell']=='57_2:22' and r['local']=='6']
    return dict(step=s,mid_ms=midpoint(s),rows=len(eligible),cell=best['cell'],local=best['local'],
                x_m=best['x_m'],y_m=best['y_m'],eligible=best['eligible'],formed=best['formed'],
                AT1=best['AT1'],faces=best['gradient_faces'],drive=best['drive'],net=best['net'],fixed_net=fixed['net'])

def midpoint(s):
    if s in obs: return float(obs[s]['midpoint_s'])*1000
    return 500*(frame(s)[0]+frame(s-1)[0])

def mechanics(step,folder):
    t,s,c=frame(step); t0,p,old=frame(step-1)
    ca,cb=patches(c),patches(old)
    mid=[(np.array(k[:2]),np.array(k[2:]),(ca.get(k,0.)+cb.get(k,0.))/2) for k in ca.keys()|cb.keys()]
    h=(t-t0)/2
    B=1/(1+h*G/3.17e16)
    raw=shards(folder,'strip-mechanics',step,4) if folder else []
    out=[]
    for k in range(30,36):
        v=s['V'][k]; x=s['xi'][k]
        W=width_weight(mid,k)
        theta=p['age_s'][k]*np.exp(-v*h/1e-6)+1e-6/v*(-np.expm1(-v*h/1e-6))
        pressure=70e6
        rsf=pressure*.0137*np.arcsinh((v/(2e-6))*np.exp((.75+.0156*np.log(theta))/.0137))
        damping=v*4.2031734e6
        f=rsf+damping
        mob=W/(G*B*h)
        tau=weighted=''
        effective=f+v/mob
        if folder:
            rr=[r for r in raw if int(r['k'])==k]
            assert len(rr)==4
            sw=sum(float(r['W_m']) for r in rr)
            weighted=sum(float(r['Wtau_Pa_m']) for r in rr)/1e6
            tau=weighted/sw
            np.testing.assert_allclose([W,mob,f,effective,pressure],[sw,float(rr[0]['mobility']),float(rr[0]['resistance_Pa']),
                    float(rr[0]['free_m_s'])/float(rr[0]['mobility']),float(rr[0]['normal_Pa'])],rtol=5e-8)
        out.append(dict(step=step,k=k,x_m=x,V_m_s=v,phi0_axis=Case.trace(initial,[x,.375]),
                phi_end_axis=Case.trace(c,[x,.375]),W_m=W,weighted_tau_MPa_m=weighted,tau_MPa=tau,
                effective_load_MPa=effective/1e6,normal_MPa=pressure/1e6,RSF_MPa=rsf/1e6,damping_MPa=damping/1e6,
                total_resistance_MPa=f/1e6,theta_mid_s=theta,theta_end_s=s['age_s'][k]))
    return out

def histories():
    rows=[]; parent=read(OUT/'granite-strips-2583.csv')
    for step,r in obs.items():
        strips=read(OUT/f'granite-strips-{step}.csv')
        rows.append([float(a['V']) for a in strips])
    V=np.array(rows); steps=np.array(list(obs))
    clocks=np.array([float(r['midpoint_s'])*1000 for r in obs.values()])
    series=[]
    for step,t,v in zip(steps,clocks,V):
        r=dict(step=step,mid_ms=t,**{f'V{k}_m_s':v[k] for k in range(30,36)})
        for side,indices in [('left',np.arange(19)),('right',np.arange(20,36))]:
            for threshold in (.01,.1):
                ids=indices[v[indices]>=threshold]
                r[f'{side}_{threshold:g}_strips']=' '.join(map(str,ids))
                # The live outermost value can be on the other branch after fading.
                r[f'{side}_{threshold:g}_edge_m']=obs[step][f'{side}_{threshold:g}_m'] if len(ids) else ''
        series.append(r)
    save('rates.csv',series)
    assert series[3133-2584]['right_0.1_strips']=='31'
    assert all(not r['right_0.1_strips'] for r in series[3134-2584:])
    peak=[]
    for k in range(30,36):
        i=np.argmax(V[:,k])
        delta=float(strips[k]['slip'])-float(parent[k]['slip'])
        dts=np.diff([float(parent[k]['time_s'])]+[float(r['endpoint_s']) for r in obs.values()])
        np.testing.assert_allclose(delta,dts@V[:,k],atol=4e-16)
        peak.append(dict(k=k,x_m=strips[k]['xi'],peak_m_s=V[i,k],step=steps[i],mid_ms=clocks[i],slip_um=1e6*delta))
    save('peaks.csv',peak)
    return steps,clocks,V

def historical():
    result={}
    sources=list(sorted((ROOT/'build-granite-pulse/samples').glob('*/output')))
    sources += [STAGE/x/'output' for x in ('stage1','stage2','stage2-from-2511')]
    for folder in sources:
        for f in sorted(folder.glob('tip-rows-*-r0.csv')):
            step=int(f.name.split('-')[2])
            if not (folder/f'granite-strips-{step:04}.csv').is_file(): continue
            rr=shards(folder,'tip-rows',step,2)
            assert len(rr)==18
            for cell in {r['cell'] for r in rr}:
                for j,r in enumerate(sorted((r for r in rr if r['cell']==cell),key=lambda r:int(r['row']))):
                    r['local']=j
            r=min(rr,key=lambda r:float(r['residual_J_m']))
            fixed,=[a for a in rr if a['cell']=='57_2:22' and a['local']==6]
            for a in rr:
                assert abs(float(a['AT1_J_m'])+float(a['gradient_faces_J_m'])-float(a['drive_J_m'])-float(a['residual_J_m']))<1e-11
            result[step]=dict(step=step,cell=r['cell'],local=r['local'],AT1=r['AT1_J_m'],faces=r['gradient_faces_J_m'],
                              drive=r['drive_J_m'],net=r['residual_J_m'],fixed_net=fixed['residual_J_m'])
    return [result[s] for s in sorted(result)]

def plot(steps,clocks,V,terms,hist):
    fig,ax=plt.subplots(2,2,figsize=(11,7.3),layout='constrained')
    a,b,c,d=ax.flat
    for k in range(30,36): a.semilogy(clocks,V[:,k],label=str(k))
    for q0 in [.01,.1]:
        a.axhline(q0,color='.4',ls=':',lw=.9)
        b.axhline(q0,color='.4',ls=':',lw=.9)
    a.set(ylabel='Signed midpoint slip rate (m/s)',xlabel='Physical midpoint (ms)',title='Slip on the last six formed strips')
    a.legend(ncol=3,fontsize=8)
    a.set_xticks([100.12,100.16,100.20,100.24,100.28])
    for step in (2584,2914,3134,3318):
        b.semilogy((np.arange(28,36)+.5)*WIDTH,V[step-2584,28:36],'o-',ms=3,label=str(step))
    b.axvline(1,color='.4',ls='--',lw=1)
    b.text(1.002,2e-5,'Taper start',rotation=90,fontsize=8)
    b.set(xlabel='Strip centre (m)',ylabel='Signed midpoint slip rate (m/s)',title='Profiles across the taper')
    b.legend(ncol=2,fontsize=8)
    labels=b.secondary_xaxis('top'); labels.set_xticks((np.arange(28,36)+.5)*WIDTH,labels=range(28,36))
    labels.tick_params(labelsize=8,length=2)
    for s in (2584,2914,3318):
        rs=[r for r in terms if r['step']==s]
        c.plot([r['x_m'] for r in rs],[r['total_resistance_MPa'] for r in rs],'.-',label=str(s))
    c.axvline(1,color='.4',ls='--',lw=1)
    c.set(xlabel='Strip centre (m)',ylabel='RSF + damping (MPa)',title='Midpoint frictional resistance')
    c.legend(fontsize=8)
    d.scatter([r['step'] for r in hist],[float(r['net']) for r in hist],s=4,color='.6',label='Archived near-tip rows')
    d.scatter([r['step'] for r in tip],[float(r['net']) for r in tip],s=7,label='Full strip-36 replay')
    proxy=read(HERE/'native-3120.csv')
    d.scatter(3120,min(float(r['net_J_m']) for r in proxy),s=35,marker='x',c='black',label='Reconstructed from native fields')
    d.axhline(0,lw=.8,color='.3');d.axvline(2914,ls=':',color='.3',lw=.8)
    d.set(xlabel='Accepted step',ylabel='Least cost (J/m)',title='Increasing a lower-bound phase coefficient')
    d.text(2880,.2,'2914',rotation=90,ha='right',fontsize=8)
    d.legend(fontsize=8)
    fig.savefig(HERE/'pulse-tip.png',dpi=170)
    plt.close(fig)

if __name__=='__main__':
    obs={int(r['step']):r for r in read(OBS)}
    assert list(obs)==list(range(2584,3319))
    assert all(float(r['ahead_phi_abs_bound'])==0 and int(r['strip36_formed'])==0 for r in obs.values())
    initial=compact(ROOT/'build-granite-pulse/reference',0,2)[2]
    steps,clocks,V=histories()
    terms=[]; tip=[]; checks=[]
    for name in ('pre','incoming','shutdown'):
        folder=WORK/name/'output'
        found=sorted(int(p.stem.split('-')[-1]) for p in folder.glob('granite-strips-*.csv'))
        expected={'pre':range(12,13),'incoming':range(2584,2711),'shutdown':range(3312,3319)}
        assert found==list(expected[name]),f'Incomplete replay in {folder}'
        for s in found:
            checks.append(compare(folder,s))
            tip.append(tip_record(folder,s))
            if s in (12,2584,2710,3318): terms+=mechanics(s,folder)
    terms+=mechanics(2914,None)
    save('mechanics.csv',sorted(terms,key=lambda r:(r['step'],r['k'])))
    save('replay-checks.csv',checks);save('tip-balance.csv',tip)
    hist=historical()
    save('historical-tip.csv',hist)
    plot(steps,clocks,V,terms,hist)
