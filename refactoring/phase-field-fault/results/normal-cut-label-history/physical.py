"""Independent accepted-history audit on this fixture. Quantities in SI."""
from controls import (Path, sys, np, here, old, read, cell_data, table, peak,
                      Trial, r)
from audit import load, gradients
from trajectory import equilibrium, lerp
from damage import damage, metrics
sys.path.insert(0,str(here/"time"))
from section import Model, multiplier, inverse
from steps import Ledger


def validate(case,summary,curves,comparisons):
    """Check the consumed and published data at every step from the same IC."""
    t=Trial(case)
    n,q=t.n,t.q
    own=(case/"own").exists()
    model=Model(t.amplitude/1.e6,own,n,q,int((case/"panels").read_text()))
    reduced=model.initial()
    ledger=Ledger(model)
    differences={}
    previous_rate=0.
    x,wx=r.gauss(q)
    y,wy=r.gauss(4)
    shape=n//2,n,q,4
    old_t=np.full(shape,r.prestress)
    old_a=np.zeros(shape)
    old_a[t.band,t.active]=r.H*r.prestress/r.G
    stored=lambda density: np.sum(density@wy@wx)/n**2
    section=lambda field: np.sum(field[:,t.active]@wy,axis=0).ravel()/n
    U0=section(old_a)
    initial=stored(old_t**2/(2*r.G)+old_a**2*(r.G/(2*r.H)))
    u=P=work=station_work=external_total=0.
    local_total=label_travel=label_slip=slip=0.
    inventory=delta_inventory=mechanical_parent=0.
    age=r.incoming(model.labels)
    ext=load(n,t.amplitude)
    errors=[]
    for a in old.accepted(case):
        i=int(a[0])
        time,dt=a[1:3]
        h=dt/2
        assert t.step==h
        t.fields=cell_data(case,"fields",n,i)
        t.z=t.fields[:,:,:18].reshape(n//2,n,2,3,3)
        p=t.fields[:,:,18:22].reshape(n//2,n,2,2)
        state=cell_data(case,"state",n,i).reshape(shape+(4,))
        stress,shear,signed,travel=np.moveaxis(state,-1,0)
        s,ds,cut_age,b,C,v,f,fe,_=read(case,"columns",i).T
        sx,sw,parent,sb,sc,sv,sf=read(case,"stations",i).T
        new_age=np.loadtxt(case/f"ages-{i}-0.txt")
        t.age=parent
        np.testing.assert_allclose(parent,age,rtol=1.e-12,atol=1.e-14)
        np.testing.assert_allclose(cut_age,np.interp(s,sx,parent),rtol=1.e-12,atol=1.e-14)
        np.testing.assert_allclose(new_age,r.advance(sv,parent,dt),rtol=1.e-12,atol=1.e-14)
        age=new_age

        # Reintegrate the Q2 shear over the formed band at the material
        # coordinate. At fixed F the Stage 12 sampler gives δI/h exactly.
        _,c,increment,start,rate,reaction,end=read(case,"sections",i).T
        direct=t.sample(sx)[0]*h
        np.testing.assert_allclose(c,t.capacity*h,rtol=3.e-14,atol=0.)
        label_b=(direct+inventory)/h if own else lerp(t,b,sx)
        expected_rate,expected_force=r.signed(label_b,parent,h,t.capacity)
        delta_inventory+=2*direct
        label_slip+=dt*sv
        label_travel+=dt*abs(sv)
        if own:
            saved=np.loadtxt(case/f"inventory-{i}.txt",dtype=np.longdouble)
            np.testing.assert_array_equal(saved[:,0].astype(float),sx)
            np.testing.assert_allclose((saved[:,1]+saved[:,2]).astype(float),end,rtol=2.e-15,atol=0.)
            assert peak(inventory-start)<1.e-18
            inventory=end
        # Polynomial resets to J f_n. Its effective endpoint d is not
        # subsequently carried. Independent tests use both interpretations.
        actual=inventory if own else c*lerp(t,fe,sx)
        gap=delta_inventory-label_slip-actual
        assert peak(sb-label_b)<2.e-15
        if own:
            assert peak(gap)<5.e-16
        np.testing.assert_allclose(rate,sv,rtol=1.e-15)
        np.testing.assert_allclose(reaction,sf,rtol=1.e-12,atol=1.e-7)
        assert peak(increment-direct)<1.e-16 and peak(sc-t.capacity)<1.e-21

        # Independent weak form and endpoint inventory, with deviatoric
        # normal stress from cumulative z and elastic stress from history.
        mid=multiplier(time-h)
        momentum,_=equilibrium(u+t.z,p,(old_t+stress)/2,n,x,wx,y,wy,mid,t.amplitude)
        u=u+2*t.z
        P=2*p-P
        residual,density=equilibrium(u,P,stress,n,x,wx,y,wy,multiplier(time),t.amplitude)
        energy=stored(density+shear**2*(r.G/(2*r.H)))-initial
        external_total+=2*r.G*mid*np.sum(ext*t.z)
        work+=a[6]
        station_work+=dt*(sw@(sv*sf))
        U=section(shear)-U0
        slip+=dt*v
        abs_travel=section(travel)
        gamma=gradients(t.z,n,x,y)[2]
        fraction=np.zeros_like(gamma)
        fraction[t.band,t.active]=r.fraction
        forces=np.zeros((n,q,1))
        forces[t.active,:,0]=f.reshape(-1,q)
        inc=2*(fraction*((old_t-forces)/r.G+gamma)-(1-fraction)*old_a)
        native_error=peak(shear-old_a-inc)
        elastic=peak(stress-old_t-r.G*(2*gamma-(shear-old_a)))
        local_total+=abs(inc)
        assert max(peak(U-slip),peak(section(signed)-slip),peak(local_total-travel))<1.e-15
        assert max(residual,momentum)<2.e-12 and elastic<1.e-5
        assert peak(fe-(2*f-mechanical_parent))<2.e-6
        mechanical_parent=fe
        old_t,old_a=stress,shear

        # Solve the same discrete equations by independent static elimination
        # from rest. Never supply this model with any ASPECT fields or ages.
        trial=model.trial(reduced,dt)
        ledger.accept(reduced,trial,dt)
        reduced=trial.end
        # Difference between full and condensed time-discrete solutions.
        # Weight in space by the actual rule, in time by accepted duration.
        for name,delta,weight in [
                ("U_m",U-ledger.U*1.e-6,ds),
                ("signed_m",section(signed)-ledger.U*1.e-6,ds),
                ("absolute_m",abs_travel-ledger.travel*1.e-6,ds),
                ("endpoint_Pa",fe-1.e6*reduced.f,ds),
                ("speed_m_s",v-1.e-6*trial.v,ds),
                ("age_s",age-reduced.theta,sw),
                ("station_Pa",sf-1.e6*trial.station_mid,sw),
                ("station_m_s",sv-1.e-6*trial.station_v,sw),
                ("station_signed_m",label_slip-ledger.slip*1.e-6,sw),
                ("station_absolute_m",label_travel-ledger.absolute*1.e-6,sw)]:
            bound,square=differences.get(name,(0.,0.))
            differences[name]=max(bound,peak(delta)),square+dt*(weight@(delta**2))/.75
        demand=multiplier(time)*model.L-model.S@(fe*1.e-6)
        # The condensed displacement above is in micrometres.
        entry=dict(case=case.name,step=i,t=time,dt=dt,corrections=a[3],
                   mid_row=momentum,end_row=residual,elastic_Pa=elastic,native=native_error,
                   inventory_m=peak(U-slip),condensed_m=peak(U-demand*1.e-6),
                   direct_m=peak(increment-direct),b_m_s=peak(sb-label_b),
                   local_m=peak(c*sf+h*sv-start-increment),max_gap_m=peak(gap),
                   stage_m_s=peak(v),label_m_s=peak(sv),dc=dt*peak(v)*1.e6,station_dc=dt*peak(sv)*1.e6,
                   v_response=peak(sv-expected_rate),f_response=peak(sf-expected_force),
                   equilibrium_m=peak((end+start)-2*c*sf),
                   U_m=peak(U),signed_m=peak(section(signed)),travel_m=peak(abs_travel),
                   label_signed_m=peak(label_slip),label_absolute_m=peak(label_travel),
                   age_min_s=min(age),work=work,station_work=station_work,external=external_total,storage=energy,
                   balance=external_total-energy-work,cut_V=peak(v-1.e-6*trial.v),
                   label_V=peak(sv-1.e-6*trial.station_v),cut_f=peak(fe-1.e6*reduced.f),
                   reaction=peak(sf-1.e6*trial.station_mid),age=peak(age-reduced.theta))
        entry["reversals"]=sum(sv*previous_rate<0)
        previous_rate=sv
        errors.append(entry)
        if n==16 and q==4 and len(age)==256 and case.name.startswith(("own","poly")):
            j=31
            l=np.argmin(abs(sx-.439256625283))
            curves.append(dict(case=case.name,time=time,x=s[j],slip=slip[j],U=U[j],f=fe[j],V=v[j],
                               label=sx[l],parent=parent[l],label_f=sf[l],label_v=sv[l],
                               age=new_age[l],gap=gap[l]))
    for name,(bound,square) in differences.items():
        comparisons.append(dict(case=case.name,quantity=name,peak=bound,rms=np.sqrt(square/time)))
    summary.append(dict(case=case.name,steps=len(errors),last=time,
                        **{key:max(abs(row[key]) for row in errors) for key in list(errors[0])[5:]}))



def spatial(y,out):
    rows,signs,bernstein=[],[],[]
    for name in sorted(y.glob("mesh*")):
        t=Trial(name)
        row=t.equilibrium()
        assert row["phase_J_m"]<1.e-10 and row["accepted_age_s"]<1.e-12
        rows.append(dict(**metrics(t,row),row_J_m=row["phase_J_m"]))
        for event in damage(t):
            signs.append(event)
            if event["span"]=="fixed" and event["side"]=="left":
                column=int(event["x_m"]*t.n)
                bernstein.append(dict(case=name.name,front=event["front"],x_m=event["x_m"],
                                      i=column,raw_J_m=60000*t.fields[0,column,22]))
    if rows:
        table(out/"first.csv",rows)
        table(out/"damage.csv",signs)
        table(out/"rows.csv",bernstein)
        import csv
        from controls import archive
        with (archive/"damage.csv").open() as stream:
            base={(a["case"],a["front"],a["span"],a["side"]):a for a in csv.DictReader(stream)}
        assert len(signs)==112
        for event in signs:
            n=event["n"]
            name=f"mild-n{n}" if "55-" in event["case"] else ("cut-p4" if n==16 else f"cut-n{n}")
            ref=base[name,event["front"],event["span"],event["side"]]
            assert event["resolved"]==int(ref["resolved"]) and event["wrong"]==int(ref["wrong"])
            assert format(event["raw_J_m"],".12g")==ref["raw_J_m"]


def initializer_effect(root,out):
    """Resolve warm/cold differences against an independent discrete solve."""
    rows=[]
    for force in [55,110]:
        m=Model(force,False)
        parent=m.initial()
        dt=.0625
        for step in range(1,5):
            trial=m.trial(parent,dt)
            parent=trial.end
            # m.S has units µm/MPa. Use the actual prescribed endpoint
            # and previous signed slip to test the stage mechanically.
            ref_instant=inverse(parent.f,m.P@parent.theta)[0]
            for start,name in [("warm",f"warm{force}"),("cold",f"poly{force}-8")]:
                case=root/name
                states=old.accepted(case)
                columns=read(case,"columns",step)
                stations=read(case,"stations",step)
                accepted=read(case,"ages",step).ravel()
                now=read(case,"instant",step)
                previous=sum(dt*read(case,"columns",j)[:,5] for j in range(1,step))
                equation=(previous+.5*dt*columns[:,5]+m.S@columns[:,6]*1.e-12
                          -multiplier((step-.5)*dt)*m.L*1.e-6)
                for field,actual,ref,points in [
                        ("mid_Pa",columns[:,6],trial.fmid*1.e6,m.x),
                        ("label_Pa",stations[:,6],trial.station_mid*1.e6,m.labels),
                        ("age_s",accepted,parent.theta,m.labels),
                        ("instant_m_s",now[:,1],ref_instant*1.e-6,m.x)]:
                    # Retain the exact physical sites implicated by the
                    # stage-3 force comparison and stage-4 age comparison.
                    index=dict(mid_Pa=42,label_Pa=233,age_s=92,instant_m_s=17)[field]
                    rows.append(dict(MPa=force,start=start,step=step,field=field,x=points[index],
                                     corrections=int(states[step-1,3]),norm=states[step-1,4],
                                     max_stage_m=peak(equation),max_error=peak(actual-ref),
                                     observation=actual[index],reference=ref[index],
                                     error=actual[index]-ref[index]))
    table(out/"initial_guess.csv",rows)


def main(w,names):
    y=w/"experiment"
    out=w/"measure"
    summary,curves,comparisons=[],[],[]
    for path in sorted(y.glob("*/accepted.txt")):
        name=path.parent.name
        if names and name not in names:
            continue
        if not name.startswith(("poly","own","l55","l110","parallel","history","warm","fd","slow","strong-clean")):
            continue
        print(name,flush=True)
        validate(path.parent,summary,curves,comparisons)
    table(out/"physical.csv",summary)
    table(out/"discrete.csv",comparisons)
    if curves:
        table(out/"curves.csv",curves)
    if not names:
        initializer_effect(y,out)
        spatial(y,out)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2:])
