"""Accepted endpoint histories. No constitutive resets between midpoint solves."""
import numpy as np

from slip_control import Slab, L, mm, G, check, frozen, obstacle, save, energy


def stress_moments(slab,t,T):
    cells = (t-T).reshape(-1,slab.s.order)
    return max(np.max(abs(cells@w)) for w in (slab.w,slab.w*slab.xi))


def inventory(slab,D,t,T,a):
    s = slab.s
    H = s.P@D
    H = s.m*H*(1+H)/(1-H)**2
    active = H>0.
    assert np.all(a[~active]==0.)
    spring = G/2*(s.weights[active]@(a[active]**2/H[active]))
    bulk = (s.weights@(t*t)+slab.host*T*T)/(2*G)
    surface = energy(s,D)[0]
    U = s.weights@a
    compatibility = a-H*t/G
    return dict(D=frozen(D),t=frozen(t),T=T,a=frozen(a),U=U,wall=U+L*T/G,
                bulk=bulk,spring=spring,surface=surface,storage=surface+bulk+spring,
                error=np.max(abs(compatibility)),defect=s.weights@abs(compatibility),
                weak=stress_moments(slab,t,T),variation=np.max(abs(t-T)))


def equilibrium(slab,mid):
    return inventory(slab,mid["D"],mid["t"],mid["T"],mid["a"])


def initial(slab,start):
    s = slab.s
    guess = slab.guess(start)
    zero = np.zeros_like(guess)
    if slab.space=="uniform":
        mid = slab.evaluate(guess,start*mm)
        # Incoming is a Stage 9B stationary state. Check its free and intact rows.
        test = obstacle(s,mid,zero,np.ones_like(zero))
        if max(test["free"],test["wrong"])>=1.e-10 or test["kkt"]>=5.e-10:
            raise ArithmeticError(("initial",test))
    else:
        mid,test = slab.solve(zero,start*mm,"slip",guess,"initial")
    state = equilibrium(slab,mid)
    check([state["weak"],state["error"],state["U"]-start*mm],0.)
    return state,test


def advance(slab,parent,mid,test,dt,stage,theta=.5,f=0.):
    """Recover the endpoint via the slip strain of the elastic local law."""
    s = slab.s
    # 2 P:δε = engineering shear increment, in the affine space for Q2.
    strain = (mid["t"]-parent["t"])/G+(mid["a"]-parent["a"])
    predictor = parent["t"]+G*strain
    H = mid["H"]
    slip = (H*(predictor-f)/G-parent["a"])/(1+H)
    stress = predictor-G*slip
    check(stress,mid["t"])
    check(parent["a"]+slip,mid["a"])
    delta = slip/theta
    D = parent["D"]+(mid["D"]-parent["D"])/theta
    assert D.min()>=0. and D.max()<1. and np.all(D>=parent["D"])
    t = parent["t"]+(stress-parent["t"])/theta
    T = parent["T"]+(mid["T"]-parent["T"])/theta
    end = inventory(slab,D,t,T,parent["a"]+delta)
    increment = s.weights@delta
    check(increment,end["U"]-parent["U"])
    if slab.space=="Q2":
        cells = strain.reshape(-1,s.order)
        linear = (cells@slab.w)[:,None]+3*(cells@(slab.w*slab.xi))[:,None]*slab.xi
        check(np.max(abs(linear-cells)),0.)
    control_work = mid["T"]*(end["wall"]-parent["wall"])
    driving = s.weights@(mid["Y"]*(s.P@(D-parent["D"])))
    remainder = s.weights@((stress-f)*delta)-(end["spring"]-parent["spring"])-driving
    friction = f*increment
    # Off-center stepping also dissipates the quadratic bulk and spring terms.
    bulk_loss = (2*theta-1)*((s.weights@((t-parent["t"])**2)+slab.host*(T-parent["T"])**2)/(2*G))
    discrepancy = control_work-(end["storage"]-parent["storage"])-friction
    check(discrepancy,remainder-test["obstacle"]+bulk_loss)
    check(end["weak"],0.)
    row = dict(stage=stage,dt=dt,U=end["U"],wall=end["wall"],change=increment,
               local=s.weights@abs(delta),V=increment/dt,travel=abs(increment),
               Tmid=mid["T"],Tend=T,spread_mid=np.max(abs(stress-mid["T"])),
               spread_end=end["variation"],weak=end["weak"],compat=end["error"],
               local_defect=end["defect"],wall_work=control_work,bulk=end["bulk"],
               spring=end["spring"],surface=end["surface"],remainder=remainder,
               bulk_loss=bulk_loss,friction=friction,discrepancy=discrepancy,**test)
    return end,row


def ramp(slab,du,stop=3.,start=2.4,record=None):
    parent,test = initial(slab,start)
    initial_energy = parent["storage"]
    rows = []
    count = round((stop-start)/du)
    for j in range(count):
        u = start+(j+.5)*du
        mid,test = slab.solve(parent["D"],u*mm,"slip",slab.guess(u),"ramp")
        end,row = advance(slab,parent,mid,test,1/count,"ramp")
        check(end["U"],(start+(j+1)*du)*mm,1.e-14,0.)
        if record:
            record(j,parent,mid,end,row)
        rows.append(row)
        parent = end
    defect = sum(r["wall_work"] for r in rows)+initial_energy-end["storage"]
    check(defect,sum(r["discrepancy"] for r in rows))
    return end,rows


def retained(slab,parent,target,mode,label):
    mid = slab.evaluate(parent["D"],target,mode)
    test = obstacle(slab.s,mid,parent["D"])
    if test["kkt"]>=5.e-10 or test["wrong"]>=1.e-10:
        raise ArithmeticError((label,"retention",test))
    return mid,dict(iteration=0,**test)


def branch(slab,loaded,mode,unloads,holds,control="midpoint",record=None):
    key = "wall" if mode=="wall" else "U"
    start = loaded[key]
    target = start/2
    parent = loaded
    rows = []
    for i in range(unloads):
        value = start-(i+.5)*target/unloads
        mid,test = retained(slab,parent,value,mode,"unload")
        end,row = advance(slab,parent,mid,test,1/unloads,"unload")
        if record:
            record(i,parent,mid,end,row)
        rows.append(row)
        parent = end
    check(parent[key],target,1.e-14,0.)
    mid,test = retained(slab,parent,target,mode,"hold")
    exact = equilibrium(slab,mid)
    if control=="quiet":
        parent = exact
        rows = []
    entry = parent
    center = np.argmin(abs(slab.s.x))
    factor = 1.
    for i in range(holds):
        theta = .75 if control=="damped" and i==0 else .5
        end,row = advance(slab,parent,mid,test,1/holds,"hold",theta)
        check(end[key],target,1.e-14,0.)
        factor *= 1-1/theta
        difference = end["a"]-exact["a"]
        check(difference,factor*(entry["a"]-exact["a"]),1.e-12,0.)
        check(end["t"]-exact["t"],factor*(entry["t"]-exact["t"]))
        if record:
            record(unloads+i,parent,mid,end,row)
        rows.append(dict(**row,center_pct=100*difference[center]/exact["a"][center],
                         L1=slab.s.weights@abs(difference),U_error=end["U"]-exact["U"]))
        parent = end
    predicted = (2*L*(loaded["U"]-mid["J"]*loaded["T"]/G)/(L+mid["J"])
                 if mode=="wall" else 0.)
    if control=="quiet":
        predicted = 0.
    elif unloads%2==0:
        predicted *= -1
    if control=="damped":
        predicted /= 1.5
    hold = rows[-holds:]
    check(hold[0]["change"],predicted,1.e-13,0.)
    return rows,dict(mode=mode,unloads=unloads,holds=holds,control=control,predicted=predicted,
                     change=hold[0]["change"],local=hold[0]["local"],center_pct=hold[0]["center_pct"],
                     total_local=sum(r["local"] for r in hold),travel=sum(r["travel"] for r in hold),
                     net=end["U"]-entry["U"],L1=hold[-1]["L1"],entry_error=abs(entry["U"]-exact["U"]),
                     hold_defect=sum(r["discrepancy"] for r in hold),weak=max(r["weak"] for r in rows),
                     minimum=min(r["lowest"] for r in rows),KKT=max(r["kkt"] for r in rows),
                     loss=entry["storage"]-end["storage"],available=entry["storage"]-exact["storage"])
