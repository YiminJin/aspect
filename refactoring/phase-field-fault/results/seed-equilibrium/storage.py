"""Reconstruct the first ill-conditioned receiving-point energy from physical publications."""
from pathlib import Path
import sys
import numpy as np
from matched_fields import read,col

root=Path(sys.argv[1])
G,eta=1e6,1e8
m=4*G*26.6666666667/(.25*np.pi*1000**2)
for dt in ('.005','.00125'):
    final_energy={}
    for name in ('prepared-constant','clean'):
        folder=root/(name+'-'+dt)/'output'
        original=np.load(root/'seed.npy')
        cleaned=np.load(root/'clean.npy')
        assert max(abs(original-cleaned))<1e-14
        prev=read(folder/'points-0000-r0.csv')
        for k in range(1,round(.015/float(dt))+1):
            tag=f'{k:04}'
            pts=read(folder/f'points-{tag}-r0.csv')
            assert [(p['cell'],p['q']) for p in prev]==[(p['cell'],p['q']) for p in pts]
            phi=col(pts,'phi')
            assert np.array_equal(phi,col(prev,'phi'))
            A2=sum(col(pts,n)**2 for n in ('Axx','Ayy','Azz'))+2*col(pts,'Axy')**2
            compliance=m*phi*(1+phi)/(1-phi)**2
            energy=col(pts,'weight')*G*A2/np.where(compliance>0,compliance,np.inf)
            ledger=read(folder/f'balance-{tag}.csv')[0]
            np.testing.assert_allclose(energy.sum(),float(ledger['cohesive']),atol=1e-11,rtol=1e-12)
            if dt=='.00125' and name=='prepared-constant' and k in (2,3,7):
                j=int(np.argmax(energy))
                s=int(pts[j]['section'])
                assert float(read(folder/f'sections-{tag}.csv')[s]['beta'])==0.
                # For the fixed 30-degree plane, P_xy = 1/4. The scalar
                # engineering crack shear is four times this tensor component.
                B=1/(1+float(dt)*G/(2*eta))
                a=4*float(pts[j]['Axy'])
                accepted=4*float(prev[j]['Axy'])
                ds=float(pts[j]['signed_shear'])-float(prev[j]['signed_shear'])
                arrival=(a-B*ds)/(2*B-1)
                factor=float(pts[j]['weight'])*G/(2*compliance[j])
                print(name,dt,k,pts[j]['cell'],pts[j]['q'],phi[j],accepted,arrival,
                      'point transport J/m',factor*(arrival**2-accepted**2),'endpoint J/m',energy[j])
            prev=pts
        final_energy[name]=energy.sum()
        print(name,dt,'15 ms energy J/m',energy.sum())
    assert final_energy['prepared-constant']>1e4 and final_energy['clean']<.003

out=root/'tail100-.00125/output'
point=read(out/'points-0003-r0.csv')
p=next(r for r in point if r['cell']=='10_0:' and r['q']=='5')
assert abs(float(p['phi'])/3.843539874521573e-25-100)<1e-9
larger=float(read(out/'balance-0012.csv')[0]['cohesive'])
assert abs(100*larger/final_energy['prepared-constant']-1)<1e-3
print('100x positive tail, final storage J/m',larger)
