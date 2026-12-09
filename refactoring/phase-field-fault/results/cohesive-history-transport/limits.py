"""Check uniform, fully damaged and exactly intact arriving rock independently of the shear traction."""
import argparse
from pathlib import Path
import subprocess
import numpy as np
from translation import M


def run(args):
    root=args.work.resolve()
    root.mkdir(parents=True)
    deck=args.template.read_text()
    for name,phi,a,q in [('full',1.,.037,0.),('uniform',.2,.01*M*.2*1.2/.8**2,10000.)]:
        work=root/name
        work.mkdir()
        data=deck+f'''
set Output directory = {work}/output
subsection Initial composition model
 subsection Function
  set Function expression = 0;0;{q};{phi}
 end
end
subsection Boundary composition model
 subsection Function
  set Function expression = 0;0;{q};{phi}
 end
end
subsection Material model
 subsection Phase field fault
  subsection Inflow cohesive strain
   set Function expression = 0;0;{.5*a}
  end
 end
end
subsection Postprocess
 subsection Loaded translating parcel
  set Initial engineering shear = {a}
 end
end
'''
        (work/'case.prm').write_text(data)
        with (work/'log').open('w') as f:
            subprocess.run([args.aspect.resolve(),'case.prm'],cwd=work,stdout=f,stderr=subprocess.STDOUT,check=True)
        points=np.genfromtxt(work/'output/parcel-0.csv',delimiter=',',names=True)
        ledger=np.genfromtxt(work/'output/balance-0001.csv',delimiter=',',names=True)
        np.testing.assert_allclose(points['phi'],phi,atol=1e-14,rtol=0)
        np.testing.assert_allclose(points['a'],a,atol=1e-14,rtol=0)
        np.testing.assert_allclose(ledger['cohesive'],a*q,rtol=1e-11,atol=1e-19)
        print(name,'incoming phase',phi,'strain',a,'stored energy (J/m)',ledger['cohesive'])
    # A compact unloaded band supplies a valid initial fault with intact rock
    # sufficiently far from the moving support; an entirely intact box has no seed.
    p=np.genfromtxt(args.band/'parcel-0.csv',delimiter=',',names=True)
    intact=p['phi']==0
    assert np.any(intact) and np.all(p['a'][intact]==0)
    print('exactly intact translating receiver count',sum(intact))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('aspect','template','band','work'):
        p.add_argument(name,type=Path)
    run(p.parse_args())
