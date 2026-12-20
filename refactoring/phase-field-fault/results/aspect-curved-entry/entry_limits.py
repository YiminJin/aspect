"""Unchanged physical and matched-discretization limits in SI units."""
limits = dict(phase=1.e-12,capacity=1.e-11,transfer=1.e-11,momentum=1.e-13,divergence=1.e-13,
              gauge=1.e-5,ratio=1.,projection=5.e-10,law=1.e-4,age=1.e-13,travel=1.e-15,
              slip=1.e-15,variation=1.e-15,inventory=1.e-15,equation=1.e-11,weak=1.,
              wall=1.e-9,identity=1.e-9,ledger=1.e-9,clock=1.e-12,pressure=1.,force=1.,
              shear=1.,spring_Pa=1.,normal=1.,damage=1.e-7,displacement=1.e-11,A=1.e-7,
              speed=1.e-6,history=1.e-11,theta=1.e-7,point_history=1.e-7,energy=1.e-9)

# Final accepted step on each native path.
native = dict(rising=105,two=105,offset=107,serial=104,mpi=104,shorter=104,parallel=104)
