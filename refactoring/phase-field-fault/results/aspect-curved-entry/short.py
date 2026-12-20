"""Shorter and shifted checks, from the very same pre-entry ramp state."""
import os
import sys
from pathlib import Path
from evolution import Plane, window, integrate

z = Path(os.environ["z"])
if __name__=="__main__":
    o = Plane()
    if sys.argv[1:]==["pending"]:
        grid = [float(value) for value in (z/"two.grid").read_text().split()]
        integrate(o,z/"fe-shorter",grid[-2:],z/"ref/step102.npz")
        sys.exit(0)
    for name,shift in (("two",False),("offset",True)):
        t = [value for value in window(2,shift) if 5.71875e-6<value<=5.75e-6]
        with (z/(name+".grid")).open("w") as f:
            for value in t:
                print(float(value),file=f)
        integrate(o,z/("fe-"+name),t,z/"ref/step100.npz")
