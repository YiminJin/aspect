"""Re-integrate the final frozen fields, keeping the solved traction fixed."""
from pathlib import Path
import sys

import numpy as np

from equilibrium import Section, compliance, slope, G, strength, toughness, save
from paths import read

folder = Path(sys.argv[1])
rows = []
for name in ("base-64","quad-64","base-128","quad-128","base-512","base-2048"):
    s,loads,fields = read(folder,name)
    D = fields[-1]
    state = s.evaluate(D,loads[-1])
    t = state["t"]
    for order in (8,12,20,40,80):
        rule = Section(s.cells,order=order)
        d = rule.P@D
        slip = t/G*(rule.weights@compliance(d,s.m))
        load = t*t/(2*G)*(rule.N.T@(rule.weights*slope(d,s.m)))
        delta = state["surface_row"]-load-state["R"]
        j = np.argmax(abs(delta))
        rows.append(dict(name=name,order=order,defect=slip*strength/toughness-loads[-1],
                         row=j,max_row_change=abs(delta[j])))
save(folder,"reintegration",rows)
