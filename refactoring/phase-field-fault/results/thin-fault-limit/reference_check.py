"""Compare only after solving. No qualification driver imports this file."""
import sys
from pathlib import Path
import csv

from common import check, save

root = Path(sys.argv[1])
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import stage8_reference as external

data = []
for row in csv.DictReader((root/"continuum.csv").open()):
    shape,s,rho = row["profile"],float(row["s"]),float(row["rho"])
    target = external.compare(s,rho,shape)
    measured = [float(row[key]) for key in ("C_L","C_R","gap","rms")]
    check(measured,target,1.e-10,1.e-9)
    data.append(dict(profile=shape,s=s,rho=rho,**dict(zip(
        ("L_error","R_error","gap_error","rms_error"),[v-r for v,r in zip(measured,target)]))))
save(root,"comparison",data)
