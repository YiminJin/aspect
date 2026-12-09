"""Compare matched-layout dashpot exports, retries and native restart in fresh directories."""
import argparse
import filecmp
from pathlib import Path
import csv

p = argparse.ArgumentParser(description=__doc__)
for arg in ['parent_serial','parent_mpi','candidate','report']:
    p.add_argument(arg,type=Path)
a=p.parse_args()
a.report.mkdir(exist_ok=True,parents=True)
rows=[]
for case in ['static','moving','static-2','moving-2','retry']:
    two=case.endswith('-2')
    current=a.candidate/case
    assert 'Target strip width' not in (current/'case.prm').read_text()
    ref=(a.parent_mpi if two else a.parent_serial)/case
    if case=='retry':
        ref=a.candidate/'static'
        assert (current/'log').read_text().count('Repeating the current time step')==1
    for f in sorted((ref/'output').glob('*.csv')):
        target=current/'output'/f.name
        assert filecmp.cmp(f,target,shallow=False),(case,f.name)
        rows.append([case,f.name,f.stat().st_size])
for name in ['nodes-2.csv','points-0002-r0.csv','fields-0002-r0.csv','balance-0002.csv']:
    f=a.candidate/'clean-two/output'/name
    assert filecmp.cmp(f,a.candidate/'continue/output'/name,shallow=False),name
    rows.append(['continued',name,f.stat().st_size])
with (a.report/'matched-exports.csv').open('w') as out:
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow(['case','identical_export','bytes'])
    writer.writerows(rows)
print(len(rows),'identical exports')
