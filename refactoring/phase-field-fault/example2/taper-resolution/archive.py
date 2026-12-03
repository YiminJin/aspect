"""Read the published coarse trajectory, including its accepted branch at restarts."""
import csv
import re
from margins import ROOT, WORK, strip_metrics, table

EARLY=ROOT/'build-growing-friction/granite'
FRONT=ROOT/'build-granite-pulse-front'
SOURCES=[
    (EARLY/'newton-1250/output',0,31),
    (EARLY/'parent-50/output',32,52),
    (EARLY/'accelerating-newton/output',53,207),
    (ROOT/'build-granite-pulse/production/output',208,1559),
    (FRONT/'stage1/output',1560,2496),
    (FRONT/'stage2/output',2497,2511),
    (FRONT/'stage2-from-2511/output',2512,2583),
    (FRONT/'stage3-warm-from-2583/output',2584,3318)]

def directory(step):
    return next(folder for folder,lo,hi in SOURCES if lo<=step<=hi)

def strips(folder,step):
    return folder/f'granite-strips-{step:04}.csv'

def accepted():
    times=[]
    for folder,lo,hi in SOURCES:
        for step in range(lo,hi+1):
            rows=table(strips(folder,step))
            assert [int(r['section']) for r in rows]==list(range(48))
            assert all(float(r['xi'])==(i+.5)*.03125 for i,r in enumerate(rows))
            t=float(rows[0]['time_s'])
            assert all(float(r['time_s'])==t for r in rows)
            if step:
                assert t>times[-1]
                yield strip_metrics(rows,step,times[-1])
            times.append(t)

def recorded_times():
    # The archive printed dt with 17 significant digits. The endpoint difference
    # can differ in the last few bits following a retry or a terminating step.
    durations={}
    for folder,lo,hi in SOURCES:
        for log in [folder/'log.txt',*sorted(folder.parent.glob('*.log')),
                    *sorted(folder.parent.glob('*.stdout'))]:
            if not log.is_file(): continue
            with log.open(errors='replace') as f:
                for line in f:
                    match=re.match(r'Fault timestep at ([^ ]+) s: dt=([^ ]+)',line)
                    if match:
                        t,dt=map(float,match.groups())
                        durations[t]=dt
    return durations

def prepare():
    rows=list(accepted())
    assert len(rows)==3318 and rows[-1]['end_s']==.1003
    with (WORK/'archived-rates.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    durations=recorded_times()
    last=0.
    with (WORK/'coarse-clocks.txt').open('w') as f:
        for row in rows:
            end=row['end_s']
            dt=durations.get(end,end-last)
            assert abs(dt-(end-last))<1e-15,(row['step'],dt,end-last)
            f.write(f"{row['step']} {end:.17g} {dt:.17g}\n")
            last=end
    print('Accepted coarse clocks',len(rows),'exact logged durations',sum(r['end_s'] in durations for r in rows))

if __name__=='__main__':
    prepare()
