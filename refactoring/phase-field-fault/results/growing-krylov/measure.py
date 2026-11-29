"""Extract accepted-step timings, owned RSS and nine-strip rates from fresh ordinary runs."""
import argparse
import csv
from pathlib import Path
import re


def measure(runs, dest):
    summary = []
    speeds = []
    for run in runs:
        output = run/'output'
        clock = None
        number = {}
        step_time = {}
        for row in csv.DictReader((run/'timing.csv').open()):
            text = row['operation']
            if text.startswith('Number of active cells:'):
                cells = int(text.split(':')[1].split()[0].replace(',',''))
            elif text.startswith('*** Timestep'):
                clock = int(text.split()[2].rstrip(':'))
                start = float(row['elapsed_s'])
            elif text.startswith('Growing fault native') and clock:
                step_time[clock] = float(row['elapsed_s']) - start
                number[clock] = cells
        log = (run/'log').read_text()
        for step, duration in step_time.items():
            tag = f'{step:04}'
            ledger = next(csv.DictReader((output/f'balance-{tag}.csv').open()))
            strips = list(csv.DictReader((output/f'sections-{tag}.csv').open()))
            usage = [int(f.read_text().split()[0]) for f in sorted(output.glob(f'memory-{tag}-r*.txt'))]
            sublog = re.split(rf'\*\*\* Timestep {step}:',log)[1].split('*** Timestep')[0]
            layout = re.search(r'bordered size (\d+), MPI ranks (\d+)',sublog)
            krylov = 'Growing fault midpoint linear solver: distributed Krylov' in sublog
            reports = re.findall(r'Growing FGMRES iterations (\d+), active-set passes (\d+), maximum true relative residual ([\de.+-]+).*?, setup ([\de.+-]+) s, solve ([\de.+-]+) s',sublog)
            if not krylov:
                reports = re.findall(r'Growing UMFPACK factorizations (\d+), active-set passes (\d+), maximum true relative residual ([\de.+-]+).*?, setup ([\de.+-]+) s, solve ([\de.+-]+) s',sublog)
            final_direct = re.findall(r'final condensed free residual ([\de.+-]+)', sublog)
            summary.append([run.name,step,ledger['time'],number[step],len(strips),
                            layout[1] if layout else '',len(usage),'Krylov' if krylov else 'direct',
                            ledger['iterations'],sum(int(r[0]) for r in reports) if krylov else 0,
                            sum(int(r[1]) for r in reports),
                            max((float(r[2]) for r in reports),default=''),
                            max(map(float,final_direct),default=''),
                            sum(float(r[3]) for r in reports) if reports else '',
                            sum(float(r[4]) for r in reports) if reports else '',
                            duration,*usage, *([''] if len(usage)==1 else [])])
            if len(strips)==9 and number[step]==32:
                for strip in strips:
                    speeds.append([run.name,step,ledger['time'],strip['section'],strip['xi'],strip['V']])
    for name,header,data in [
        ('steps.csv','run step time_s cells strips bordered_size ranks solver Newton Krylov_iterations passes max_true_relative max_returned_condensed_direct setup_s linear_s step_s rank0_KiB rank1_KiB',summary),
        ('rates.csv','run step time_s strip xi_m V_m_s',speeds)]:
        with (dest/name).open('w') as stream:
            writer=csv.writer(stream,lineterminator='\n')
            writer.writerow(header.split())
            writer.writerows(data)


def figure(dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = list(csv.DictReader((dest/'rates.csv').open()))
    stats = list(csv.DictReader((dest/'steps.csv').open()))
    fig,(left,right)=plt.subplots(1,2,figsize=(8.0,3.35),constrained_layout=True)
    for step,color in [(1,'#357699'),(2,'#93702f'),(3,'#6c4878')]:
        for run in ('direct-r2','krylov-r2'):
            frame = [r for r in data if r['run']==run and int(r['step'])==step]
            if not frame:
                raise ValueError(f'Missing {run} step {step}')
            is_direct = run=='direct-r2'
            left.plot([float(r['xi_m']) for r in frame],[1e3*float(r['V_m_s']) for r in frame],
                      color=color,linestyle='-' if is_direct else 'none', marker=None if is_direct else 'o',
                      fillstyle='none',markersize=4, label=f'{step*5} ms' if is_direct else None)
    left.set(xlabel='Strip station (m)',ylabel='Signed slip rate (mm/s)')
    left.legend()
    measured = {'direct-r2', 'krylov-r2', 'direct16', 'krylov16', 'granite-direct', 'granite-auto'}
    sizes = sorted({int(r['bordered_size']) for r in stats if r['run'] in measured})
    for run,color in [('direct','#357699'),('Krylov','#ae5225')]:
        points=[r for r in stats if r['run'] in measured and r['solver']==run and int(r['step'])==1]
        right.scatter([int(r['bordered_size']) for r in points],[float(r['step_s']) for r in points],
                      label=run,color=color)
    right.set(xlabel='Bordered unknowns',ylabel='First accepted step (wall s)',xscale='log',yscale='log')
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    right.set_xticks(sizes, labels=[f'{n:,}' for n in sizes])
    right.xaxis.set_minor_formatter(NullFormatter())
    ymin,ymax=right.get_ylim()
    ticks=[t for t in (0.5,1,2,5,10,20,50,100,200,500) if ymin<=t<=ymax]
    right.set_yticks(ticks)
    right.yaxis.set_major_formatter(ScalarFormatter())
    right.yaxis.set_minor_formatter(NullFormatter())
    right.legend()
    fig.savefig(dest/'solver-comparison.png',dpi=180)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path,nargs='*')
    args=parser.parse_args()
    destination=Path(__file__).resolve().parent
    if args.runs:
        measure(args.runs,destination)
    figure(destination)
