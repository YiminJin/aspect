"""Compare accepted midpoints and event landmarks in the two taper resolutions."""
import argparse
import csv
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from archive import directory, strips, SOURCES
from margins import HERE, ROOT, WORK, table, strip_metrics

OUT=HERE/'results'
METRICS=['V_seed','V_taper',*(f'V_at_{i}' for i in range(30,36)),
         'edge_0.01','edge_0.1','patch_net_norm','best_net_norm','patch_drive_norm','best_drive_norm','max_drive_norm']
TERMS=[f'{p}_{k}' for p in ('patch','best') for k in ('AT1','volume','faces','drive','net','drive_norm','net_norm')]

def write(name,rows,fields=None):
    path=OUT/name
    with path.with_suffix('.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(dict.fromkeys(k for r in rows for k in r)),extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    path.with_suffix('.tmp').replace(path)

def number(row,key):
    v=row.get(key)
    return float(v) if v not in ('',None) else np.nan

def load(coarse):
    steps={}
    if coarse:
        steps={int(r['step']):r for r in table(WORK/'archived-rates.csv')}
    labels=('history-early','history-late','coarse') if coarse else ('fine-original','fine','fine-late')
    for label in labels:
        folder=WORK/label
        if label.startswith('history') and not (folder/'verified.csv').is_file(): continue
        if not (folder/'margins.csv').is_file(): continue
        for record in table(folder/'margins.csv'):
            if record.get('max_drive_norm') is None: continue  # live incomplete append
            n=int(record['step'])
            if n in steps:
                assert abs(number(record,'mid_s')-number(steps[n],'mid_s'))<1e-14
                # Always preserve the archived event clock and observed strip rates.
                if coarse:
                    record.update(steps[n])
                else:
                    for key in ('V_seed','V_taper','patch_net_norm','best_net_norm'):
                        assert abs(number(record,key)-number(steps[n],key))<1e-9,(n,key)
            if 'V_abs_seed' not in record:
                native=table(strips(folder/'output',n))
                measures=strip_metrics(native,n,2*number(record,'mid_s')-number(record,'end_s'))
                for k in ('V_abs_seed','V_abs_taper','V_min_seed','V_min_taper'): record[k]=measures[k]
            record['raw']=str((folder/'output').relative_to(ROOT))
            steps[n]=record
    ordered=[steps[n] for n in sorted(steps)]
    if ordered: assert [int(r['step']) for r in ordered]==list(range(1,len(ordered)+1))
    return ordered

def historic_patch(rows):
    # Previously retained rows cover the whole physical patch, but only part of
    # the eligible region. Never promote an old regional minimum to the global one.
    folders=[p for p,_,_ in SOURCES[-4:-1]]
    folders+=list((ROOT/'build-granite-pulse/samples').glob('*/output'))
    full=ROOT/'build-granite-tip-diagnosis'
    for folder,glob,name in [(d,'tip-rows-*-r0.csv','tip-rows') for d in folders]+[
        (full/d/'output','tip-full-*-r0.csv','tip-full') for d in ('pre','incoming','shutdown')]:
        for path in folder.glob(glob):
            step=int(path.name.split('-')[2])
            if not (0<step<=3318): continue
            r=rows[step-1]
            if 'raw' in r or 'patch_net_norm' in r: continue
            if folder==SOURCES[-3][0] and step>2511: continue
            strip=strips(folder,step)
            if not strip.is_file(): continue
            with strip.open() as f:
                if abs(float(next(csv.DictReader(f))['time_s'])-number(r,'end_s'))>1e-14: continue
            fields=('AT1_J_m','gradient_faces_J_m','drive_J_m','residual_J_m') if name=='tip-rows' else ('AT1','gradient_faces','drive','net')
            sums=np.zeros(4)
            count=0
            for file in folder.glob(f'{name}-{step}-r*.csv'):
                for row in table(file):
                    if row['cell']=='57_2:22':
                        sums+=np.array([float(row[field]) for field in fields])
                        count+=1
            assert count==9 and abs(sums[0]-58.59375)<1e-9
            r.update(patch_AT1=sums[0],patch_grad_plus_faces=sums[1],patch_drive=sums[2],patch_net=sums[3],
                     patch_drive_norm=sums[2]/sums[0],patch_net_norm=sums[3]/sums[0],
                     patch_source=str(folder.relative_to(ROOT)))

    native=HERE.parent/'pulse-tip-diagnosis/native-3120.csv'
    sample=rows[3119]
    if 'patch_net_norm' not in sample and native.is_file():
        patch=[r for r in table(native) if r['cell']=='57_2:22']
        assert len(patch)==9
        base,drive,net=(sum(float(r[k]) for r in patch) for k in ('AT1_J_m','drive_J_m','net_J_m'))
        sample.update(patch_AT1=base,patch_drive=drive,patch_net=net,patch_grad_plus_faces=0.,
                      patch_drive_norm=drive/base,patch_net_norm=net/base,patch_source=str(native.relative_to(ROOT)))

def windows(rows,key):
    # The first/last quiet samples bound each episode which actually reaches 0.1.
    # An excursion that never reaches 0.1 remains present in the continuous tables.
    start=None
    for i,r in enumerate(rows):
        v=number(r,key)
        if v>=.01 and start is None: start=i
        if start is not None and (v<.01 or i==len(rows)-1):
            fast=[j for j in range(start,i+1) if number(rows[j],key)>=.1]
            if fast: yield start,i,fast[0],(i if v<.01 else None)
            start=None

def event_rows(mesh,rows):
    result=[]
    for region,speed in [('right taper','V_abs_taper'),('whole seed','V_abs_seed')]:
        previous_quiet=0
        for event,(start,end,fast,quiet) in enumerate(windows(rows,speed),1):
            def add(phase,index,covered=''):
                r=rows[index] if index is not None else {}
                result.append(dict(mesh=mesh,region=region,event=event,landmark=phase,
                                   window=('closed' if quiet is not None else 'open'),
                                   complete_margin_coverage=covered,step=r.get('step',''),
                                   midpoint_ms=1000*number(r,'mid_s') if r else '',
                                   slip_rate_m_s=r.get(speed,''),**{k:r.get(k,'') for k in TERMS+['max_drive_norm','best_cell','best_j','best_x_m','best_y_m','patch_grad_plus_faces','peak_drive_row_net_norm','peak_drive_row_AT1','peak_drive_row_volume','peak_drive_row_faces','peak_drive_row_drive','peak_drive_row_net','peak_drive_row_cell','peak_drive_row_j','peak_drive_row_x_m','peak_drive_row_y_m']}))
            if start>previous_quiet:
                trough=min(range(previous_quiet,start),key=lambda i:(number(rows[i],speed),-i))
                add('quiet minimum before acceleration',trough)
            else:
                add('quiet minimum before acceleration',None)
            add('before 0.01 onset',start-1 if start else None)
            add('first above 0.1',fast)
            add('peak slip rate',max(range(start,end+1),key=lambda i:number(rows[i],speed)))
            after=next((j for j in range(fast+1,end+1) if number(rows[j],speed)<.1),None)
            add('first below 0.1 after fast slip',after)
            for label,field,op in [('fixed patch maximum drive','patch_drive_norm',max),
                                   ('eligible maximum drive','max_drive_norm',max),
                                   ('fixed patch minimum margin','patch_net_norm',min),
                                   ('eligible minimum margin','best_net_norm',min)]:
                ids=[i for i in range(start,end+1) if np.isfinite(number(rows[i],field))]
                complete=len(ids)==end-start+1
                add(label,op(ids,key=lambda i:number(rows[i],field)) if complete else None,complete)
            rapid=[i for i in range(fast,end+1) if number(rows[i],speed)>=.1]
            for label,field in [('fixed patch maximum drive during rapid slip','patch_drive_norm'),
                                ('eligible maximum drive during rapid slip','max_drive_norm')]:
                complete=all(np.isfinite(number(rows[i],field)) for i in rapid)
                add(label,max(rapid,key=lambda i:number(rows[i],field)) if complete else None,complete)
            add('after subsidence below 0.01',quiet)
            if quiet is not None: previous_quiet=quiet
            if quiet is None: add('last observed tail',end)
    return result

def stations(rows,mesh):
    if not rows: return []
    return [dict(mesh=mesh,x_m=(k+.5)*.03125,step=(r:=max(rows,key=lambda a:number(a,f'V_at_{k}')))['step'],
                 midpoint_ms=1000*number(r,'mid_s'),max_rate_m_s=r[f'V_at_{k}']) for k in range(30,36)]

def closest(rows,mesh):
    out=[]
    for level in (.01,.1):
        key=f'edge_{level}'
        active=[r for r in rows if np.isfinite(number(r,key))]
        if not active: continue
        r=max(active,key=lambda s:number(s,key))
        out.append(dict(mesh=mesh,threshold_m_s=level,step=r['step'],midpoint_ms=1000*number(r,'mid_s'),
                        edge_m=r[key],distance_to_seed_tip_mm=1000*(1.125-number(r,key)),
                        **{k:r.get(k,'') for k in METRICS if k!=key}))
        n=int(r['step'])
        source=directory(n) if mesh=='four strips' and n<=3318 else ROOT/r['raw']
        native=table(strips(source,n))
        i=max(i for i,s in enumerate(native) if int(s['formed']) and float(s['xi'])>.609375 and float(s['V'])>=level)
        row=out[-1]
        row.update(inside_station_m=native[i]['xi'],inside_rate_m_s=native[i]['V'])
        if i+1<len(native) and int(native[i+1]['formed']):
            row.update(outside_station_m=native[i+1]['xi'],outside_rate_m_s=native[i+1]['V'])
        else:
            row.update(outside_station_m='',outside_rate_m_s='')
        dst=OUT/'closest'/f'{mesh.split()[0]}-{level}'
        dst.mkdir(parents=True,exist_ok=True)
        # Keep manifests so an interim earlier closest frame cannot be mistaken for the current one.
        files=[strips(source,n),*sorted(source.glob(f'granite-phase-{n:04}-r*.csv'))]
        if 'raw' in r: files.extend(sorted((ROOT/r['raw']).glob(f'margin-{n}-r*.csv')))
        paths=[str(f.relative_to(ROOT)) for f in files]
        (dst/'sources.txt').write_text('\n'.join(paths)+'\n')
        snap=dst/str(n)
        snap.mkdir(exist_ok=True)
        for f in files: shutil.copyfile(f,snap/f.name)
    return out

def matched(rows,t):
    times=[number(r,'mid_s') for r in rows]
    j=int(np.searchsorted(times,t))
    if j<len(times) and times[j]==t: i=j
    elif j==0 or j==len(times): return {}
    else: i=j-1
    f=(t-times[i])/(times[j]-times[i]) if i!=j else 0.
    r={'left_step':rows[i]['step'],'right_step':rows[j]['step']}
    for k in METRICS:
        a,b=number(rows[i],k),number(rows[j],k)
        r[k]=(1-f)*a+f*b if np.isfinite(a+b) else ''
    return r

def plots(series):
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,constrained_layout=True)
    onset=min([99.7]+[1000*number(r,'mid_s')-.03 for rows in series.values() for r in rows if number(r,'V_seed')>=.01])
    for (mesh,rows),color in zip(series.items(),('#126a75','#bd5627')):
        if not rows: continue
        times=np.array([1000*number(r,'mid_s') for r in rows])
        late=times>=onset
        def draw(ax,key,style='-',label=mesh):
            y=np.array([number(r,key) for r in rows])
            finite=late & np.isfinite(y)
            if not finite.any(): return
            ax.plot(times[late],y[late],style,lw=1.4,c=color,label=label)
            isolated=finite & ~np.r_[False,finite[:-1]] & ~np.r_[finite[1:],False]
            if isolated.any(): ax.scatter(times[isolated],y[isolated],s=10,color=color)
            if key=='edge_0.01':
                i=np.nanargmax(np.where(finite,y,np.nan))
                ax.scatter(times[i],y[i],s=24,color=color)
        draw(axes[0,0],'edge_0.01')
        draw(axes[0,1],'V_at_31','-',mesh+', x = 0.984375 m')
        draw(axes[0,1],'V_at_32','--',mesh+', x = 1.015625 m')
        draw(axes[1,0],'patch_net_norm')
        draw(axes[1,1],'best_net_norm')
    axes[0,0].axhline(1.,c='.45',ls=':',label='Taper begins')
    axes[0,0].set(ylabel='Right 0.01 m/s crossing (m)')
    axes[0,1].axhline(.01,c='.45',ls=':')
    axes[0,1].set(yscale='log',ylabel='Slip rate at fixed stations (m/s)')
    for ax,title in zip(axes[1],['Fixed 31.25 mm square','Most favorable eligible row']):
        ax.set(title=title,ylabel='Residual / AT1 cost',xlabel='Physical midpoint (ms)')
        if ax.get_ylim()[0]<.1: ax.axhline(0,c='.45',ls=':',lw=.9)
    for ax in axes.flat:
        ax.ticklabel_format(axis='x',style='plain',useOffset=False)
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
        ax.grid(alpha=.18)
    fig.savefig(OUT/'taper-resolution.png',dpi=170)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    series={'four strips':load(True),'eight strips':load(False)}
    historic_patch(series['four strips'])
    for mesh,rows in series.items():
        if not rows: continue
        if args.final:
            assert abs(number(rows[-1],'end_s')-.10035)<2e-14
            assert all('raw' in r for r in rows),mesh
            from checks import inspect
            for row in rows: inspect(row,mesh)
        write(mesh.split()[0]+'-history.csv',rows)
    if args.final:
        import json
        from checks import archived_cross_check
        from initial import check,recovery_overlap
        assert all(series.values())
        from weak_form import check as check_terms
        checks={'initial':check(), 'refined_recovery_overlap':recovery_overlap(), 'coarse_nonconstant_taper_cell':check_terms(), 'fine_nonconstant_taper_cell':check_terms(WORK/'fine/output',.015625), 'old_rows_checked_and_max_error_J_m':archived_cross_check(series['four strips'])}
        (OUT/'validation.json').write_text(json.dumps(checks,indent=2)+'\n')
    events=[r for mesh,rows in series.items() for r in event_rows(mesh,rows)]
    write('events.csv',events)
    points=[r for mesh,rows in series.items() for r in closest(rows,mesh)]
    write('closest.csv',points)
    damage=[]
    for mesh,rows in series.items():
        for group in ('patch','best'):
            key=group+'_net_norm'
            observed=[r for r in rows if np.isfinite(number(r,key))]
            if not observed: continue
            peak=min(observed,key=lambda r:number(r,key))
            damage.append(dict(mesh=mesh,test=group,observed_steps=len(observed),total_steps=len(rows),
                               step=peak['step'],midpoint_ms=1000*number(peak,'mid_s'),margin=peak[key],
                               **{k:peak.get(k,'') for k in TERMS+['best_cell','best_j','best_x_m','best_y_m']}))
    write('closest-damage.csv',damage)
    write('stations.csv',[r for mesh,rows in series.items() for r in stations(rows,mesh)])
    times=set()
    times.update([.1,.1001,.1002,.1003,.100325])
    times.update(float(p['midpoint_ms'])*.001 for p in points)
    if all(series.values()):
        times.add(min(number(rows[-1],'mid_s') for rows in series.values()))
    pairs=[]
    for t in sorted(times):
        pair={mesh:matched(rows,t) for mesh,rows in series.items()}
        if all(pair.values()):
            pairs.extend(dict(clock_ms=1000*t,mesh=mesh,**row) for mesh,row in pair.items())
    write('matched-clocks.csv',pairs,['clock_ms','mesh','left_step','right_step',*METRICS])
    plots(series)
    from report import make
    make(args.final)
    print([(k,len(v),v[-1]['end_s'] if v else None) for k,v in series.items()])

if __name__=='__main__':
    main()
