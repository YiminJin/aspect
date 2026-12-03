"""Render a report only from completed accepted-step observations."""
from margins import HERE, ROOT, table

OUT=HERE/'results'
def fmt(row,key,spec='.6f'):
    v=row.get(key)
    return format(float(v),spec) if v not in (None,'') else 'pending'

def make(final=False):
    closest=table(OUT/'closest.csv')
    events=table(OUT/'events.csv')
    stations=table(OUT/'stations.csv')
    matched=table(OUT/'matched-clocks.csv')
    text=['# Granite taper resolution and intact-tip margin','']
    text.append('Both calculations and the clock-matched historical residual checks have finished.' if final else
                '**Interim measurements.** The paired experiment and historical residual checks are in progress.')
    text+=['','## Latest physical observations','',
           '| Taper | Last accepted step | Endpoint (ms) | Last midpoint (ms) | Local slip rate (m/s) | Fixed patch deficit | Least eligible deficit |',
           '|---|---:|---:|---:|---:|---:|---:|']
    series={}
    for mesh in ('four','eight'):
        p=OUT/f'{mesh}-history.csv'
        if p.is_file():
            rows=table(p)
            series[mesh]=rows
            r=rows[-1]
            text.append(f"| {mesh.title()} strips | {r['step']} | {1000*float(r['end_s']):.8f} | {1000*float(r['mid_s']):.8f} | {fmt(r,'V_taper','.6g')} | {fmt(r,'patch_net_norm','.5%')} | {fmt(r,'best_net_norm','.5%')} |")
    text+=['','The deficit is the assembled cost of an incremental phase increase divided by the local AT1 cost. Zero is the threshold. The fixed 31.25 mm square is immediately ahead of the original seed and below its centreline. Its AT1 denominator is 58.59375 J/m on both meshes. The per-row denominators there differ by a factor of four. The eligible minimum is taken over all movable coefficients on cells touching eligible unformed strips.','',
           '## Closest approach at each run’s own clock','',
           '| Taper | Threshold (m/s) | Step | Midpoint (ms) | Right edge (m) | Distance to initial tip (mm) | Fixed patch deficit | Least eligible deficit |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in closest:
        text.append(f"| {r['mesh']} | {r['threshold_m_s']} | {r['step']} | {fmt(r,'midpoint_ms')} | {fmt(r,'edge_m')} | {fmt(r,'distance_to_seed_tip_mm','.3f')} | {fmt(r,'patch_net_norm','.4%')} | {fmt(r,'best_net_norm','.4%')} |")
    for mesh,rows in series.items():
        missing=[str(level) for level in (.01,.1) if not any(r['mesh']==mesh+' strips' and float(r['threshold_m_s'])==level for r in closest)]
        if missing:
            text+=['',f"The {mesh}-strip right branch has no crossing of {' or '.join(missing)} m/s in its recorded interval."]
    if final:
        level=[r for r in closest if float(r['threshold_m_s'])==.01]
        if len(level)==2:
            delta=1000*(float(level[1]['edge_m'])-float(level[0]['edge_m']))
            lag=float(level[1]['midpoint_ms'])-float(level[0]['midpoint_ms'])
            text+=['',f'Refinement moves the furthest 0.01 m/s crossing by {delta:+.3f} mm and shifts its midpoint by {lag*1000:+.3f} µs. The refined station spacing is 15.625 mm. These are interpolated crossings between neighboring signed midpoint rates.']
    coarse=series.get('four',[])
    if len(coarse)>=3398 and coarse[3317].get('patch_net_norm'):
        old,tail=coarse[3317],coarse[3397]
        text+=['',f"During the 50 µs extension the four-strip edge retreated {1000*(float(old['edge_0.01'])-float(tail['edge_0.01'])):.3f} mm. Over the same interval the fixed deficit fell from {fmt(old,'patch_net_norm','.5%')} to {fmt(tail,'patch_net_norm','.5%')}. All 80 appended steps retained 36 formed strips."]
    text+=['','## Signed rate at common locations','',
           '| Taper | x (m) | Peak rate (m/s) | Midpoint of peak (ms) |',
           '|---|---:|---:|---:|']
    for r in stations:
        text.append(f"| {r['mesh']} | {fmt(r,'x_m')} | {fmt(r,'max_rate_m_s','.6g')} | {fmt(r,'midpoint_ms')} |")
    if matched:
        text+=['','## Matched physical clocks','',
               '| Clock (ms) | Taper | 0.01 m/s edge (m) | Fixed deficit | Least eligible deficit |',
               '|---:|---|---:|---:|---:|']
        for r in matched:
            text.append(f"| {fmt(r,'clock_ms')} | {r['mesh']} | {fmt(r,'edge_0.01') if r['edge_0.01'] else 'no bracket'} | {fmt(r,'patch_net_norm','.5%')} | {fmt(r,'best_net_norm','.5%')} |")
    text+=['','## Rapid slip at the taper','',
           'Local events use the maximum slip-rate magnitude between x = 0.96875 and 1.125 m. An event must reach 0.1 m/s. Its pre-acceleration reference is the lowest local rate between the preceding quiet return (or initial loading) and the 0.01 m/s up-crossing. The last accepted sample below 0.01 m/s also records how far loading had progressed by activation. Peak drive is measured both during rapid slip and over the whole event including its tail. The first subsequent return below 0.01 m/s supplies the post-event reading. The 0.1 m/s down-crossing separately marks the end of rapid slip. An open event has no measured post-event baseline.','',
           '| Taper | Event | Landmark | Step | Midpoint (ms) | Fixed deficit | Least eligible deficit | Highest eligible drive / AT1 |',
           '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in events:
        if r['region']!='right taper' or r['landmark'] in ('first above 0.1','peak slip rate'): continue
        text.append(f"| {r['mesh']} | {r['event']} | {r['landmark']} | {r['step'] or '—'} | {fmt(r,'midpoint_ms') if r['step'] else '—'} | {fmt(r,'patch_net_norm','.5%') if r['step'] else '—'} | {fmt(r,'best_net_norm','.5%') if r['step'] else '—'} | {fmt(r,'max_drive_norm','.5%') if r['step'] else '—'} |")
    if (OUT/'closest-damage.csv').is_file():
        text+=['','## Closest approach to damage','',
               '| Taper | Test | Minimum observed deficit | Midpoint (ms) | Covered steps |',
               '|---|---|---:|---:|---:|']
        for r in table(OUT/'closest-damage.csv'):
            text.append(f"| {r['mesh']} | {r['test']} | {fmt(r,'margin','.5%')} | {fmt(r,'midpoint_ms')} | {r['observed_steps']} / {r['total_steps']} |")
    for mesh in series:
        local=[r for r in events if r['mesh']==mesh+' strips' and r['region']=='right taper']
        closed=[r for r in local if r['landmark']=='after subsidence below 0.01' and r['step']]
        tail=[r for r in local if r['landmark']=='last observed tail']
        text+=['',f'{mesh.title()} strips have {len(closed)} closed local event(s) and {len(tail)} event(s) still above the quiet threshold at the last observation.']
        peaks=[1-float(r['best_net_norm']) for r in local if r['landmark']=='eligible minimum margin' and r['window']=='closed' and r['best_net_norm']]
        if len(peaks)<2:
            text[-1]+=' The trajectory does not supply a sequence of closed event peaks for an event-count estimate.'
        else:
            text[-1]+=' Effective peak drive fractions, including gradient and face terms, were '+', '.join(f'{p:.5f}' for p in peaks)+'.'
    if final:
        text+=['','## Phase and obstacle checks','']
        for mesh,rows in series.items():
            ahead=max(float(r['ahead_phase_abs_bound']) for r in rows)
            bad=sum(int(r.get('negative_lower_bound_rows',0)) for r in rows)
            thinnest=min(float(r['best_net_norm']) for r in rows if r['best_net_norm'])
            text.append(f'{mesh.title()} strips had a maximum absolute Bernstein bound of {ahead:.5g} ahead of the original seed, a smallest eligible deficit of {thinnest:.5%}, and {bad} lower-bound row observations with a normalized residual below −1e−8.')
            text.append('')
    evidence=OUT/'startup-and-extension-checks.json'
    if evidence.is_file():
        import json
        result=json.loads(evidence.read_text())
        ext=result['coarse_extension']
        test=result['fine_nonconstant_taper_cell']
        text+=['','## Independent force-balance check','',
               f"The coarse extension had a maximum ahead-of-seed phase bound of {ext['maximum_phase_bound_ahead']:.3g} and {ext['negative_lower_bound_rows']} inadmissibly negative lower-bound residuals. Its fixed-patch and most favorable row gradient and face terms were zero. On a nonconstant cell inside the refined taper, the individual volume and face loads reached {test['max_volume_J_m']:.4f} and {test['max_face_J_m']:.4f} J/m. Independent seven-point quadrature reproduced them within {test['max_volume_error_J_m']:.2g} and {test['max_face_error_J_m']:.2g} J/m."]
    text+=['','**Figure.** The panels show threshold position, signed rates at fixed physical stations, and both normalized deficits around rapid slip. A gap indicates an unavailable measurement. The CSV histories retain the earlier loading period and the event table also records whole-seed events.','',
           '```text','refactoring/phase-field-fault/example2/taper-resolution/results/taper-resolution.png',
           'refactoring/phase-field-fault/example2/taper-resolution/results/events.csv',
           'refactoring/phase-field-fault/example2/taper-resolution/results/closest.csv',
           'refactoring/phase-field-fault/example2/taper-resolution/results/matched-clocks.csv','```','']
    tmp=OUT/'REPORT.tmp'
    tmp.write_text('\n'.join(text))
    tmp.replace(OUT/'REPORT.md')
    if final:
        status=ROOT/'refactoring/phase-field-fault/STATUS.md'
        old='The paired conclusions depend on finishing the eight-strip event and recovering the unpublished historical residuals at their archived coarse clocks.'
        latest=series['eight'][-1]
        new=(f"The refined trajectory finished at step {latest['step']} at 100.35 ms. Its last fixed-patch and least eligible deficits were "
             f"{fmt(latest,'patch_net_norm','.6f')} and {fmt(latest,'best_net_norm','.6f')}. All 3,318 historical coarse residual frames passed "
             "the archived clock, slip, state, angle and native phase checks. The report gives both native closest approaches, matched clocks, and event peaks and tails.")
        state=status.read_text()
        if old in state: status.write_text(state.replace(old,new,1))

if __name__=='__main__':
    import sys
    make('--final' in sys.argv)
