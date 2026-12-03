"""Audit raw eligible rows and phase support for each material publication."""
import csv
from archive import directory
from margins import ROOT, table

def inspect(row,mesh):
    step=int(row['step'])
    folder=ROOT/row['raw']
    # For the historical member, the published phase always comes from stock.
    native=directory(step) if mesh=='four strips' and step<=3318 else folder
    candidates=[]
    patch=[]
    for rank in range(4):
        for r in table(folder/f'margin-{step}-r{rank}.csv'):
            if int(r['eligible']): candidates.append(r)
            if int(r['patch']): patch.append(r)
    assert len(candidates)==int(row['eligible_rows'])
    assert len(patch)==(9 if mesh=='four strips' else 36)
    base=float(row['patch_AT1'])
    row['patch_net_per_volume_J_m3']=float(row['patch_net'])*60000/base
    for prefix in ('patch','best'):
        for term in ('volume','faces'):
            if row[prefix+'_AT1']!='':
                row[prefix+'_'+term+'_norm']=float(row[prefix+'_'+term])/float(row[prefix+'_AT1'])
    if candidates:
        best=min(candidates,key=lambda r:float(r['normalized']))
        gain=max(candidates,key=lambda r:float(r['drive'])/float(r['AT1']))
        for prefix,r in [('best',best),('peak_drive_row',gain)]:
            j=int(r['j'])
            row[prefix+'_x_m']=float(r['x0'])+(1+j%3)*float(r['hx'])/4
            row[prefix+'_y_m']=float(r['y0'])+(1+j//3)*float(r['hy'])/4
            for k in ('lower','stage','upper','AT1','volume','faces','drive','net','cell','j'):
                row[prefix+'_'+k]=r[k]
            row[prefix+'_net_norm']=float(r['net'])/float(r['AT1'])
        assert abs(float(row['max_drive_norm'])-float(gain['drive'])/float(gain['AT1']))<1e-12
        at_bound=[float(r['normalized']) for r in candidates
                  if abs(float(r['stage'])-float(r['lower']))<1e-12]
        row['negative_lower_bound_rows']=sum(v< -1e-8 for v in at_bound)
    bounds=[]
    for f in native.glob(f'granite-phase-{step:04}-r*.csv'):
        with f.open() as stream:
            reader=csv.reader(stream)
            next(reader)
            bounds.extend(max(abs(float(c)) for c in r[4:]) for r in reader if float(r[0])>=1.125)
    row['ahead_phase_abs_bound']=max(bounds,default=0.)
    # The compact phase observer exports all nonzero cells. Missing cells are zero.
    assert any(native.glob(f'granite-phase-{step:04}-r*.csv'))

def archived_cross_check(rows):
    # The older observer independently assembled the complete first-strip region.
    maximum=0.
    count=0
    for case in ('pre','incoming','shutdown'):
        folder=ROOT/'build-granite-tip-diagnosis'/case/'output'
        for f in folder.glob('tip-full-*-r0.csv'):
            step=int(f.stem.split('-')[2])
            old={(r['cell'],int(r['local'])):r for path in folder.glob(f'tip-full-{step}-r*.csv') for r in table(path)}
            if not old or 'raw' not in rows[step-1]: continue
            raw=ROOT/rows[step-1]['raw']
            now={(r['cell'],int(r['j'])):r for path in raw.glob(f'margin-{step}-r*.csv') for r in table(path) if int(r['first'])}
            assert old.keys()==now.keys()
            for key,r in old.items():
                n=now[key]
                for term in ('AT1','drive','net','gradient_faces'):
                    v=float(n['volume'])+float(n['faces']) if term=='gradient_faces' else float(n[term])
                    maximum=max(maximum,abs(v-float(r[term])))
                count+=1
    assert count and maximum<2e-6,(count,maximum)
    return count,maximum

def startup_and_extension():
    import json
    from initial import check, recovery_overlap
    from margins import HERE, WORK
    from weak_form import check as independent_terms
    rows=table(WORK/'coarse/margins.csv')
    for row in rows:
        row['raw']=str((WORK/'coarse/output').relative_to(ROOT))
        inspect(row,'four strips')
    extension=dict(accepted_extension_steps=len(rows),
                   maximum_phase_bound_ahead=max(r['ahead_phase_abs_bound'] for r in rows),
                   min_formed=min(int(r['formed']) for r in rows),
                   max_formed=max(int(r['formed']) for r in rows),
                   negative_lower_bound_rows=sum(r['negative_lower_bound_rows'] for r in rows),
                   max_abs_patch_or_best_gradient_J_m=max(abs(float(r[k])) for r in rows for k in ('patch_volume','best_volume')),
                   max_abs_patch_or_best_faces_J_m=max(abs(float(r[k])) for r in rows for k in ('patch_faces','best_faces')))
    data=dict(initial=check(),coarse_extension=extension,fine_nonconstant_taper_cell=independent_terms(WORK/'fine/output',.015625),
              refined_recovery_overlap=recovery_overlap())
    (HERE/'results/startup-and-extension-checks.json').write_text(json.dumps(data,indent=2)+'\n')
    return data

if __name__=='__main__':
    print(startup_and_extension())
