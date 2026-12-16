"""Compare unconstrained local and assembled rows with clipped physical cells."""
from pathlib import Path
from time import process_time
import csv
import sys
import numpy as np
from cases import layouts, rules, costs, table, controls as reduced_cases
from geometry import L, B, nodes, scatter, triangles, events, panels, normal, patch


def relative(delta, reference):
    return np.linalg.norm(delta)/np.linalg.norm(reference)


def patch_study(root):
    directory = root/"patch"
    timings = costs(directory)
    data, pilot = [], []
    for b in layouts():
        start = process_time()
        low = patch(b,*triangles(b,5))
        high = patch(b,*triangles(b,7))
        polygon_s = process_time()-start
        xy = nodes(b)
        x,y = xy.T
        t,n = b.frame
        fields = dict(translation=np.ones_like(xy),rotation=np.column_stack([-y,x]),
                      affine=(xy@n)[:,None]*t,smooth=np.column_stack([x*y+x*x,y**2-x]),
                      alternating=np.sin(1.31+np.arange(xy.size).reshape(xy.shape))*(
                          (-1.)**np.rint(2*b.n*(x+y)))[:,None])
        for tag,count in rules(b).items():
            name = b.name+"-"+tag
            cost = timings[name]
            local = np.loadtxt(directory/(name+".local")).reshape(high.shape)
            glob = np.loadtxt(directory/(name+".rows"))[:,:xy.size].reshape(2,-1,2)
            knots = np.linspace(-L,L,count+1) if count else events(b)
            s,ds = panels(knots,4)
            ray,cells,points,dr = normal(b,s)
            area = dr*ds[ray]
            assert min(area)>0 and len(area)==cost["points"] and len(ds)==cost["cuts"],name
            alternate = patch(b,cells,points,area)
            for k,kind in enumerate(("load","bilinear")):
                reference = scatter(b,high[k])
                defect = glob[k]-reference
                i,d = np.unravel_index(np.argmax(abs(defect)),defect.shape)
                cell,row = np.unravel_index(np.argmax(abs(local[k]-high[k])),high[k].shape)
                result = dict(case=name,n=b.n,angle=b.angle,shift=b.shift,rule=tag,test=kind,
                              polygon_s=polygon_s,**cost,polygons_delta=relative(low[k]-high[k],high[k]),
                              local_relative=relative(local[k]-high[k],high[k]),
                              relative=relative(defect,reference),worst_x=x[i],worst_y=y[i],component=d,
                              signed_max=defect[i,d],reference=reference[i,d],cell=cell,local_row=row,
                              local_max=np.max(abs(local[k]-high[k])),
                              scatter_max=np.max(abs(glob[k]-scatter(b,local[k]))),
                              same_rule=relative(local[k]-alternate[k],alternate[k]),
                              area=area.sum(),area_defect=area.sum()-4*L*B,
                              moment_x=area@points[:,0]-4*L*B*b.origin[0],
                              moment_y=area@points[:,1]-4*L*B*b.origin[1])
                for field,v in fields.items():
                    result[field] = np.sum(glob[k]*v)
                    result[field+"_error"] = np.sum(defect*v)
                data.append(result)
                assert result["scatter_max"]<5.e-13 and result["same_rule"]<2.e-11,name
                if not count:
                    assert max(result["relative"],result["local_relative"])<1.e-11,result
                assert max(abs(result[v]) for v in ("translation","rotation","area_defect","moment_x","moment_y"))<1.e-12
                if k==0:
                    assert abs(result["affine"]-4*L*B*(1-.2/3))<1.e-12
        print(b.name,data[-2]["relative"],data[-2]["points"],flush=True)
    out = root/"measure"
    table(out/"patch.csv",data)
    supplied = root/"supplied.csv"
    if supplied.exists():
        for entry in csv.DictReader(supplied.open()):
            for tag,key in (("uniform","base"),("matched","uniform"),("fitted","split")):
                b = next(row for row in data if row["test"]=="load" and row["n"]==int(entry["N"])
                         and row["angle"]==float(entry["angle"]) and row["shift"]==int(float(entry["shift_x_cells"])>0)
                         and row["rule"]==tag)
                assert b["points"]==int(entry[key+"_points"])
                pilot.append(dict(case=b["case"],points=b["points"],cpp=b["relative"],
                                     pilot=float(entry[key+"_rel_error"]),
                                     difference=b["relative"]-float(entry[key+"_rel_error"])))
        assert len(pilot)==72 and max(abs(v["difference"]) for v in pilot)<1.e-9
        table(out/"pilot.csv",pilot)


def check_reduced(root):
    directory = root/"controls"
    timing = costs(directory)
    rows = []
    for b,count,order in reduced_cases():
        name = b.name+f"-Q{order}"
        s,ds = panels(np.array([-L,L]) if count else events(b),order)
        ray,cells,points,dr = normal(b,s)
        expected = patch(b,cells,points,dr*ds[ray])
        local = np.loadtxt(directory/(name+".local")).reshape(expected.shape)
        same = relative(local-expected,expected)
        assert same<1.e-12 and timing[name]["points"]==len(ray)
        vertices = patch(b,*triangles(b,7))
        for kind,actual,reference in zip(("load","bilinear"),local,vertices):
            a,y = scatter(b,actual),scatter(b,reference)
            rows.append(dict(case=name,test=kind,order=order,**timing[name],same_rule=same,
                             relative=relative(a-y,y),local=relative(actual-reference,reference)))
    table(root/"measure/controls.csv",rows)


if __name__=="__main__":
    patch_study(Path(sys.argv[1]))
    check_reduced(Path(sys.argv[1]))
