"""The same geometric inputs are constructed independently by the C++ executable."""
import csv
import sys
from dataclasses import dataclass
import numpy as np
from geometry import Band, events


def table(file, data):
    with file.open("w") as f:
        writer = csv.DictWriter(f,fieldnames=data[0],lineterminator="\n")
        writer.writeheader()
        for row in data:
            writer.writerow({k:format(v,".12g") if isinstance(v,float) else v for k,v in row.items()})


def costs(directory):
    keys = "cuts points extra_points split shortest_m length_error_m pin mesh_s setup_s evaluate_s wall_s rss_MiB"
    rows = {}
    for line in (directory/"timing").read_text().splitlines():
        name,*data = line.split()
        assert len(data)==len(keys.split()),line
        rows[name] = dict(zip(keys.split(),map(float,data)))
    return rows


def layouts():
    for n in (16,32,64):
        for shift in (0,1):
            for angle in (0,30,45,60,45.00001):
                yield Band(n,angle,shift)
    yield Band(16,0,0,True)


def rules(band):
    base = 3*band.n//4
    return {"uniform":base,"double":2*base,"four":4*base,"eight":8*base,
            "matched":len(events(band))-1,"fitted":0}


def line(name,b,panels,order=4,stations=0,field="patch",sub=0,flip=0,fd=0,limit=0):
    print(name,field,b.n,b.ny,b.angle,b.shift,panels,order,stations,sub,flip,fd,limit)


def controls():
    for n in (16,32,64):
        for q in (2,3):
            yield Band(n,30),0,q
    # A single central cut lies on a face or goes through a grid vertex.
    for angle in (0,30,45,45.00001):
        yield Band(16,angle),1,1


def patches():
    for b in layouts():
        for tag,num in rules(b).items():
            line(b.name+"-"+tag,b,num)


@dataclass(frozen=True)
class Trial:
    band: Band
    field: str
    rule: str = "fitted"
    stations: int = 0
    sub: int = 1
    order: int = 4
    flip: int = 0
    fd: int = 0

    @property
    def name(self):
        return f"{self.band.name}-{self.field}-{self.rule}{self.order}-l{self.stations}-k{self.sub}-r{self.flip}"

    @property
    def panels(self):
        return 0 if self.rule=="bounded" else rules(self.band)[self.rule]

    @property
    def limit(self):
        return .01 if self.rule=="bounded" else 0


def suite(group):
    b = Band(16,30)
    if group=="spatial":
        for field in ("front","smooth"):
            for tag in rules(b):
                yield Trial(b,field,tag,fd=int(field=="front" and tag=="fitted"))
            for order in (8,12):
                yield Trial(b,field,order=order)
            for n in (32,64):
                yield Trial(Band(n,30),field)
            for count in (128,256,512):
                yield Trial(b,field,stations=count,fd=int(field=="front" and count==128))
        for shift in (0,1):
            for angle in (0,30,45,60,45.00001):
                if shift or angle!=30:
                    yield Trial(Band(16,angle,shift),"front")
        for mesh in (b,Band(16,0,0,True),Band(16,60,1)):
            yield Trial(mesh,"affine")
        yield Trial(Band(16,0,0,True),"front",stations=256)
    elif group=="rotation":
        for angle in (0,30,45,60):
            for shift in (0,1):
                if (angle,shift)!=(30,0):
                    yield Trial(Band(16,angle,shift),"front",order=8)
    elif group=="bounded":
        for angle in (0,30,45,60):
            for shift in (0,1):
                yield Trial(Band(16,angle,shift),"front","bounded")
        yield Trial(b,"smooth","bounded")
        yield Trial(b,"front","bounded",sub=128)
    elif group=="labels":
        for count in (256,512):
            yield Trial(b,"front",stations=count,sub=128)
    elif group=="extra":
        for order in (2,3):
            for n in (16,32,64):
                yield Trial(Band(n,30),"front",order=order)
        for order in (2,3,8):
            yield Trial(b,"front",order=order,sub=128)
    elif group=="time":
        for k in (4,8,32,128,256):
            for count in (0,128):
                yield Trial(b,"front",stations=count,sub=k)
    elif group=="cross":
        for count in (0,128):
            yield Trial(b,"front",stations=count,fd=2)
    elif group=="mpi":
        for flip in (0,1):
            for count in (0,128):
                yield Trial(b,"front",stations=count,flip=flip,fd=1)
    else:
        raise ValueError(group)


if __name__=="__main__":
    group = sys.argv[1]
    if group=="aligned":
        line("aligned", Band(16,0,0,True),0,4,256,"import",1)
    elif group=="controls":
        for b,num,q in controls():
            line(b.name+f"-Q{q}",b,num,q)
    elif group=="patch":
        patches()
    else:
        for t in suite(group):
            line(t.name,t.band,t.panels,t.order,t.stations,t.field,t.sub,t.flip,t.fd,t.limit)
