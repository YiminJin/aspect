"""Perturb step placement at fixed incoming state. Never use a TR stage as a parent."""
import sys
from itertools import pairwise

from common import ActivationPlane, root, same
from advance import presets, grid, targets, checkpoint, start_state, Observations, Continuation


def schedule(index, choice):
    lo,hi = (5700+50*index)/1.e9,(5750+50*index)/1.e9
    if choice=="equal":
        return grid(index,32,False)
    if choice=="offset":
        return grid(index,64,False,.5)
    if choice=="aligned":
        return grid(index,32,True)
    endpoints = grid(index,32,True)
    for _ in range({"double":1,"quad":2}[choice]):
        endpoints = [u for a,b in pairwise([lo,*endpoints]) for u in targets(a,b,1,True)]
    assert endpoints[-1]==hi
    return endpoints


def run(o, label, choice, first, last, tag, resume=False):
    source = start_state(o,presets[label][0])
    previous = tag if resume else label
    incoming = source if first==1 else checkpoint(o,root/previous/f"{first-1:02}")
    for index in range(first,last+1):
        path = root/tag/f"{index:02}"
        obs = Observations(o,source[0][1],incoming)
        solver = Continuation(o,obs,path)
        solver.run(schedule(index,choice))
        incoming = checkpoint(o,path)
        same(incoming[0],obs.pair)


if __name__=="__main__":
    history,placement,first,last,tag = sys.argv[1:6]
    run(ActivationPlane(),history,placement,int(first),int(last),tag,"--resume" in sys.argv[6:])
