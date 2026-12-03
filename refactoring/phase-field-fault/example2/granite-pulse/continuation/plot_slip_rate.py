"""Plot accepted strip midpoint rates through a specified granite continuation step."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pulse_front import FIELDS, LATE, read_profiles

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--through", type=int, required=True)
args = parser.parse_args()
end, _, x, rate, formed = read_profiles()
stage = Path("build-granite-pulse-front/stage1/output")
for step in (1560, 1561, 1562):
    name = f"granite-strips-{step:04d}.csv"
    assert (stage/name).read_bytes() == (LATE/name).read_bytes()
assert args.through >= 1563
clocks, speeds, flags = [], [], []
for step in range(1563, args.through+1):
    path = stage/f"granite-strips-{step:04d}.csv"
    with path.open() as f:
        assert tuple(f.readline().strip().split(",")) == FIELDS
        a = np.loadtxt(f, delimiter=",")
    assert a.shape == (48, 8) and np.isfinite(a).all()
    np.testing.assert_array_equal(a[:,1], np.arange(48))
    np.testing.assert_array_equal(a[:,2], x)
    assert np.all(a[:,0] == a[0,0]) and np.isin(a[:,3], [0,1]).all()
    clocks.append(a[0,0]*1000)
    speeds.append(a[:,4])
    flags.append(a[:,3].astype(bool))
end = np.r_[end, clocks]
mid = (end[:-1]+end[1:])/2
rate = np.vstack((rate,speeds))*1000
formed = np.vstack((formed,flags))
assert (np.diff(end)>0).all() and len(mid)==args.through
assert (rate[formed]>0).all(), "Signed reversal or zero on formed strip: revise positive log scale."
data = np.ma.masked_where(~formed, rate)
dx = x[1]-x[0]
np.testing.assert_array_equal(np.diff(x),dx)
edges = np.r_[x-dx/2,x[-1]+dx/2]
cm = plt.get_cmap("inferno").copy()
cm.set_bad("#e2e4e6")
lim = LogNorm(1e-3, 1e3)
fig = plt.figure(figsize=(11,8.3), layout="constrained")
grid = fig.add_gridspec(2,3,width_ratios=(1,1,.035),height_ratios=(1,1.1))
top = [fig.add_subplot(grid[0,i]) for i in range(2)]
for ax,title,t0 in zip(top,("Full loading history","Slip pulse near 100 ms"),(0,99.75)):
    im = ax.pcolormesh(edges,end,data,shading="flat",cmap=cm,norm=lim,rasterized=True)
    ax.axvline(1.125,color="#566169",lw=.9,ls="--")
    ax.text(1.15,.49,"Unformed",transform=ax.get_xaxis_transform(),fontsize=9,color="#495158")
    ax.set(xlim=(0,1.5),ylim=(t0,end[-1]),xlabel="Distance along fault (m)",ylabel="Elapsed time (ms)",title=title)
    ax.ticklabel_format(axis="y",useOffset=False,style="plain")
fig.colorbar(im,cax=fig.add_subplot(grid[0,2]),label="Slip rate (mm/s)",extend="both")
ax = fig.add_subplot(grid[1,:2])
for target,color in zip((95.,99.85,99.95,100.02,mid[-1]),("#88989b","#247898","#17875b","#bc7527","#932c4f")):
    i = int(np.argmin(abs(mid-target)))
    ax.plot(x, data[i], "-o", ms=2.6, color=color, lw=1.6, label=f"{mid[i]:.4f} ms",zorder=3)
ax.axvspan(1,1.125,color="#eee4d0",alpha=.62)
ax.axvspan(1.125,1.18,color="#e2e4e6")
ax.axvline(1.125,ls="--",lw=.9,color="#566169")
ax.text(1.064,.965,"Seed taper",transform=ax.get_xaxis_transform(),ha="center",va="top",fontsize=9)
ax.set(yscale="log",xlabel="Distance along fault (m)",ylabel="Slip rate (mm/s)",
       xlim=(0,1.18),title="Profiles at selected interval midpoints")
ax.grid(axis="y",alpha=.22)
ax.legend(loc="upper left",ncol=2,fontsize=9)
fig.suptitle("Slip-rate evolution along the granite fault",fontsize=16)
out = HERE.parent/"results"/f"slip-rate-through-{args.through}.png"
fig.savefig(out,dpi=180)
print(out, "accepted endpoint (ms)",end[-1],"midpoint (ms)",mid[-1])
i=int(np.ma.argmax(data[-1]))
print("fastest",i,x[i],rate[-1,i],"tip",rate[-1,35],"strip 36 formed",formed[-1,36])
for threshold in (1,10):
    ids=np.flatnonzero(formed[-1] & (rate[-1]>=threshold))
    print(threshold, "mm/s rightmost strip", ids[-1], x[ids[-1]])
