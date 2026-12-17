"""Plot saved Bernstein fields and integrated histories. No solver needed."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
import numpy as np

medium = "3-0-6-82-64-6-4-0"
square = "3-0-6-82-64-6-6-0"
large = "3-0-6-82-64-8-6-0"
long_seed = "3-0-6-82-64-8-6-2"
colors = ("#5889B4", "#09846F", "#C5561E", "#752873")
contours = ("#41ECE7", "#FFFFFF")
times = (8, 16, 28, 40)


def read(data, name):
    with (data/(name+".csv")).open() as stream:
        return list(csv.DictReader(stream))


def basis(t):
    return np.array([(1-t)**2, 2*t*(1-t), t**2]).T


def map_phase(ax, coeff, end, metrics, scale, grid=3):
    """Evaluate the true cell polynomials. Use half-pixel offsets from DG faces."""
    n = 24
    ny, nx = coeff.shape[:2]
    basis_values = basis((np.arange(n)+.5)/n)

    def field(q):
        value = np.einsum("pa,ijab,qb->ipjq", basis_values, q, basis_values, optimize=True)
        quarter = value.reshape(ny*n, nx*n)
        half = np.hstack((quarter[:, ::-1], quarter))
        return np.vstack((half[::-1], half))

    extent = (-nx/grid, nx/grid, -ny/grid, ny/grid)
    im = ax.imshow(field(coeff), extent=extent, origin="lower", interpolation="none",
                   cmap="inferno", norm=PowerNorm(.65, 0., scale))
    ax.contour(field(end), origin="lower", extent=extent, levels=(.002, .020),
               colors=contours, linewidths=(.95, 1.05))
    for sign in (-1, 1):
        ax.axvline(sign*float(metrics["edge"]), color="#ABB2C1", ls=":", lw=.95)
        for key, color in zip(("002", "020"), contours):
            ax.plot(sign*float(metrics["s"+key]), 0, "o", color=color, ms=3.5, mec="k", mew=.4)
    ax.plot(0, 0, "+", ms=6, color="#76B3FF")
    ax.set_aspect("equal")
    return im


def maps(data, fields, axes):
    fig, tiles = plt.subplots(2, 4, figsize=(13, 5.9), layout="constrained", sharex=True, sharey=True)
    previous = fields[medium+"_0"]
    for j, t in enumerate(times):
        state = fields[f"{medium}_{t}"]
        metrics = axes[medium, t]
        tiles[0, j].set_title(f"{t} µs")
        first = map_phase(tiles[0, j], state, state, metrics, .30)
        second = map_phase(tiles[1, j], state-previous, state, metrics, .11)
        previous = state
        tiles[1, j].set_xlabel(r"Strike $s/\ell$")
        tiles[1, j].set(xlim=(-3.6, 3.6), ylim=(-2.7, 2.7), xticks=[-3, -2, -1, 0, 1, 2, 3])
    for row, image, label in zip(tiles, (first, second), ("Phase  d", "Increment  Δd")):
        row[0].set_ylabel(r"Normal $r/\ell$")
        fig.colorbar(image, ax=row, label=label, shrink=.85, pad=.01)
    fig.suptitle("Stationary disk   •   82 MPa shear, 6 MPa compression   •   6 × 4 half-box\n"
                 "Cyan  .002     White  .020     Dotted  original support     +  center",
                 fontsize=12)
    fig.savefig(data/"evolution.png", dpi=165)
    plt.close(fig)


def profiles(data, fields, axes):
    cases = [medium, square, large, long_seed]
    fig, panels = plt.subplots(3, 4, figsize=(13.2, 8.4), layout="constrained")
    clocks = (8, 16, 24, 40)
    limit = .40
    for j, name in enumerate(cases):
        ax = panels[0, j]
        coeff = fields[f"{name}_24"]
        image = map_phase(ax, coeff, coeff, axes[name, 24], limit)
        width, height, length = map(int, name.split("-")[-3:])
        ax.set_title(("Long seed" if length else "Disk")+f"   {width} × {height}")
        ax.set(xlabel=r"Strike $s/\ell$", xticks=(-4, -2, 0, 2, 4))
        ax.set_xlim(-5.75, 5.75)
        ax.set_ylim(-3.2, 3.2)
        for i, distance in enumerate((1.5, 1.75), 1):
            x = distance+length
            ax = panels[i, j]
            for t, color in zip(clocks, colors):
                if (name, t) not in axes:
                    continue
                shape = fields[f"{name}_{t}"]
                cell = int(x*3)
                line = shape[:, cell]@basis(x*3-cell)
                sample = np.linspace(0., 1., 25)
                profile = line@basis(sample).T
                y = (np.arange(len(line))[:, None]+sample)/3
                # Leave DG gaps instead of smoothing across the cell boundaries.
                def separated(values):
                    return np.c_[values, np.full(len(line), np.nan)].ravel()
                ax.plot(separated(y), separated(profile), c=color, lw=1.8)
            ax.set_title(r"$s/\ell$ = "+str(x), fontsize=10)
            for threshold in (.02, .05, .10):
                ax.axhline(threshold, lw=.6, c=".72", ls="--")
            ax.set(xlim=(0, 2.25), ylim=(0, .20))
            if i == 2:
                ax.set_xlabel(r"Normal $r/\ell$")
    panels[0, 0].set_ylabel(r"Normal $r/\ell$")
    for ax in panels[1:, 0]:
        ax.set_ylabel("Phase  d")
    fig.colorbar(image, ax=panels[0], label="Phase  d", shrink=.85)
    fig.suptitle("Field at 24 µs and transverse profiles in the wake   •   40 µs available for disks only")
    fig.legend(handles=[Line2D([], [], color=c, lw=2, label=f"{t} µs") for c, t in zip(colors, clocks)],
               loc="outside lower center", ncol=4)
    fig.savefig(data/"profiles.png", dpi=155)
    plt.close(fig)


def station_work(data, axes):
    rows = read(data, "stations")
    cases = (medium, large, long_seed)
    fig, panels = plt.subplots(3, 4, figsize=(13, 7.4), sharex="row", layout="constrained")
    for i, (name, label) in enumerate(zip(cases, ("Disk 6 × 4", "Disk 8 × 6", "Long seed 8 × 6"))):
        stations = {(int(r["us"]), int(r["station"])): r for r in rows if r["case"] == name}
        for j, (field, title) in enumerate(zip(("U", "friction", "radiation", "spring"),
                ("Signed slip (µm)", "Friction (J/m²)", "Radiation (J/m²)", "Δ cohesive storage (J/m²)"))):
            ax = panels[i, j]
            if i == 0:
                ax.set_title(title, fontsize=11)
            if j == 0:
                ax.set_ylabel(label)
            for a, b, color in ((8, 16, colors[0]), (16, 24, colors[1]),
                                (16, 28, colors[2]), (28, 40, colors[3])):
                if (name, b) not in axes or (b == 24 and name != long_seed):
                    continue
                line = [k for t, k in stations if t == b]
                x = [float(stations[b, k]["s"]) for k in line]
                y = [float(stations[b, k][field])-float(stations.get((a, k), {}).get(field, 0))
                     for k in line]
                ax.plot(x, np.array(y)*(1.e6 if field == "U" else 1), color=color, lw=1.6,
                        marker=".", ms=2.5, label=f"{a}–{b} µs")
            ax.axvline(float(axes[name, 8]["edge"]), color=".4", lw=1, ls=":")
            ax.axhline(0., color=".6", lw=.7)
            ax.set_xlim(left=0)
            if i == 2:
                ax.set_xlabel(r"Strike $s/\ell$")
    fig.suptitle("Changes during the hold   •   dots are material stations   •   dotted line is the relaxed end")
    legend = {}
    for ax in panels[:, 0]:
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    fig.legend(legend.values(), legend.keys(), ncol=4, loc="outside lower center")
    fig.savefig(data/"work.png", dpi=150)
    plt.close(fig)


def wide_box(data, fields, axes):
    cases = ("2-0-6-82-64-14-8-0", "2-0-6-82-64-14-8-2")
    fig, panels = plt.subplots(2, 3, figsize=(13, 5.9), layout="constrained")
    scale = max(fields[f"{name}_28"].max() for name in cases)
    for i, (name, label) in enumerate(zip(cases, ("Disk", "Long seed"))):
        for ax, t in zip(panels[i], (16, 28)):
            state = fields[f"{name}_{t}"]
            image = map_phase(ax, state, state, axes[name, t], scale, grid=2)
            ax.set(xlim=(-6.5, 6.5), ylim=(-3.5, 3.5), title=f"{label}   •   {t} µs",
                   xlabel=r"Strike $s/\ell$", ylabel=r"Normal $r/\ell$")
        ax = panels[i, 2]
        path = sorted((t, row) for (case, t), row in axes.items() if case == name and t >= 8)
        for key, color in zip(("002", "020"), colors[:2]):
            for direction, ls, title in (("s", "-", "Along"), ("r", "--", "Across")):
                field = direction+key
                delta = [float(r[field])-float(axes[name, 8][field]) for _, r in path]
                ax.plot([t for t, _ in path], delta, ls, color=color, marker=".", label=title+" ."+key)
        ax.set(xlabel="Time (µs)", ylabel=r"Change / $\ell$", title=f"{label}   •   Change since 8 µs",
               xticks=(8, 16, 24, 32, 40), xlim=(7, 41))
        ax.grid(alpha=.25)
    fig.colorbar(image, ax=panels[:, :2], shrink=.62, label="Phase  d")
    fig.legend(*panels[0, 2].get_legend_handles_labels(), ncol=4, loc="outside lower center")
    fig.suptitle("Wider domain   •   14 × 8 half-box, two cells per ℓ   •   accepted observations only")
    fig.savefig(data/"wide.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    axes = {(r["case"], int(r["us"])): r for r in read(path, "axes")}
    with np.load(path/"fields.npz", allow_pickle=False) as fields:
        maps(path, fields, axes)
        profiles(path, fields, axes)
        wide_box(path, fields, axes)
    station_work(path, axes)
