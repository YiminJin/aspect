"""Plot engineering errors against measured full pair counts on the four event windows."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator

from comparison import here, read, uniform, windows, worst


def main():
    records = {(r["case"], r["method"]): r for r in read("comparison")}
    labels = {"1": ("o", "Nominal"), "uniform": ("s", "15.625 ns"),
              "decision": ("D", "Decision only"), "loose": ("^", "Continuous"),
              "fine": ("X", "Reference spread")}
    timing, slip, ink = "#075b88", "#c05010", "#203345"
    fig, axes = plt.subplots(2, 2, sharey=True, figsize=(11, 7.8))
    for ax, case in zip(axes.flat, windows):
        window = records[case, "1"]
        title = "%s   ·   %.7g–%.7g µs   ·   station %s" % (
            case, float(window["start_us"]), float(window["end_us"]), window["station"])
        ax.set_title(title, loc="left", color=ink, size=11, fontweight="bold", pad=8)
        ax.axhspan(1, 40, color="#fbebe7")
        ax.axhline(1, color="#8c4945", lw=1, linestyle="--")
        for key, (symbol, _) in labels.items():
            name = uniform[case[0]] if key == "uniform" else key
            row = records[case, name]
            x = int(row["pairs"])
            y = [worst(row, unit) for unit in ("ns", "percent")]
            assert min(y) > 0
            ax.plot([x, x], y, color="#bcc5ce", lw=1.2, zorder=2)
            size = 9 if key == "decision" else 7
            for error, color in zip(y, (timing, slip)):
                ax.plot(x, error, symbol, color=color, ms=size, mec="white", mew=.8, zorder=3)
        if records[case, "decision"]["pairs"] == records[case, "loose"]["pairs"]:
            common = records[case, "decision"]
            assert all(worst(common, k) == worst(records[case, "loose"], k) for k in ("ns", "percent"))
            ax.annotate("Both controls", (int(common["pairs"]), .006), xytext=(6, 0),
                        textcoords="offset points", va="center", color=ink, fontsize=9)
        ax.set_yscale("log")
        ax.set_ylim(3.e-8, 40)
        ax.yaxis.set_major_locator(LogLocator(numticks=10))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.grid(axis="y", which="major", color="#e1e6eb", lw=.6)
        ax.set_axisbelow(True)
        ax.set_xlim(left=0)
        ax.tick_params(length=0, pad=5, colors=ink)
        ax.spines[:].set_visible(False)
    handles = [Line2D([], [], marker=m, ls="", color=ink, label=label, ms=7) for m, label in labels.values()]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(.52, .935))
    fig.text(.072, .957, "Local accuracy and integration cost", color=ink, fontsize=17, fontweight="bold")
    fig.text(.586, .96, "●  Entry error (ns)", color=timing, fontsize=11)
    fig.text(.770, .96, "●  Local slip error (%)", color=slip, fontsize=11)
    fig.supylabel("Absolute error   ·   both goals at 1", x=.018, fontsize=11, color=ink)
    fig.supxlabel("Coupled pair evaluations per window, including probes and discarded paths",
                  y=.049, fontsize=11, color=ink)
    fig.subplots_adjust(left=.094, right=.98, top=.84, bottom=.128, hspace=.36, wspace=.11)
    fig.savefig(here/"accuracy.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
