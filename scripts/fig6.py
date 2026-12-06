"""Figure 6: observability map over probe energy and record size, with
n = 1, 2, 3 on one set of axes, at fixed geometry (equal radii R), T = 5R,
run budget 1e8, readout error 1e-3 and target trace distance 0.9.

Lines, colored by n (blue 1, red 2, green 3): solid, the size a record of raw
outcomes needs; dash-dotted, the size a record of the click count needs.
Black dotted: a raw record of the full run budget; black dashed: the first
Kaluza-Klein level, Omega R = 1.

Background, from the regimes of Definition 4 for the three models together:
green, indistinguishable for every n (the detector states of the full run
budget fall short of the target); orange, present in the detector for every n
but lost by a record of raw outcomes of size M; blue, measurable for every n;
white, the regime depends on n.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
from figstyle import C, width, out, data

d = np.load(data("data_fig6.npz"))
Om, Nmax, Dstar = d["Om"], float(d["Nmax"]), float(d["Dstar"])
NCOL = {1: C["blue"], 2: C["red"], 3: C["green"]}
FILL = ["#c8ecc8", "#ffd29e", "#bcd4ff", "#ffffff"]   # indist, lost, measurable, depends on n
ymin, ymax = 1.0, 1e10

# regime of each model at every (Omega, M): 0 indistinguishable, 1 present
# but lost by a raw record of size M, 2 measurable
Mg = np.logspace(0, 10, 801)
reg = {}
for n in (1, 2, 3):
    Cs = d["Cstar%d" % n]
    ind = d["Ddetmax%d" % n] < Dstar
    mea = np.isfinite(Cs)[None, :] & (Mg[:, None] >= np.where(np.isfinite(Cs), Cs, np.inf)[None, :])
    reg[n] = np.where(ind[None, :], 0, np.where(mea, 2, 1))
same = (reg[1] == reg[2]) & (reg[2] == reg[3])
cat = np.where(same, reg[1], 3)

fig, ax = plt.subplots(figsize=(width(0.85), 3.15))
ax.pcolormesh(Om, Mg, cat, cmap=ListedColormap(FILL), vmin=-0.5, vmax=3.5,
              shading="nearest", rasterized=True)
for n in (1, 2, 3):
    Cs, Mc = d["Cstar%d" % n], d["Mcount%d" % n]
    ok = np.isfinite(Cs)
    ax.semilogy(Om[ok], Cs[ok], color=NCOL[n], lw=1.3)
    ax.semilogy(Om[ok], Mc[ok], color=NCOL[n], lw=1.1, ls="-.")
ax.axhline(Nmax, color=C["black"], lw=0.7, ls=":")
ax.axvline(1.0, color=C["black"], lw=0.7, ls="--")
ax.set_xlim(Om[0], Om[-1])
ax.set_ylim(ymin, ymax)
ax.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
ax.set_xticklabels(["0.5", "1", "1.5", "2", "2.5", "3"])
ax.set_yticks([1, 1e2, 1e4, 1e6, 1e8, 1e10])
ax.set_xlabel(r"probe energy $\Omega R$")
ax.set_ylabel(r"record size $M$ (bits)")

# region names, placed away from every line
kw = dict(fontsize=7.5, ha="center", va="center", color=C["black"])
ax.text(2.15, 1.5e6, "measurable", **kw)
ax.text(1.30, 1.4e2, "present in the detector,\nlost by a raw record", **kw)
ax.text(2.72, 8.0e2, "depends on $n$", **kw)
edge = float(Om[np.nonzero(cat[0] != 0)[0][0]])
ax.text(0.5 * (Om[0] + edge), 3e4, "indistinguishable", rotation=90, **kw)

# number of compact dimensions, inside the axes above the run budget
ax.legend(handles=[Line2D([0], [0], color=NCOL[n], lw=1.3, label=r"$n=%d$" % n) for n in (1, 2, 3)],
          loc="upper right", ncol=3, frameon=False, fontsize=7.5, handlelength=2.0,
          columnspacing=1.2, handletextpad=0.4, borderaxespad=0.3)
handles = [Line2D([0], [0], color=C["black"], lw=1.3, label="record of raw outcomes"),
           Line2D([0], [0], color=C["black"], lw=1.1, ls="-.", label="record of the click count"),
           Line2D([0], [0], color=C["black"], lw=0.7, ls=":", label="run budget"),
           Line2D([0], [0], color=C["black"], lw=0.7, ls="--", label="first Kaluza–Klein level")]
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7.5,
           handlelength=2.0, columnspacing=1.1, handletextpad=0.4,
           bbox_to_anchor=(0.54, 1.0))
fig.subplots_adjust(left=0.115, right=0.975, top=0.89, bottom=0.135)
fig.savefig(out("fig6.png"), dpi=500)
print("fig6.png written")
