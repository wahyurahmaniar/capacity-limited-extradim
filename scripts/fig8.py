"""Figure 8: predictions of this work (solid) against existing methods
(dashed); the existing method of each panel is named beside its label.

(a) Error probability of the optimal test between the three-dimensional
    hypothesis and n = 1, 2, 3 against probe energy, for one experiment with
    run budget 1e8 and readout error 1e-3. This work: the record written,
    1e4 bits. Existing method: response-function analysis, the response of
    every run of the budget taken as known.
(b) Average fidelity over the emitter family against the number of runs,
    with the three labels of each run kept in quantum memory. This work:
    universal map applied to the record of a single run. Existing method:
    tomography, decode-then-prepare from the records of nu runs, each measured.
(c) Average fidelity from a single record against the noise strength, for
    the universal map, for tomography and for the best coherent recovery
    (dotted, dual-certified). The record of the confined detector is
    classical; its noise strength is the readout error, and tomography with
    the best preparation is its optimal recovery.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import C, width, LABEL_PT, out, data

d = np.load(data("data_fig8.npz"))
col = {1: C["blue"], 2: C["red"], 3: C["green"]}
OURS, OTHER, BEST = "-", "--", ":"
fig = plt.figure(figsize=(width(1.0), 5.05))
ax_a = fig.add_axes([0.085, 0.600, 0.900, 0.325])
ax_b = fig.add_axes([0.085, 0.115, 0.400, 0.335])
ax_c = fig.add_axes([0.585, 0.115, 0.400, 0.335])


def color_legend(ax, pairs, **kw):
    hs = [Line2D([], [], color=c, label=lab) for c, lab in pairs]
    return ax.legend(handles=hs, handlelength=1.6, borderaxespad=0.3,
                     labelspacing=0.2, **kw)


# ------------------------------------------------------------------ (a)
ax = ax_a
Om = d["Om"]
for n in (1, 2, 3):
    ax.plot(Om, d["rec%d" % n], color=col[n], ls=OURS)
    ax.plot(Om, d["resp%d" % n], color=col[n], ls=OTHER)
ax.axhline(float(d["target"]), color=C["black"], lw=0.7, ls=":", zorder=0)
ax.set_xlim(0.5, 2.5)
ax.set_ylim(0, 0.52)
ax.set_xlabel(r"probe energy $\Omega R$")
ax.set_ylabel(r"error probability")
color_legend(ax, [(col[n], r"$n=%d$" % n) for n in (1, 2, 3)], loc="upper right")

# ------------------------------------------------------------------ (b)
ax = ax_b
Ns = d["Ns"]
for key, univ, c in (("fc0", "univ0", C["blue"]), ("fc01", "univ01", C["red"])):
    ax.plot(Ns, d[key], color=c, ls=OTHER)
    ax.axhline(float(d[univ]), color=c, ls=OURS)
ax.set_xscale("log")
ax.set_xlim(1, 400)
ax.set_ylim(0, 1.06)
ax.set_xlabel(r"number of runs $\nu$")
ax.set_ylabel(r"average fidelity")
color_legend(ax, [(C["blue"], r"$\gamma=0$"), (C["red"], r"$\gamma=0.1$")],
             loc="lower right")

# ------------------------------------------------------------------ (c)
ax = ax_c
gs = d["gs"]
recs = (("3", C["blue"], "three quantum labels"), ("2", C["red"], "two quantum labels"),
        ("c", C["green"], r"confined, $Q=1$"))
for key, c, lab in recs:
    ax.plot(gs, d["fun_" + key], color=c, ls=OURS)
    ax.plot(gs, d["fdp_" + key], color=c, ls=OTHER)
    if "fopt_" + key in d.files:
        ax.plot(gs, d["fopt_" + key], color=c, ls=BEST, lw=1.4)
ax.set_xlim(0, 0.6)
ax.set_ylim(0, 1.06)
ax.set_xlabel(r"noise strength $\gamma$")
ax.set_ylabel(r"average fidelity")
color_legend(ax, [(c, lab) for _, c, lab in recs], loc="upper right")

# ------------------------------------------------------------------ shared
top = [Line2D([], [], color="k", ls=OURS, label="this work"),
       Line2D([], [], color="k", ls=OTHER, label="existing method"),
       Line2D([], [], color="k", ls=BEST, lw=1.4, label="best coherent recovery")]
fig.legend(handles=top, loc="upper center", ncol=3, bbox_to_anchor=(0.535, 1.0),
           handlelength=2.4, columnspacing=2.4, borderaxespad=0.25)


def bottom(ax):
    fig.canvas.draw()
    return ax.get_tightbbox(fig.canvas.get_renderer()).transformed(
        fig.transFigure.inverted()).y0


def label(ax, text, y):
    pos = ax.get_position()
    fig.text(0.5 * (pos.x0 + pos.x1), y - 0.010, text, ha="center", va="top",
             fontsize=LABEL_PT)


yb = min(bottom(ax_b), bottom(ax_c))
label(ax_a, "(a) existing method: response-function analysis", bottom(ax_a))
label(ax_b, "(b) existing method: tomography", yb)
label(ax_c, "(c) existing method: tomography", yb)
fig.savefig(out("fig8.png"), dpi=500)
print("fig8.png written")
