"""Figure 3: resolution and detection against record capacity.

(a) Resolvability envelope against record capacity, q = 2, 3, 4, N = 9,
    zero decoding error; the top axis converts capacity into the
    time-bandwidth product at which the best detector-bank readout carries
    that many bits per absorbed event (results.json, "capacity").
(b) Envelope against calculated performance for a 10-bit record whose bits
    flip with probability p: envelope, repetition-coded and uncoded records,
    q = 2, target error 0.05.
(c) Trace distance between detector records under the three-dimensional
    hypothesis and n = 1, 2, 3, at Omega R = 1.2, against record size:
    ideal readout (apparatus-independent) and readout with error 1e-3.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import C, width, panel_label, out, data

fig, axes = plt.subplots(1, 3, figsize=(width(1.0), 2.42))
cols = [C["blue"], C["red"], C["green"]]

# ------------------------------------------------------------------ (a)
ax = axes[0]
N = 9
I = np.linspace(0, 11.999, 4800)
for q, c, ls in zip((2, 3, 4), cols, ("-", "--", "-.")):
    ax.step(I, np.minimum(N, np.floor(I / np.log2(q) + 1e-12)), where="post",
            color=c, ls=ls, label=r"$q=%d$" % q)
ax.axhline(3, color=C["black"], lw=0.7, ls=":", zorder=0)
ax.set_xlim(0, 12)
ax.set_ylim(0, N + 0.5)
ax.set_xticks([0, 3, 6, 9, 12])
ax.set_yticks([0, 3, 6, 9])
ax.set_xlabel(r"$I_{\max}$ (bits)")
ax.set_ylabel(r"resolvable labels $\bar{D}$")
ax.legend(loc="lower right", handlelength=1.8, borderaxespad=0.15, labelspacing=0.12)
top = ax.twiny()
top.set_xlim(ax.get_xlim())
cap = json.load(open(data("results.json")))["capacity"]
top.set_xticks([cap["c_BT10"], cap["c_BT100"], cap["c_BT1000"]])
top.set_xticklabels([r"$10$", r"$10^{2}$", r"$10^{3}$"])
top.tick_params(axis="x", labelsize=7.5, pad=1.5)
top.set_xlabel(r"time-bandwidth product $T\Delta E$", labelpad=3)

# ------------------------------------------------------------------ (b)
ax = axes[1]
d = np.load(data("data_fig3b.npz"))
ax.step(d["p"], d["env"], where="post", color=cols[0], ls="-", label="envelope")
ax.step(d["p"], d["rep"], where="post", color=cols[1], ls="--", label="repetition code")
ax.step(d["p"], d["unc"], where="post", color=cols[2], ls="-.", label="uncoded")
ax.set_xlim(0, 0.2)
ax.set_ylim(0, 10)
ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20])
ax.set_xticklabels(["0", "0.05", "0.10", "0.15", "0.20"])
ax.set_yticks([0, 3, 6, 9])
ax.set_xlabel(r"bit-flip probability $\eta$")
ax.set_ylabel(r"resolvable labels")
ax.legend(loc="upper right", handlelength=1.8, borderaxespad=0.3, labelspacing=0.3)

# ------------------------------------------------------------------ (c)
ax = axes[2]
d = np.load(data("data_fig3c.npz"))
for n, c in zip((1, 2, 3), cols):
    ax.semilogx(d["C"], d["rec%d" % n], color=c, ls="-")
    ax.semilogx(d["C"], d["det%d" % n], color=c, ls="--")
ax.axhline(0.9, color=C["black"], lw=0.7, ls=":", zorder=0)
ax.set_xlim(10, 1e7)
ax.set_ylim(0, 1.04)
ax.set_xticks([1e1, 1e3, 1e5, 1e7])
ax.set_xlabel(r"record size $M$ (bits)")
ax.set_ylabel(r"trace distance")
h1 = [Line2D([0], [0], color=c, lw=1.2) for c in cols]
l1 = ax.legend(h1, [r"$n=1$", r"$n=2$", r"$n=3$"], loc="upper left",
               handlelength=1.4, borderaxespad=0.3, labelspacing=0.3)
ax.add_artist(l1)
h2 = [Line2D([0], [0], color=C["black"], lw=1.0, ls="-"),
      Line2D([0], [0], color=C["black"], lw=1.0, ls="--")]
ax.legend(h2, ["readout error", "ideal readout"], loc="lower right",
          handlelength=1.8, borderaxespad=0.3, labelspacing=0.3)

fig.subplots_adjust(left=0.065, right=0.975, top=0.845, bottom=0.255, wspace=0.40)
for ax, lab in zip(axes, ("(a)", "(b)", "(c)")):
    panel_label(fig, ax, lab)
fig.savefig(out("fig3.png"), dpi=500)
print("fig3.png written")
