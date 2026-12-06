"""Figure 5: unified field response of a detector confined to three
dimensions, from one model with n = 0, 1, 2, 3 extra compact dimensions.

(a) Kaluza-Klein spectra: distinct masses m_s R = sqrt(s) and multiplicities.
(b) Emission probability per unit g^2 against probe energy, T = 5R, normalized
    to the three-dimensional value at Omega R = 1; dashed lines: the same
    coupling in the decompactified (4+n)-dimensional space.
(c) Excess response over the three-dimensional value at fixed probe energy
    Omega0 = 2/R_ref and duration T = 5 R_ref against the radius, with the
    excess a record of 1e4, 1e6, 1e8 runs needs to reach trace distance 0.9.
(d) Trace distance between records of 1e3 runs for neighbouring models
    n and n+1, readout error 1e-3.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import json
from figstyle import C, width, panel_label, out, data
import field as fd

d = np.load(data("data_fig5.npz"))
cols = {0: C["black"], 1: C["blue"], 2: C["red"], 3: C["green"]}
fig, axes = plt.subplots(2, 2, figsize=(width(1.0), 4.75))

# ------------------------------------------------------------------ (a)
ax = axes[0, 0]
off = {0: -0.066, 1: -0.022, 2: 0.022, 3: 0.066}
for n in (0, 1, 2, 3):
    m, w = d["m%d" % n], d["w%d" % n]
    keep = m <= 3.05
    for mi, wi in zip(m[keep], w[keep]):
        ax.plot([mi + off[n]] * 2, [0.8, wi], color=cols[n], lw=0.9)
    ax.plot(m[keep] + off[n], w[keep], "o", ms=3.0, color=cols[n],
            label=r"$n=%d$" % n)
ax.set_yscale("log")
ax.set_xlim(-0.15, 3.15)
ax.set_ylim(0.8, 60)
ax.set_xticks([0, 1, 2, 3])
ax.set_yticks([1, 2, 6, 12, 30])
ax.set_yticklabels(["1", "2", "6", "12", "30"])
ax.minorticks_off()
ax.set_xlabel(r"Kaluza-Klein mass $m_s R$")
ax.set_ylabel(r"multiplicity $r_n(s)$")
ax.legend(loc="upper left", ncol=4, handlelength=0.8, columnspacing=0.9,
          borderaxespad=0.3, handletextpad=0.3)

# ------------------------------------------------------------------ (b)
ax = axes[0, 1]
Om = d["Om"]
ref = np.interp(1.0, Om, d["F0"])
for n in (0, 1, 2, 3):
    ax.loglog(Om, d["F%d" % n] / ref, color=cols[n], ls="-")
for n in (1, 2, 3):
    ax.loglog(Om, d["Fc%d" % n] / ref, color=cols[n], ls="--", lw=0.9)
ax.axvline(1.0, color=C["black"], lw=0.6, ls=":", zorder=0)
ax.set_xlim(0.3, 3.0)
ax.set_ylim(0.2, 300)
ax.set_xticks([0.3, 0.5, 1, 2, 3])
ax.set_xticklabels(["0.3", "0.5", "1", "2", "3"])
ax.minorticks_off()
ax.set_xlabel(r"probe energy $\Omega R$")
ax.set_ylabel(r"response $\mathcal{F}_n(\Omega)/\mathcal{F}_0(R^{-1})$")
h = [Line2D([0], [0], color=cols[n]) for n in (0, 1, 2, 3)]
l1 = ax.legend(h, [r"$n=%d$" % n for n in (0, 1, 2, 3)], loc="upper left",
               handlelength=1.3, borderaxespad=0.3, labelspacing=0.25)
ax.add_artist(l1)
h2 = [Line2D([0], [0], color=C["black"], ls="-"), Line2D([0], [0], color=C["black"], ls="--", lw=0.9)]
ax.legend(h2, ["compact torus", "decompactified"], loc="lower right",
          handlelength=1.8, borderaxespad=0.3, labelspacing=0.25)

# ------------------------------------------------------------------ (c)
ax = axes[1, 0]
x = 2.0 * d["Rg"]
hn = []
for n in (1, 2, 3):
    hn += ax.semilogy(x, d["ex%d" % n], color=cols[n])
ht = []
for key, ls in (("thr4", "-."), ("thr6", "--"), ("thr8", ":")):
    ht.append(ax.axhline(float(d[key]), color=C["black"], lw=0.8, ls=ls))
ax.set_xlim(0.3, 3.5)
ax.set_ylim(1e-4, 1e2)
ax.set_xticks([0.5, 1, 1.5, 2, 2.5, 3, 3.5])
ax.set_xticklabels(["0.5", "1", "1.5", "2", "2.5", "3", "3.5"])
ax.set_xlabel(r"radius $\Omega_0 R$")
ax.set_ylabel(r"excess response $\mathcal{F}_n/\mathcal{F}_0-1$")
l1 = ax.legend(hn, [r"$n=1$", r"$n=2$", r"$n=3$"], loc="upper left",
               handlelength=1.3, borderaxespad=0.3, labelspacing=0.15)
ax.add_artist(l1)
ax.legend(ht, [r"$10^{4}$ runs", r"$10^{6}$ runs", r"$10^{8}$ runs"], loc="lower right",
          handlelength=1.8, borderaxespad=0.3, labelspacing=0.15)

# ------------------------------------------------------------------ (d)
ax = axes[1, 1]
prm = json.load(open(data("results.json")))["params"]
g2, pf, Npair = prm["g2"], prm["pf"], 1000
for (a, b), col in (((0, 1), C["blue"]), ((1, 2), C["red"]), ((2, 3), C["green"])):
    D = fd.tv_binom(Npair, fd.noisy(g2 * d["F%d" % a], pf), fd.noisy(g2 * d["F%d" % b], pf))
    ax.plot(Om, D, color=col, label=r"$n=%d$ against $%d$" % (a, b))
ax.axhline(float(d["Dstar"]), color=C["black"], lw=0.7, ls=":", zorder=0)
ax.set_xlim(0.3, 3.0)
ax.set_ylim(0, 1.04)
ax.set_xlabel(r"probe energy $\Omega R$")
ax.set_ylabel(r"trace distance")
ax.legend(loc="lower right", handlelength=1.6, borderaxespad=0.3, labelspacing=0.25)

fig.subplots_adjust(left=0.085, right=0.985, top=0.985, bottom=0.115,
                    wspace=0.28, hspace=0.42)
for ax, lab in zip(axes.ravel(), ("(a)", "(b)", "(c)", "(d)")):
    panel_label(fig, ax, lab)
fig.savefig(out("fig5.png"), dpi=500)
print("fig5.png written")
